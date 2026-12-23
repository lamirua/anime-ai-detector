"""Portable CAFormer + DINOv2 inference. V6.3 shares each model across avatars and regular images.

Usage: python v63_infer.py [--model-dir DIR] [--device auto|cpu|dml] FILE ...
Dependencies: Pillow, NumPy and ONNX Runtime (CPU or DirectML package).
"""
import argparse
import os
import sys
from dataclasses import dataclass
from pathlib import Path

if sys.platform == "win32" and sys.maxsize > 2**32:
    # Some Python distributions ship an older C++ runtime than ONNX Runtime.
    import ctypes
    _dll = Path(os.environ["SystemRoot"]) / "System32" / "msvcp140.dll"
    if _dll.is_file():
        _runtime = ctypes.WinDLL(str(_dll))

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

HERE = Path(__file__).resolve().parent
if not (HERE/'ca.onnx').is_file() and (HERE/'models/v63').is_dir():
    HERE = HERE/'models/v63'
SIZES = {"ca": 384, "vit": 512}
IO_NAMES = {"ca": ("input", "output"), "vit": ("pixel_values", "logits")}
DML, CPU = "DmlExecutionProvider", "CPUExecutionProvider"


def views(im):
    w,h=im.size
    if max(w,h)/min(w,h)<=1.3:return [im]
    s=min(w,h)
    return [im,im.crop((0,0,s,s)),im.crop((w-s,h-s,w,h))]


def fusion(probs):
    if len(probs)==1:return float(probs[0])
    full,a,b=map(float,probs)
    high=max(a,b)
    if high>full and high>=.85:return .35*full+.65*high
    return max(full,.5*full+.5*high)


def is_avatar(w,h):
    return .9<=w/h<=1.1 and max(w,h)<=640

def risk(w,h,a,b):
    if min(w,h)<180:return '画质不足'
    avatar=is_avatar(w,h)
    if avatar:
        if min(a,b)>=.995:return '疑似头像 · 两模型高分'
        return '疑似头像 · 需复核'
    if (a>=.5)!=(b>=.5):return '模型分歧 · 需复核'
    return '倾向 AI' if (a+b)>=1 else '倾向非 AI'


class ImageTooSmall(ValueError):
    """Image quality guard. No ONNX inference has been run for this image."""


def read_rgb(path):
    with Image.open(path) as im:
        w, h = im.size
        if min(w, h) < 180:
            raise ImageTooSmall(f"画质不足，已跳过。图片为 {w}×{h}，请使用短边至少 180 像素的原图。")
        im = ImageOps.exif_transpose(im)
        if "A" in im.getbands() or "transparency" in im.info:
            rgba = im.convert("RGBA")
            im = Image.new("RGB", rgba.size, "white")
            im.paste(rgba, mask=rgba.getchannel("A"))
        return im.convert("RGB")


def pixels(im, key):
    size = SIZES[key]
    x = np.asarray(im.resize((size, size), Image.Resampling.BILINEAR), np.float32)
    return np.ascontiguousarray(x.transpose(2, 0, 1) / 127.5 - 1.)


@dataclass(frozen=True)
class Result:
    width: int
    height: int
    ca_views: tuple
    vit_views: tuple
    ca: float
    vit: float
    mean: float
    risk: str
    devices: tuple
    avatar_review: bool = False

    @property
    def score(self):
        return self.mean

    @property
    def hint(self):
        if self.risk == "疑似头像 · 需复核":
            return "疑似头像裁切，3D 渲染或局部裁切可能使分数偏高，需人工复核。"
        if self.risk == "疑似头像 · 两模型高分":
            return "疑似头像裁切，两模型均达到 99.5%，仍需结合原图判断。"
        if self.risk == "模型分歧 · 需复核":
            return "两模型判断不同，需人工复核。"
        return self.risk

    def details(self):
        pairs = zip(self.ca_views, self.vit_views)
        names = ("整图", "左侧", "右侧") if self.width >= self.height else ("整图", "上方", "下方")
        lines = [self.hint, f"{self.width}×{self.height}  ·  AI 均值 {self.mean:.2%}",
                 f"CAFormer {self.ca:.2%}    ViT {self.vit:.2%}"]
        if len(self.ca_views) == 3:
            lines.append("")
            for name, (a, b) in zip(names, pairs):
                lines.append(f"{name}    CAFormer {a:.2%}    ViT {b:.2%}")
        lines.extend(["", "推理设备    " + " / ".join(self.devices), "分数仅供参考，不能据此判定创作过程。"])
        if self.avatar_review:lines.insert(0,"本图符合头像尺寸规则。V6.3 的两个模型均已收到头像标记。")
        return "\n".join(lines)


def _session(path, key, dml, count):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 6
    opts.log_severity_level = 3
    providers = [CPU]
    if dml:
        providers.insert(0, DML)
        opts.enable_mem_pattern = False
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        # Both inputs use the same batch symbol. Keep CPU sessions dynamic.
        if count:
            for name, val in (("batch", count), ("batch_size", count), ("views", count),
                              ("num_channels", 3), ("height", SIZES[key]), ("width", SIZES[key])):
                opts.add_free_dimension_override_by_name(name, val)
    try:
        return ort.InferenceSession(str(path), opts, providers=providers)
    except Exception as error:
        # Some DirectML builds reject fused graphs containing multiple inputs.
        if not dml or "DmlGraphFusion" not in str(error):
            raise
        opts.add_session_config_entry("ep.dml.disable_graph_fusion", "1")
        return ort.InferenceSession(str(path), opts, providers=providers)


def _scores(sess, key, x, avatar):
    """Return one AI score per view, using one avatar flag per batch entry."""
    input_name, output_name = IO_NAMES[key]
    flags = np.asarray(avatar, dtype=np.float32)
    if flags.ndim == 0:
        flags = np.full((len(x), 1), flags.item(), dtype=np.float32)
    elif flags.shape == (len(x),):
        flags = flags[:, None]
    if flags.shape != (len(x), 1) or not np.all((flags == 0.) | (flags == 1.)):
        raise ValueError("avatar 必须为每张输入图提供一个 0 或 1 标记。")
    feeds = {input_name: np.ascontiguousarray(x, dtype=np.float32),
             "avatar": np.ascontiguousarray(flags)}
    y = sess.run([output_name], feeds)[0]
    if y.shape != (len(x), 2) or not np.isfinite(y).all():
        raise ValueError("模型输出维度或数值异常。")
    if key == "vit":
        y = np.exp(y - y.max(axis=1, keepdims=True))
        y /= y.sum(axis=1, keepdims=True)
    if np.any(y < 0) or np.any(y > 1) or not np.allclose(y.sum(axis=1), 1, atol=1e-4):
        raise ValueError("模型分数无效。")
    return tuple(map(float, y[:, 0 if key == "ca" else 1]))


class V63Predictor:
    """Lazy single-user inference sessions. Keep one predictor for a list of images."""

    def __init__(self, model_dir=HERE, device="auto"):
        if device not in ("auto", "cpu", "dml"):
            raise ValueError("device 必须为 auto、cpu 或 dml。")
        self.model_dir = Path(model_dir).resolve()
        self.dml = device != "cpu" and DML in ort.get_available_providers()
        self.sessions = {}
        self.fallback = {}

    def _run(self, key, images, avatar):
        path = self.model_dir / (key + ".onnx")
        if not path.is_file():
            raise FileNotFoundError(f"找不到模型文件 {path}")
        x = np.stack([pixels(im, key) for im in images])
        # One ORT call per model covers the full image and both crops together.
        if self.dml and key not in self.fallback:
            slot = (key, len(images))
            try:
                if slot not in self.sessions:
                    self.sessions[slot] = _session(path, key, True, len(images))
                session = self.sessions[slot]
                scores = _scores(session, key, x, avatar)
                return scores, ("DirectML" if DML in session.get_providers() else "CPU")
            except Exception as error:
                self.fallback[key] = str(error)
                for n in (1, 3):
                    self.sessions.pop((key, n), None)
        slot = (key, 0)
        if slot not in self.sessions:
            self.sessions[slot] = _session(path, key, False, len(images))
        return _scores(self.sessions[slot], key, x, avatar), "CPU"

    def predict_detail(self, image_path):
        im = read_rgb(image_path)
        images = views(im)
        # Square end crops of long images inherit the original non-avatar flag.
        review = is_avatar(*im.size)
        avatar = np.full((len(images), 1), review, dtype=np.float32)
        ca_scores, ca_device = self._run("ca", images, avatar)
        vit_scores, vit_device = self._run("vit", images, avatar)
        a, b = fusion(ca_scores), fusion(vit_scores)
        return Result(*im.size, ca_scores, vit_scores, a, b, (a+b)/2,
                      risk(*im.size, a, b), (ca_device, vit_device), review)

    def predict(self, image_path):
        result = self.predict_detail(image_path)
        return result.ca, result.vit

    def predict_score(self, image_path):
        return self.predict_detail(image_path).mean


def run_cli(predictor, paths):
    failed = False
    for path in paths:
        try:
            res = predictor.predict_detail(path)
            title = "V6.3 头像" if res.avatar_review else "V6.3"
            print(f"{title}  CAFormer={res.ca:.2%}  DINOv2-ViT={res.vit:.2%}  mean={res.mean:.2%}  "
                  f"{len(res.ca_views)} 视图  {'/'.join(res.devices)}  {res.hint}  {path}")
        except ImageTooSmall as exc:
            print(f"V6.3  {exc}  {path}")
        except Exception as exc:
            failed = True
            print(f"V6.3  检测失败  {path}  {exc}", file=sys.stderr)
    return int(failed)


def main():
    parser = argparse.ArgumentParser(description="V6.3 动漫图片检测 · 分数仅供参考")
    parser.add_argument("--model-dir", type=Path, default=HERE, help="V6.3 的 ca.onnx 和 vit.onnx 所在目录")
    parser.add_argument("--device", choices=["auto", "cpu", "dml"], default="auto")
    parser.add_argument("images", nargs="*", help="一个或多个图片路径")
    args = parser.parse_args()
    paths = args.images
    if not paths:
        try:
            from tkinter import Tk, filedialog
            root = Tk()
            root.withdraw()
            try:
                paths = filedialog.askopenfilenames(title="选择图片（可多选）")
            finally:
                root.destroy()
        except Exception:
            parser.error("请在命令行提供图片路径。")
    return run_cli(V63Predictor(args.model_dir, args.device), paths)


if __name__ == "__main__":
    raise SystemExit(main())
