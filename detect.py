import sys, os, ctypes
from pathlib import Path
if sys.platform == "win32" and sys.maxsize > 2**32:
    runtime = ctypes.WinDLL(str(Path(os.environ["SystemRoot"]) / "System32/msvcp140.dll"))
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

if len(sys.argv) != 2:
    raise SystemExit('请运行 python detect.py "图片路径"')
with Image.open(sys.argv[1]) as src:
    rgba = ImageOps.exif_transpose(src).convert("RGBA")
im = Image.new("RGB", rgba.size, "white")
im.paste(rgba, mask=rgba.getchannel("A"))
w, h = im.size
s = min(w, h)
if s < 180:
    raise SystemExit("图片短边不足 180 像素")
views = [im]
labels = ["整图"]
if max(w, h) / s > 1.3:
    views += [im.crop((0, 0, s, s)), im.crop((w-s, h-s, w, h))]
    labels += ["左侧", "右侧"] if w > h else ["上方", "下方"]
avatar = np.full((len(views), 1), .9 <= w/h <= 1.1 and max(w,h) <= 640, np.float32)

def detect(key, size):
    model = Path(__file__).with_name(key + ".onnx")
    session = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])
    x = np.stack([np.asarray(v.resize((size, size), Image.Resampling.BILINEAR),
                             np.float32).transpose(2, 0, 1) for v in views]) / 127.5 - 1
    outputs = session.run(None, {session.get_inputs()[0].name: x, "avatar": avatar})
    d = dict(zip([v.name for v in session.get_outputs()], outputs))
    if key == "ca":
        scores = d["output"][:, 0]
    else:
        z = d["logits"]
        p = np.exp(z - z.max(axis=1, keepdims=True))
        scores = p[:, 1] / p.sum(axis=1)
    for i, name in enumerate(labels):
        print(key, name, f"AI 分 {scores[i]:.2%}")
        for reason, arrow, c in zip(d["reasons"][i], d["evidence"][i], d["confidence"][i]):
            if c > 0:
                print("  ", arrow, reason, f"置信度 {c:.1%}")
        for prefix in ("part_", "review_"):
            for j, c in enumerate(d[prefix + "confidence"][i]):
                if c > 0:
                    row, col = divmod(int(d[prefix + "maps"][i, j].argmax()), 24)
                    note = "光影实验项，可靠性低" if prefix == "review_" and j == 5 else "复核"
                    print("  ", note, d[prefix + "reasons"][i, j], f"置信度 {c:.1%}",
                          f"从左 {(col+.5)/24:.0%}，从上 {(row+.5)/24:.0%}")
    full = float(scores[0])
    if len(scores) == 1:
        return full
    top = float(max(scores[1:]))
    if top > full and top >= .85:
        return .35 * full + .65 * top
    return max(full, (full + top) / 2)

ca, vit = detect("ca", 384), detect("vit", 512)
score = (ca + vit) / 2
print(f"CAFormer {ca:.2%}   ViT {vit:.2%}   综合 AI 率 {score:.2%}")
print("倾向 AI 生成" if score >= .5 else "倾向非 AI")
