# V6.7 使用方法

解压到同一个文件夹，保留 `ca.onnx` 和 `vit.onnx` 的文件名。两份模型都能独立输出中文。需要综合分数时请同时使用两份模型。测试范围和局限见 [V6.7 测试报告](TEST_REPORT.md)。

## 开始检测

公开发布包中已附带 [detect.py](detect.py)，与页末的 Python 示例一致。建议使用 Python 3.11。示例使用 CPU，首次安装依赖后可以离线使用。

1. 将发布包全部解压，确认 `detect.py`、`ca.onnx`、`vit.onnx` 在同一个目录中。
2. 在解压目录中运行 `python -m pip install -r requirements.txt`。
3. 运行 `python -X utf8 detect.py "待检测图片.png"`，替换为实际路径。短边至少 180 像素。

示例按每个视图打印原始中文提示、方向、置信度和位置。两模型的 AI 分取平均，综合分达到 50% 判为倾向 AI 生成。长短边比大于 1.3 时，分别检测整图与两端正方形裁切，再按下方代码合并。局部提示不计入分数。

## 如何看结果

| 标记 | 怎么读 |
|---|---|
| AI率↑ | 当前 AI 分高于模型内部去掉该特征方向后的对照分 |
| AI率↓ | 当前 AI 分低于对照分 |
| 影响很小 | 分差绝对值小于 0.05 个百分点 |
| 证据不足 | 未达到报告条件 |

内部对照沿用 V6.5 的冻结分类头。箭头只表示这一张图、这个视图和这个模型的方向，同一画面特征在另一张图上可能相反。各项不能相加。AI 分是分类分数，不能用来认定创作来源。

部位坐标按当前视图左上角起算。两眼、光影等跨区比较只标出一个响应格。置信度估计线索和位置与自动标注的吻合程度。光影方向仍属实验项，详见[测试报告](TEST_REPORT.md)。

## 九个方面和十条输出

耳廓和口齿分别输出。表中顺序与两个 ONNX 的 review_reasons、review_confidence 和 review_maps 一致。三项 V6.6 部位提示和十四项原画面特征也保留。

| 列号 | 检查内容 | 实际检测的线索 | 解读限制 |
|---|---|---|---|
| 0 | 手指 | 手部多条指状暗线汇合 | 需要人工数手指，手势和遮挡也可触发 |
| 1 | 关节 | 肘部或膝部附近明显折弯 | 正常屈肘、屈膝也可能出现 |
| 2 | 两眼 | 两侧眼部暗区分布不同 | 不能确定瞳孔畸形，侧脸和眨眼也有差异 |
| 3 | 耳廓 | 耳部短线断点密集 | 可能来自头发或耳饰 |
| 4 | 口齿 | 口部亮区出现深浅交替 | 需核实是否为牙齿及牙齿边界 |
| 5 | 光影 | 脸部与衣物左右明暗方向相反 | 实验项，受固有色、材质和多光源干扰 |
| 6 | 人物与背景 | 人物外缘一段反差较弱 | 也可能是虚焦、浅色或刻意柔化 |
| 7 | 空间关系 | 背景两段长线疑似错位 | 不重建三维场景或计算真实消失点 |
| 8 | 文字与签名 | 文字形区域笔画零碎 | 不读出文字，不鉴定签名，也不能确认乱码 |
| 9 | 饰品连接 | 配饰周围线条中断 | 头饰样本较多，需要人工核实悬空或穿插 |

各项均为局部观察线索，与 AI 分类分开显示。它们不改变原分类结果。自动标签由姿态、部位和文字区域模型配合像素测量构成，不能代替人工逐项鉴定。

## 单独调用 ONNX

两份文件均内置分支参数、提示词表和阈值，支持单文件推理。使用可处理 opset 14、字符串与浮点输出的 ONNX Runtime。已测试 CPU 以及 DirectML 优先、CPU 配合的会话。运行检测不需要下载教师模型、额外的解释程序或联网。以下示例负责合并视图和计算双模型均值。

输入、分类分数和视图裁切规则沿用 V6.6 的设置。N 为视图数。图片经过方向校正，透明部分合成白底，RGB 双线性缩放，转 float32 NCHW，除以 127.5 后减 1。CAFormer 输入 input 为 384×384，ViT 输入 pixel_values 为 512×512。第二输入 avatar 为 float32 [N,1]，原图宽高比在 0.9 至 1.1 且最长边不超过 640 时取 1，其余取 0。

| 输出名 | 形状 | 含义 |
|---|---|---|
| output 或 logits | [N,2] | CAFormer 第 0 列即 AI 分。ViT 按行 Softmax 后取第 1 列 |
| reasons、confidence | [N,14] | 原画面特征及置信度 |
| evidence、impact | [N,14] | 简化箭头或其他标记、保留的内部分差数值 |
| part_reasons、part_confidence | [N,3] | 发丝、眼周笔触和衣饰纹样 |
| part_maps | [N,3,24,24] | 上述部位的位置响应 |
| review_reasons、review_confidence | [N,10] | 新增中文提示与置信度 |
| review_maps | [N,10,24,24] | 新增提示的位置响应 |

每份模型有 11 个输出。旧调用方如果按固定数量解包，建议改用名称。evidence 已改为短词，依赖旧中文句子做匹配的程序也需更新。所有未达门槛的新增项返回「证据不足」、0、全零位置图。0 不能用于推断画面正常。

## 可直接运行的 Python 示例

```python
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
```
