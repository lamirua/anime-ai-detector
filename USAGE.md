# V6.3 使用方法

请把 `ca.onnx`、`vit.onnx` 和 [v63_infer.py](v63_infer.py) 解压到同一目录。运行依赖见 [requirements.txt](requirements.txt)。[训练说明](TRAINING.md)与[评测报告](TEST_REPORT.md)分别介绍模型的训练和测试。

常规图片和头像共用这两个模型，每种架构各有一个网络。程序按原图尺寸计算
头像标记并传给两个网络，无需另外下载头像文件。旧版脚本若只传入图像张量，
会缺少必需的 `avatar` 输入。请使用配套脚本，或参照下文的 ONNX Runtime 接口说明。

V6.3 是从 V6.1 蒸馏得到的实验版。每种架构沿用一套冻结的常规图主干，
用常规和头像教师的分数训练共享分类头。头像输入会改变隐藏单元的响应，
所有图片都经过同一主干和同一分类头。程序仍需运行 CAFormer 与 ViT 各一次。

## 在 Windows 上使用便携包

建议使用 64 位 Python 3.11。需要图片选择窗口时，请保留 Python 的 Tcl/Tk 组件。
在解压文件夹打开 PowerShell，首次使用时执行以下两行。若电脑上只有 py 命令，
可将第一行开头的 python 换成 py -3.11。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install numpy Pillow onnxruntime
```

安装依赖需要网络或离线安装包，之后可在本机离线检测。
执行下面的命令打开图片选择窗口，可多选。结果会显示在 PowerShell 中。

```powershell
.\.venv\Scripts\python.exe .\v63_infer.py
```

也可以在命令中指定一个或多个文件。请把示例路径换成自己的图片路径。

```powershell
.\.venv\Scripts\python.exe .\v63_infer.py "D:\图片\游戏头像.png"
.\.venv\Scripts\python.exe .\v63_infer.py "D:\图片\插画.jpg" "D:\图片\双拼图.png"
```

若模型与脚本分开存放，请用 --model-dir 指定同时包含 ca.onnx 和 vit.onnx 的
文件夹。以下命令还会强制使用 CPU，方便排查显卡驱动问题。

```powershell
.\.venv\Scripts\python.exe .\v63_infer.py --device cpu --model-dir "D:\模型\V6.3" "D:\图片\宽图.jpg"
```

## 可选的 DirectML 加速

Windows 用户可另建环境安装 DirectML 版 ONNX Runtime，避免与 CPU 版混装。
前两行仅需执行一次，第三行使用新环境检测图片。

```powershell
python -m venv .venv-dml
.\.venv-dml\Scripts\python.exe -m pip install numpy Pillow onnxruntime-directml
.\.venv-dml\Scripts\python.exe .\v63_infer.py --device dml "D:\图片\宽图.jpg"
```

默认设备参数为 auto。DirectML 不可用时可以指定 --device cpu。比较设备结果
时请使用同一张图片和相同的模型文件。接近分界线时要留意浮点计算的小幅差异。

## 结果怎么看

每张图分别得到 CAFormer 和 ViT 的 AI 倾向分数。最终分数为两路分数的算术
平均值。评测按未四舍五入的均值判定，达到 0.5（50%）计为 AI，低于 0.5
计为非 AI 候选。若两路判断相反、分数接近 50% 或出现复核提示，请结合清晰
原图和来源复查。

```text
误报率 = 被判为 AI 的非 AI 候选数 ÷ 参与该项评测的非 AI 候选总数
检出率 = 被判为 AI 的 AI 图片数 ÷ 参与该项评测的 AI 图片总数
```

请结合[评测报告](TEST_REPORT.md)中的样本量、误报率和检出率评估适用性。严重裁切、
反复压缩或游戏渲染都可能影响结果。同一张图经过不同处理后的结果具有相关性。
模型分数不能证明作者的创作过程。非 AI 候选也可能是游戏截图或三维渲染，
低分不能证明作品为纯手绘。

## 从 Python 调用

将以下代码保存为解压文件夹中的另一个 Python 文件，替换图片路径，在该文件夹
运行。多张图片可复用同一个实例，避免重复加载模型。

```python
from v63_infer import V63Predictor, ImageTooSmall

detector = V63Predictor(model_dir=".", device="auto")
for path in ["游戏头像.png", "宽图.jpg"]:
    try:
        result = detector.predict_detail(path)
    except ImageTooSmall as exc:
        print(path, exc)
        continue
    print(path, result.ca, result.vit, result.mean)
    print(result.details())
```

## 直接接入 ONNX Runtime

每个模型都需要两个输入。一个是图像张量，另一个是尺寸标记 avatar。B 表示
该批次的视图数量，两个输入的第一维必须一致。

```text
ca.onnx
  input          float32  [B, 3, 384, 384]
  avatar         float32  [B, 1]
  输出 output 已含 Softmax，取 output[:, 0] 作为各视图的 AI 分数。

vit.onnx
  pixel_values   float32  [B, 3, 512, 512]
  avatar         float32  [B, 1]
  输出 logits 需沿类别轴做 Softmax，取第二列（索引 1）作为各视图的 AI 分数。
```

### 预处理流程

1. 按 EXIF 校正方向，透明区域铺白底，转成 RGB。短边不足 180 像素时跳过。
2. 用校正后的原图尺寸确定 avatar。宽度除以高度在 0.9 到 1.1 之间（含两端），
   且长边不超过 640 像素时填 1.0，其余填 0.0。这个标记只描述图片尺寸。
3. 长边与短边之比大于 1.3 时，保留整图，再从左右或上下两端分别裁取一个
   正方形，边长等于原图短边。三个视图都沿用原图的 0.0 标记。请勿按裁切后
   或缩放后的正方形尺寸重新判断 avatar。其余图片只取整图一个视图。
4. 对每个视图分别双线性缩放至两路所需尺寸。使用 RGB 通道顺序和 NCHW 排列，
   转为 float32，像素值除以 127.5 再减 1。

### 批量输入示例

```text
一张 320×320 的小方图只用整图，B 为 1，avatar 为 [[1.0]]。
一张 900×900 的大方图只用整图，B 为 1，avatar 为 [[0.0]]。
一张 1200×600 的宽图按整图、左侧、右侧排列，B 为 3，avatar 为
[[0.0], [0.0], [0.0]]。即使两端裁切都是 600×600，也沿用原图标记。
```

如果图像张量已准备好，下面用 NumPy 和两个 ONNX Runtime 会话演示取分。
ca_session 和 vit_session 分别加载两个模型。ca_batch 和 vit_batch 为同一张
宽图的三视图张量，顺序一致。np.exp 前先减去行最大值以避免溢出。

```python
import numpy as np

avatar = np.zeros((3, 1), dtype=np.float32)
ca_feed = {"input": ca_batch, "avatar": avatar}
vit_feed = {"pixel_values": vit_batch, "avatar": avatar}
ca = ca_session.run(["output"], ca_feed)[0][:, 0]
logits = vit_session.run(["logits"], vit_feed)[0]
p = np.exp(logits - logits.max(axis=1, keepdims=True))
vit = (p / p.sum(axis=1, keepdims=True))[:, 1]

def fuse(values):
    full, left, right = map(float, values)
    local = max(left, right)
    if local > full and local >= 0.85:
        return 0.35 * full + 0.65 * local
    return max(full, (full + local) / 2)

score = (fuse(ca) + fuse(vit)) / 2
print(score)
```

竖长图的上下裁切使用相同的融合公式。只有一个视图时，直接取该视图的两路
分数平均值。拼接图中的局部高分可能影响整张图的结果，建议拆开后分别复核。

## 核对文件

在解压文件夹运行以下 PowerShell 命令，可检查模型文件是否完整。

```powershell
Get-FileHash -Algorithm SHA256 -Path .\*.onnx | Format-List Path,Hash
```

请按文件名核对以下 SHA-256，英文字母大小写不影响比较。

```text
ca.onnx
c9f682d017df13bf7d18428d9e5148dc156533bc392ab5c4fa8b782624c37297

vit.onnx
1e06b499b5dc71dc86b68058596125522225a7582bde554884a77b4804f129a7
```
