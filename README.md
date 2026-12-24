# Pin2 · Task 27

Pin2 从 Bench2Dex Task 27 的顶视 RGB 中估计灰白紫纹大球圆心和木箱开口中心。给定一段已经发生的操作，它能分别测量球、箱及二者相对位置的变化。适用于在本地筛选值得复查的片段。

公开版提供两份 **v1.0.0** 权重、CPU 推理、几何测量、可选本地历史检索代码、网络结构和训练核心。历史图像、关节记录、检索库和逐帧标注由数据持有者保管。你可以直接分析自己的合规片段，无需下载数据集或重训。

[给 Codex 的简短说明](CODEX.md) · [验证结果与限制](RESULTS.md) · [文件校验](SHA256SUMS)

**快速运行**

使用 Python 3.11。在仓库根目录运行以下命令。

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python probe.py selftest
.venv/bin/python probe.py fields
```

没有本地历史库时，自测运行两次合成输入推理，检查重载、倒序一致性及空白拒答。预期输出包含 `"status":"ok"`、`"mode":"synthetic"` 和 `"history":false`。自测只验证软件与权重能运行，物理场景表现见结果页。

**测量自己的图像**

准备一张同机位 640×480 顶视图，保持原始几何和颜色。以下示例也可用于一系列按时间排序的帧。

```python
import cv2
import numpy as np
from probe import analyze_rgb

paths = ["top_0000.jpg", "top_0005.jpg"]
frames = np.stack([cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB) for p in paths])
ticks = np.array([0, 5], dtype=np.int64)
report = analyze_rgb(frames, ticks)
print(report["status"], report.get("metrics"))
np.savez("clip.npz", rgb=frames, ticks=ticks, view=np.array("top"))
```

```bash
.venv/bin/python probe.py analyze clip.npz
.venv/bin/python pair.py clip.npz
```

- NPZ 只接受 `rgb`、`ticks`、`view`。RGB 使用 uint8，形状为 [T,480,640,3]，T 在 1 至 241 之间。拍号为严格递增非负整数，view 为标量字符串 top。压缩前后分别不超过 300 MB。名义控制频率 20 Hz。
- 单帧输出两个中心。坐标以原图左上为原点，向右和向下为正，单位像素。多帧另给出净位移 ball_move、box_move，两位移向量之差的长度 relative_move，以及起距减末距 closing。正值表示两中心投影更近。
- pair.py 比较沿用起点箱心和使用末拍箱心的距离缩短量。固定箱心分支用已舍入的坐标计算。两个分支共享观测，不会改变实发动作。没有独立参照时只能报告分歧。
- peak 与 margin 是热图响应和峰差。单帧定位可能返回 unknown，任一帧缺测时整段 metrics 为空。请复核遮挡、出画和机位。仅靠这些量无法确定高度、接触、入箱、成功或未执行动作的后果。

**模型文件**

[pin2.onnx](pin2.onnx) 为 OpenCV DNN 的默认 CPU 权重，opset 17。[pin2.safetensors](pin2.safetensors) 与 [net.py](net.py) 可直接在 PyTorch 中加载。两者使用相同的 514,642 个可训练参数。输入经面积缩放至 320×240，按 RGB 和 NCHW 排列，除以 127.5 后减 1。网络输出 [B,2,60,80] 热图。具体解码与拒答规则见 [vision.py](vision.py)。

如需比对两份权重，在上述环境额外安装 PyTorch 和 safetensors 后运行 `python verify_weights.py`。已在 PyTorch 2.7.0、safetensors 0.8.0 测试。[training.py](training.py) 保留原训练的增强与损失函数，draw 读取 [B,240,320,3] uint8 和原图像素坐标 [B,2,2]，目标顺序为球、箱，−2 表示未知。训练的私有数据加载流程未随附。

**可选历史检索**

[history.py](history.py) 和 [motion.py](motion.py) 支持本地兼容历史库。只有数据持有者已准备好目录时，才可使用 list、record、find、similar、evidence 与 analyze --nearest。无库时这些命令会明确返回 unsupported。已有库可用 `python history.py rebuilt.npz` 及 `python history.py rebuilt.npy --fingerprints` 向新路径重建索引与指纹。

兼容目录 history/ 下的 catalog.json 是 id、family、n 的数组，每个 id 为 16 位小写十六进制字符串。data/ 下每局的 .rgb 按每五拍顶视、左双目依次连接原 JPEG，.npz 含 t、offsets、q、u、sha。offsets 每行给顶视起点、左双目起点和结束偏移，q/u 为每拍 52 轴弧度记录，sha 为 .rgb 文件的 SHA-256 字节数组。完整库另需 axes.json、index.npz 和 fingerprints.npy。本库默认忽略本地数据文件。
