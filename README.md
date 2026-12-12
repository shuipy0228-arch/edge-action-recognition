# Edge Action Recognition

用 11 帧人体骨架做六类时序分类，提供躯干归一化、滑动窗口、1D CNN 和 INT8 输入转换。

```text
17 × (x, y) → Torso normalization → 11 × 34 window → 1D CNN → 6 logits
```

## 快速开始

推荐使用 Python 3.11 和独立虚拟环境。在仓库根目录执行以下命令。

```bash
python -m pip install -r requirements.txt
python demo.py
python -m pytest -q
```

示例用合成骨架模拟手腕移动，输出窗口形状 `(1, 11, 34)`、INT8 输入大小 `374 bytes` 和分类输出形状 `(1, 6)`。

## 工程接口

- [pose.py](pose.py) 根据肩部和髋部估计中心与躯干长度，减少平移和尺度变化对分类的影响。
- [pipeline.py](pipeline.py) 接收按 COCO 顺序排列的 17 个二维点。传入 `None` 或非有限坐标时重置窗口，避免拼接不连续的观测。
- [model.py](model.py) 用 PyTorch 重写时序分类器，包含两层一维卷积和全局平均池化。模型接收浮点输入，返回未归一化分数。

## 部署边界

INT8 示例单独验证输入打包、舍入和饱和裁剪。接入实际模型时应使用该模型的量化参数，并保持训练与推理预处理一致。示例使用随机权重，不含真实人体数据、板端固件、厂商 SDK 或训练权重，不能用于实际预警。
