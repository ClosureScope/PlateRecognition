# 模型权重

仓库保留模型定义、训练配置和评测数值。单图推理需要在项目根目录下放置三份模型权重：

| 路径 | 实验采用的轮次 |
| --- | ---: |
| `models/weights/yolo.pt` | 20 |
| `models/weights/svtr.pt` | 79 |
| `models/weights/color.pt` | 73 |

预训练推理权重未随源码仓库分发。如已获取三份实验权重，放置于 `models/weights/` 后可使用 [configs/assets.json](../configs/assets.json) 核对各文件的 SHA-256。上述权重仅用于推理，训练恢复需要完整 checkpoint。

也可以按[复现步骤](REPRODUCIBILITY.md)准备公开数据、自行训练，并用新的权重清单运行 `predict --assets` 或 `evaluate --assets`。YOLO 训练使用单独获取的[通用 COCO 初始化](../models/manifests/generic/yolo11s-pose-coco.json)。
