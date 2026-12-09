# 四个官方 Baseline：final-v8 TEST 评估

2026-11-15 最新状态：四项完整 TEST 均已完成。全部预测重算与 summary 一致，成员无遗漏或重复。结果见 [最终成绩](RESULTS.md)。以下为新机器的完整复现步骤。

统一入口为 `scripts/evaluation/run_baselines.sh`，配置为 `configs/baselines.json`，官方资产身份为 `configs/baseline-assets.json`。推理代码不导入其他工作树代码，不依赖自训 YOLO/SVTR 模型。

| 名称 / 参数 | 输入 | 模型与当前运行配置 | 状态 |
|---|---|---|---|
| HyperLPR3 / `hyperlpr3` | 原始场景 | 官方 hyperlpr3 0.1.3，20230229 ONNX，官方 high 检测档（640），ORT CPU | 完整 TEST 已完成 |
| PP-Vehicle / `ppvehicle` | 原始场景 | PaddleDetection release/2.8.1，PP-YOLOE-l 车辆检测 → 车牌专用 PP-OCRv3 det/rec，Paddle 3.2.2 GPU | 完整 TEST 已完成 |
| EasyPR / `easypr` | 原始场景 | 原项目提交 c32d69c50439f02b3ab9b4230048b2895d876d16；原 SVM/ANN/中文分类器，OpenCV 4.6.0 C++ | 完整 TEST 已完成 |
| NVIDIA TAO LPRNet / `nvidia` | GT 四角裁剪 | NGC deployable_onnx_v1.1 中文 ONNX、官方中文字典，RGB /255、96×48，ORT CPU | 完整 TEST 已完成 |

PP-Vehicle 使用官方车牌专项权重，不是通用 PP-OCRv5。适配器保留官方车辆门控、裁剪、DB 检测、CTC 解码及预处理，记录每块检测牌的位置及原始中文文本；不采用可视化接口的省份拼音显示替换或每车只显示最后一块牌的折叠。EasyPR 仅加入旧 OpenCV 常量头和官方已有的 3.2+ 模型加载宏，没有改原算法、分类器或阈值；关闭 GUI。NVIDIA 使用官方 CTC 合并与 blank 处理，并保留官方至少 3 个有效字符的输出条件。

两份新独立环境：`environments/baselines`（其余三项）与 `environments/paddle-baseline`（PP-Vehicle）。它们各有 `pyproject.toml` 和 `uv.lock`，原 CPU/CUDA 锁未改动。GPU 在 Codex 沙箱内不可见，PP-Vehicle 检查已在用户允许的原生 GPU 环境完成。

大型资产不写入 Git。官方资产统一由显式 `setup` 下载到workspace下的应用资产目录；不依赖其他工作树、开发机链接或预先部署的baseline资产。若上游字节变动，校验失败会停止，不替换成其他模型。EasyPR 源归档的 SHA、内嵌提交及逐文件 SHA 均已固定。

## 准备和检查（不会推理真实 TEST/VAL）

以下命令在 main 内运行：

```bash
# 已准备好的本机：复核依赖及资产；没有任何模型推理
bash scripts/evaluation/run_baselines.sh setup

# 另机首次准备：需要系统 cmake/g++/pkg-config 和 OpenCV 开发库
bash scripts/evaluation/run_baselines.sh setup --download --build-easypr

# 每次仅推理程序生成的空白图
bash scripts/evaluation/run_baselines.sh check --model hyperlpr3
bash scripts/evaluation/run_baselines.sh check --model ppvehicle
bash scripts/evaluation/run_baselines.sh check --model easypr
bash scripts/evaluation/run_baselines.sh check --model nvidia
```

## 数据准备及完整 TEST

配置 `configs/paths.json` 的三个独立原始根和workspace。先完成 `data prepare|verify`，不需要预先提供split、cohort或GT裁剪；这些目录由程序在workspace创建。然后执行：

```bash
bash scripts/evaluation/run_baselines.sh prepare --output path:runs/baselines
```

`prepare`严格核对冻结 split SHA，从作者原图/四角生成原生透视 GT 裁剪，保留负样本与多牌场景，
按样本 ID 和目标序号生成稳定文件名；不推理、不修改 split、不执行 OCR 尺度处理。
已有同名裁剪必须像素完全一致；cohort 已存在时拒绝覆盖，使用 `verify`。
新清单使用命名路径，部署位置变化不改样本身份。该步骤会读取完整 TEST 图像并产生约四万张裁剪。

完整运行使用新输出目录，避免与原实验协议混合。下列示例可以重新生成四项预测：

```bash
# 核验全部 TEST 原图/裁剪/标签，不推理
bash scripts/evaluation/run_baselines.sh verify --output path:runs/baselines

# 每项单独运行；显式 --allow-test 是实际 TEST 推理的必要条件
bash scripts/evaluation/run_baselines.sh run --model hyperlpr3 --allow-test --output path:runs/baselines
bash scripts/evaluation/run_baselines.sh run --model ppvehicle --allow-test --output path:runs/baselines
bash scripts/evaluation/run_baselines.sh run --model easypr --allow-test --output path:runs/baselines
bash scripts/evaluation/run_baselines.sh run --model nvidia --allow-test --output path:runs/baselines
bash scripts/evaluation/run_baselines.sh summarize --output path:runs/baselines
```

默认新输出为workspace内的 `reproduction/runs/baselines/<模型>/`，每项独立写 `predictions.jsonl`、`summary.json`、`protocol.json`、`runtime.json` 和源码快照。相同命令可继续未完成记录，源码/配置/资产身份变化或重复 ID 会拒绝续跑；损坏的 JSONL 会明确报错。可用 `--output` 选择另一新目录，不能覆盖旧实验。

完整系统使用原图，按与文本无关的 polygon IoU≥0.5 最大数量匹配；Exact Match 和 Recall 均为正确整牌数/全部 GT 牌，Precision 为正确整牌数/全部输出牌。场景全对要求全部 GT 牌正确、无额外输出且无失败。空检测文本仍计入输出分母，未匹配输出仍计入总体/来源 Precision。

OCR-only 只读取对应冻结 GT 裁剪，Exact Match 和字符编辑距离 CER 包含所有 GT 牌；没有检测能力，不报告端到端指标。严格比较 Unicode 原始文本，不删除分隔符、不纠正易混字符、不使用 GT 文字纠错。

固定保留 blue/green/yellow/white 和 CCPD/CCPD-Green/CRPD 分组。冻结 v8 排除白牌，因此 white 支持数为 0，指标为 null，不从其他集合补样本。颜色 Precision 以几何匹配的 GT 色归属输出，未匹配输出放入 unknown；每个颜色的场景全对率使用含该颜色 GT 的完整场景。完整 TEST 成员保持不变；没有采样、难例过滤、VAL 推理或 TEST 调参。
