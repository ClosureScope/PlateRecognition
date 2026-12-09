# 复现步骤

本包可从外部原数据准备任务、训练三个模型、在同版本恢复、运行推理及VAL/TEST，并重现四种baseline评估。TRAIN/VAL成绩来自原实验；当前TEST通过复用不变检测/识别结果并实际补跑138个越界目标完成更新，未重训。唯一版本见configs/evaluation/latest.json。

## 1. 安装

Python3.12，官方锁定uv依赖。CUDA环境包含完整YOLO依赖；CPU环境覆盖Color/SVTR和基础数据/评估。完整测试使用CUDA软件环境也可在CPU上执行。

```bash
bash scripts/setup.sh --cuda
bash scripts/run.sh --cuda python -m plate_recognition --help
# 可移植CPU环境：
bash scripts/setup.sh --cpu
```

## 2. 配置外部数据

编辑`configs/paths.json`，只填写CCPD2019、CCPD-green、CRPD三个独立原始根和一个可写workspace。其余数据由程序在workspace中生成，不要求已有中间产物。来源见`configs/datasets.json`，路径语义见[PATHS.md](PATHS.md)。所有数据与字模不入包。

字模使用公开固定Git版本，文件SHA见`configs/glyph-atlas.json`。配置workspace后：

```bash
python3 scripts/data/setup_glyph_atlas.py --download
# 已有资产时只读核验：
python3 scripts/data/setup_glyph_atlas.py
bash scripts/run.sh --cuda python -m plate_recognition data paths
bash scripts/run.sh --cuda python -m plate_recognition data prepare
bash scripts/run.sh --cuda python -m plate_recognition data verify
```

`data prepare`按作者标注/内容准入和冻结分组算法重建，不修改原图/标签；身份必须匹配v8 reference。无效几何、双排、白牌、特殊字符、空/缺失文本整图排除；官方无牌负样本按规则保留。原始数据下载及裁剪/合成属于独立资产准备，不随训练隐式执行。

## 3. 结果权重与训练初始化

按[模型权重说明](RELEASES.md)获取`models/weights/yolo.pt`、`svtr.pt`、`color.pt`，分别选自第20/79/73轮。`configs/assets.json`固定导出SHA和原checkpoint SHA；张量与原选定模型相同，未量化或改变网络。它们是推理结果，不能用于训练恢复。

```bash
# 提供三份结果权重后，下载通用 COCO 初始化并核对全部资产：
python3 scripts/stage_assets.py --download-generic
python3 scripts/stage_assets.py --verify-only
```

通用初始化只供YOLO从头训练；Color/SVTR随机初始化。不用第三方车牌专项权重初始化自研模型。权重导出身份及逐张量核验记录见`docs/metrics/result_weight_export.json`。

## 4. 准备训练任务

```bash
bash scripts/run.sh --cuda python -m plate_recognition workflow prepare --task all
bash scripts/run.sh --cuda python -m plate_recognition workflow check --job path:jobs/color.json
bash scripts/run.sh --cuda python -m plate_recognition workflow check --job path:jobs/ocr-svtr.json
bash scripts/run.sh --cuda python -m plate_recognition yolo check
```

该步骤验证冻结数据，构建原生TRAIN/VAL裁剪、检测release、五倍OCR合成池和job，并要求合成池独立逐文件重生成核验。只准备Color时可用`--task color`，不需要OCR池。所有中间输出由程序在workspace内创建；已有完整产物复用前核验，部分产物不假装完成。

当前唯一配方为`configs/training.json`：Color真实黄色配额平衡、有效batch64；SVTR真实父牌轮换/长尾合成、物理batch4/累积16/有效64；YOLO P2、长边960、BF16、有效batch64、CCPD逐轮配额。优化器/LR/ES只在`configs/training-control.json`配置。

## 5. 训练与恢复

以下命令会实际训练，准备和检查不会自动执行它们：

```bash
bash scripts/run.sh --cuda python -m plate_recognition yolo train --output path:runs/yolo
bash scripts/run.sh --cuda python -m plate_recognition workflow run \
  --job path:jobs/color.json --output path:runs/color
bash scripts/run.sh --cuda python -m plate_recognition workflow run \
  --job path:jobs/ocr-svtr.json --output path:runs/svtr
```

YOLO默认从training.json读取BF16/CUDA、初始化、batch与worker设置，并自动启用训练控制。LR patience6、factor0.5、cooldown2；ES patience10、min_epochs20、max_epochs1000。监控完整VAL native bbox AP50:95，有效改善阈值0.001；降LR不清零ES，Best按实际最高AP独立保存。最大预算由控制策略决定，不另设冲突的epochs参数。

Color为AdamW/LR0.0003，按balanced accuracy选Best、balanced loss控制；SVTR为AdamW/LR0.00005，按CER选Best。Color/OCR保留各自的当前LR/ES设置。两者TRAIN/VAL均保持原生输入；正式推理尺度见[INPUT_POLICY.md](INPUT_POLICY.md)。

物理batch策略是保守默认，不是目标GPU的容量测量。显存不足时显式调整物理/验证batch、累积或分桶，保持算法输入尺度；CPU机制测试需显式指定CPU/FP32及对应batch策略。框架imgsz640仅为兼容元数据，不再次缩放实际长边960输入。

每轮保存TRAIN/VAL损失、任务指标、LR、耗时、配置/源码/数据身份、Best和完整恢复状态。用`--stop-after-epoch 1`可有界停止。恢复必须使用新的输出目录及相同配方/源码/数据：

```bash
# YOLO：重复当前配方，提供父完整checkpoint SHA
bash scripts/run.sh --cuda python -m plate_recognition yolo train \
  --output path:runs/yolo-child \
  --resume path:runs/yolo/framework/weights/recovery.pt \
  --resume-sha256 <父recovery.pt的SHA256>

# SVTR；Color同样使用对应job
bash scripts/run.sh --cuda python -m plate_recognition workflow run \
  --job path:jobs/ocr-svtr.json --output path:runs/svtr-child \
  --resume path:runs/svtr/recovery.pt --parent-sha256 <父recovery.pt的SHA256>
```

YOLO恢复模型/EMA/AdamW/控制器与完整轮次，未保证完整dataloader/RNG逐位回放，部分轮次按完整边界重跑。Color/SVTR恢复模型/优化器/控制器/RNG和采样。拒绝源码/配置/数据差异，不支持旧版本迁移绕过。结果权重不含恢复状态。

## 6. 推理及自留VAL/TEST

单图推理默认CPU FP32，批量VAL/TEST默认CUDA；可用显式设备/精度参数覆盖。脚本的`--cuda`选择包含YOLO依赖的软件环境，不强制推理使用GPU。单图普通路径不需要数据配置：

```bash
bash scripts/run.sh --cuda python -m plate_recognition predict \
  --image /path/to/scene.jpg --output /path/to/prediction.json

SPLIT_SHA=$(python3 -c 'import json; print(json.load(open("docs/raw-data-reference-v8.json"))["split_manifest_sha256"])')
bash scripts/run.sh --cuda python -m plate_recognition evaluate \
  --split val --split-sha256 "$SPLIT_SHA" --device cuda:0 --precision bf16 \
  --output path:runs/val
bash scripts/run.sh --cuda python -m plate_recognition color evaluate \
  --split val --split-sha256 "$SPLIT_SHA" --device cuda:0 --output path:runs/color-val
```

完整系统默认同时输出文字和颜色，Color独立于OCR成功。GT OCR、预测裁剪OCR、定位和颜色分别计数。TEST需冻结VAL选型后显式改为`--split test --allow-test`，使用新输出目录。`--limit`只能作诊断，`--resume`核验既有协议和完整JSONL身份。漏检、裁剪失败、空文本和额外输出保留在相应分母。

协议保留检测floor0.001/NMS0.5/工作阈值0.25、文字无关polygon IoU≥0.5匹配。自研文字忽略规定分隔符；指标定义和最终成绩见[RESULTS.md](RESULTS.md)。新训练模型应建立新asset清单并用`--assets`指定，不改写保存实验身份。

## 7. 四baseline TEST

独立环境、官方资产、cohort准备和断点续评见[BASELINES.md](BASELINES.md)。系统需要CMake/C++/pkg-config/OpenCV开发库以构建EasyPR，PP-Vehicle使用独立Paddle环境。

```bash
bash scripts/evaluation/run_baselines.sh setup --download --build-easypr
bash scripts/evaluation/run_baselines.sh prepare --output path:runs/baselines
bash scripts/evaluation/run_baselines.sh verify --output path:runs/baselines
bash scripts/evaluation/run_baselines.sh run --model hyperlpr3 --allow-test --output path:runs/baselines
bash scripts/evaluation/run_baselines.sh run --model ppvehicle --allow-test --output path:runs/baselines
bash scripts/evaluation/run_baselines.sh run --model easypr --allow-test --output path:runs/baselines
bash scripts/evaluation/run_baselines.sh run --model nvidia --allow-test --output path:runs/baselines
bash scripts/evaluation/run_baselines.sh summarize --output path:runs/baselines
```

已有cohort时不重复prepare，直接verify。四方案使用同一冻结TEST；NVIDIA仅GT裁剪OCR。官方baseline严格Unicode，不能宣称与自研文字归一化口径完全相同。

## 8. 验证与桌面程序

```bash
QT_QPA_PLATFORM=offscreen bash scripts/run.sh --cuda python -m pytest -q
python3 scripts/check_results.py
bash scripts/run.sh --cpu python -c 'from plate_recognition.evaluation.current import validate_current; validate_current()'
```

测试使用锁定的 CUDA 软件环境，并可在 CPU 上运行。相关集成测试需要先部署公开字模和三份实验权重，缺少外部资产时会跳过对应的检查。`check_results.py` 核对发布的成绩和轮次。正式评估命令见[当前 TEST 说明](TILED_TEST_RESULTS.md)。

Python 推理接口和 GUI 复用相同的模型与处理流程，见[推理接口](DESKTOP.md)。
