<div align="center">

# Plate Recognition

**面向自然场景的中国单排车牌端到端识别系统**

[![Python 3.12](https://img.shields.io/badge/Python-3.12-2B5B84?style=flat-square)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.6+-B85D3B?style=flat-square)](pyproject.toml)
[![PySide6 GUI](https://img.shields.io/badge/GUI-PySide6-2E7D6B?style=flat-square)](docs/DESKTOP.md)
[![Managed by uv](https://img.shields.io/badge/env-uv-4A5568?style=flat-square)](scripts/setup.sh)

[核心特性](#核心特性) · [实验结果](#实验结果) · [数据与方法](#数据与方法) · [快速开始](#快速开始) · [项目结构与文档](#项目结构与文档)

</div>

---

从任意分辨率自然场景图像中定位车牌四角、在原图完成透视矫正，并由解耦的双分支分别输出车牌号码与蓝 / 绿 / 黄三类底色。在包含 **39,128 张图像、39,694 块车牌** 的固定测试集上，端到端整牌 Recall 达 **91.40%**，场景全对率达 **89.40%**，较最优开源基准 HyperLPR3 分别提升 **+11.44 pp** 与 **+11.39 pp**。

![从场景检测到车牌文字与颜色的推理流程](assets/architecture-pipeline.png)

## 核心特性

- **高分辨率四角定位**：基于 YOLO11s-pose 新增步幅为 4 的 P2 检测层，联合预测外接框与四角关键点；大图结合 960 px 原尺度重叠分块与整图推理，测试集四边形定位 Recall 达 **99.87%**。
- **原生尺度双分支识别**：按预测四角在原图做透视矫正并保留原生采样尺度；文字分支 **NativeSVTR + CTC** 在 GT 裁剪上整牌准确率达 **91.61%**（CER **1.69%**），独立 **Color CNN** 颜色准确率达 **98.49%**，OCR 失败不阻塞颜色输出。
- **防泄漏数据与长尾治理**：联合 CCPD2019、CCPD-green 与 CRPD 经严格规则准入，按同图与同牌号连通分量执行 8∶1∶1 防泄漏划分；针对字符与颜色长尾设计下采样、等量重采样及动态退化合成池。
- **完整工程与可复现交付**：提供单图 CLI、Python API 与 PySide6 桌面端 GUI（默认 CPU FP32 即可直接运行），并配套可核验的数据重建、严格断点恢复及四项开源基准的独立评测流程。

---

## 实验结果

### 端到端整牌识别

所有系统在同一冻结 TEST 集（**39,128 张图像、39,694 块车牌**，含 301 张官方无牌图像）上评测：先按文字无关的四边形 IoU ≥ 0.5 匹配车牌，再比对整牌文字。Recall 以全部标注车牌为分母，Precision 以全部超过工作阈值的检测（含空文本与多余检测）为分母；场景全对要求图内所有车牌识别正确且无多余检测。

| 系统 | 正确识别数 | 整牌 Recall | 整牌 Precision | 场景全对率 |
| --- | ---: | ---: | ---: | ---: |
| **本系统（YOLO P2 + NativeSVTR）** | **36,279** | **91.40%** | **88.75%** | **89.40%** |
| HyperLPR3 | <ins>31,738</ins> | <ins>79.96%</ins> | <ins>80.19%</ins> | <ins>78.01%</ins> |
| PP-Vehicle | 27,392 | 69.01% | 66.34% | 62.68% |
| EasyPR | 8,105 | 20.42% | 27.39% | 18.24% |

> [!NOTE]
> 粗体表示该列最优成绩，下划线表示最优基准成绩。自研系统评分时忽略指定分隔符（空格、`·`、`•`、`-`、`.`），开源基准按原始 Unicode 严格比对，不纠正易混字符；完整评测口径与协议说明见 [实验结果](docs/RESULTS.md)。

<p align="center">
  <img src="assets/test-comparison.png" width="720" alt="本系统与 HyperLPR3、PP-Vehicle、EasyPR 的端到端对比">
</p>

### 模块分解：定位、OCR 与颜色

| 模块 | 核心测试指标 |
| --- | --- |
| **YOLO P2 定位** | 四边形 Recall **99.87%** / Precision **96.98%**；外接框 AP50 **99.79%**、AP50:95 **90.71%**；四边形 AP50 **99.79%**、AP50:95 **81.87%** |
| **GT 裁剪 OCR** | NativeSVTR 整牌准确率 **91.61%**、CER **1.69%**（同一批标注裁剪上，NVIDIA LPRNet 为 84.68%、3.64%） |
| **车牌颜色分类** | GT 裁剪总体准确率 **98.49%**、三类均衡准确率 **97.67%**；端到端颜色 Recall **98.34%**、Precision **95.49%** |

当定位 IoU 阈值提高至 0.90 时，外接框 AP 仍保持 **82.38%**，而四边形 AP 降至 **39.76%**——高精度贴合车牌四角仍是定位阶段的主要难点。

<p align="center">
  <img src="assets/localization-ap.png" width="640" alt="外接框和四边形定位 AP 随 IoU 阈值变化的曲线">
</p>

### 分组表现与识别样例

按数据来源与场景复杂度拆分，CCPD 与 CCPD-green 场景全对率分别达到 **91.59%** 与 **90.37%**，而 CRPD 街景与多车牌场景的全对率分别为 **64.91%** 和 **51.79%**——复杂背景引入的多余检测是拉低场景全对率的主要因素。颜色分类中，蓝牌误判为黄牌是最主要的混淆类型。

![颜色分类混淆矩阵及 CCPD、CCPD-green、CRPD 和多车牌子集的结果](assets/subgroups-color.png)

下图展示测试集中的运动/高斯模糊、平面旋转、透视倾斜、复杂天气与真实街景案例。其中左上角绿牌矫正裁剪仅 **28 px** 高，低分辨率导致末位字符 `6` 被误识为 `8`。

![六组测试案例，包括原图四角、透视矫正裁剪、标注和识别结果](assets/hard-cases.png)

原始汇总 JSON、逐轮训练 CSV 与核验说明见 [指标文件索引](docs/metrics/README.md)。

---

## 数据与方法

### 数据筛选与防泄漏划分

整合 **CCPD2019**、**CCPD-green** 与 **CRPD** 共 400,546 张原始图像，依据标注完整性与图像内容规则筛选蓝、绿、黄三类单排车牌（排除白牌、双排牌、词表外字符及无效几何），保留官方无牌负样本，最终留存 **391,284 张图像**。

为避免同车同牌跨集泄漏，以**字节完全一致（SHA-256）**或**包含相同已知车牌号**构建整图传递连通分量（共 237,646 组），再按 **8∶1∶1** 分层划分训练、验证与测试集：

| 划分 | 图像数 | 蓝牌 | 绿牌 | 黄牌（单排） | 官方无牌负样本 |
| --- | ---: | ---: | ---: | ---: | ---: |
| **TRAIN** | 313,028 | 303,285 | 9,383 | 4,887 | 2,414 |
| **VAL** | 39,128 | 37,910 | 1,173 | 611 | 300 |
| **TEST** | 39,128 | 37,910 | 1,173 | 611 | 301 |
| **合计** | **391,284** | **379,105** | **11,729** | **6,109** | **3,015** |

### 四角定位、透视矫正与双分支识别

1. **YOLO P2 四角定位**：在 YOLO11s-pose 上引入步幅为 4 的 P2 检测头（步幅 4/8/16/32），同时输出外接框与四角点。长边超过 960 px 的场景采用「960 px 整图 + 960 px 原尺度重叠分块（重叠 256 px）」双路推理，所有框映射回原图坐标后统一执行全局 NMS（IoU 0.5，工作阈值 0.25）。
2. **原图透视矫正与 NativeSVTR**：保留原始预测四角在原图执行透视矫正（角点越界时使用边缘复制填充，不强行截断）。**NativeSVTR** 总特征步幅为高 8、宽 4，由 6 层局部窗口（4×8）注意力与 6 层轴向全局注意力交替提取序列特征，经 65 字符普通车牌词表与 CTC 贪心解码输出整牌。
3. **独立 Color CNN 与输入尺度策略**：轻量三层下采样卷积网络经掩码全局池化，融合 6 维原始 RGB 均值 / 标准差统计量判别蓝、绿、黄三类底色，与文字分支完全解耦。两分支在训练与验证时均保留原生裁剪尺度并做 padding；推理时各自将裁剪高度等比约束至 **43–113 px**（取自 317,555 张真实训练裁剪的 P10–P90，低于下限双三次放大、高于上限面积插值缩小）。详见 [输入策略](docs/INPUT_POLICY.md)。

<details>
<summary><strong>展开查看三个网络的详细结构图</strong></summary>

#### YOLO P2

![YOLO P2 的高分辨率检测分支](assets/architecture-yolo.png)

#### NativeSVTR

![NativeSVTR 的低步幅特征提取、注意力和 CTC 解码](assets/architecture-svtr.png)

#### Color CNN

![Color CNN 将卷积特征和 RGB 统计量拼接后分类](assets/architecture-color.png)

</details>

| 大图原尺度重叠分块 | 训练裁剪高度分布与 P10–P90 区间 |
| --- | --- |
| ![原尺度重叠分块与全局去重](assets/architecture-tiles.png) | ![训练裁剪高度分布与 P10–P90 区间](assets/ocr-scale.png) |

### 训练采样平衡与长尾合成数据

- **OCR 字符平衡与定向合成**：对高频省份（如 `皖`）及高频字母 `A` 执行联合下采样，同时面向长尾字符构建合成候选池——共 **8,297 个合成标签族**，每族预置 5 个候选底图，每轮抽取一个并按裁剪尺寸施加自适应强度的动态成像退化。
- **颜色分支重采样**：每轮保留全部 **4,887 张**黄牌真实样本，并从蓝牌与绿牌中各随机抽取同等数量（每轮共 14,661 张）。
- **检测器子集轮换**：YOLO 每轮保留全部 CCPD-green 与 CRPD 训练样本，并对 CCPD 各子集按配额轮换采样。

![真实训练集、下采样后与混合训练集的字符频数](assets/character-balance.png)

![黄、绿、蓝三类合成车牌的底图和两种动态退化结果](assets/synthetic.png)

| Color 三类等量重采样 | YOLO 的 CCPD 子集配额 |
| --- | --- |
| ![三类真实车牌重采样前后的样本数](assets/color-sampling.png) | ![CCPD 各子集的样本数与 YOLO 每轮配额](assets/yolo-subsets.png) |

### 训练曲线与权重选择

三个模型均严格依据验证集指标独立选模，未在测试集调参：

| 模型 | 保存轮次 | 选定轮次 | 选模依据与验证集表现 |
| --- | :---: | :---: | --- |
| **YOLO P2** | 1–26 | **20** | 统一评测外接框 AP50:95 = **90.43%**（AP50 = 99.81%，Recall = 99.64%） |
| **NativeSVTR** | 1–87 | **79** | 按字符错误率选模：CER = **1.76%**，整牌准确率 = **91.47%** |
| **Color CNN** | 1–125 | **73** | 按类均衡准确率选模：类均衡准确率 = **98.57%**（总体准确率 = 98.38%） |

![YOLO P2 的训练与验证损失、定位 AP 和学习率](assets/yolo-training.png)

![NativeSVTR 的 CTC 损失、整牌匹配率和学习率](assets/svtr-training.png)

![Color CNN 的训练与验证曲线及学习率](assets/color-training.png)

---

## 快速开始

项目使用 Python 3.12 与 [`uv`](https://docs.astral.sh/uv/) 管理锁定依赖。

### 1. 环境检查与结果核验（无需数据与权重）

使用轻量 CPU 环境即可检查 CLI 并核对仓库中发布的全部评测数值：

```bash
bash scripts/setup.sh --cpu
bash scripts/run.sh --cpu python -m plate_recognition --help
python3 scripts/check_results.py
```

### 2. 单图推理：CLI / Python API / 桌面端 GUI

完整端到端推理依赖 YOLO，需要安装包含 Ultralytics 的 CUDA 软件环境，并按 [模型权重说明](docs/RELEASES.md) 将三份结果权重（`yolo.pt`、`svtr.pt`、`color.pt`）放入 `models/weights/`。单图推理、Python API 与桌面 GUI **默认以 CPU FP32 执行**，无需 GPU、数据集或 `configs/paths.json`。

```bash
# 安装包含完整检测与识别依赖的环境
bash scripts/setup.sh --cuda

# 命令行单图推理并导出 JSON
bash scripts/run.sh --cuda python -m plate_recognition predict \
  --image /path/to/scene.jpg --output prediction.json

# 启动 PySide6 桌面端界面（支持原图四角可视化、矫正裁剪预览与 JSON 导出）
bash scripts/run.sh --cuda python -m plate_recognition gui
```

**Python API 调用示例**：

```python
from plate_recognition.inference import PlateRecognizer, save_result

recognizer = PlateRecognizer(device="cpu", precision="fp32")
result = recognizer.recognize_file("scene.jpg")
for plate in result["predictions"]:
    print(plate["text"], plate["color"], plate["score"], plate["quad"])
save_result(result, "prediction.json")
```

更多参数、离线推理行为与 GUI 交互说明见 [推理接口与桌面程序](docs/DESKTOP.md)。

<details>
<summary><strong>3. 数据准备、训练恢复、完整评测与四基准复现</strong></summary>

- **完整复现流程**（原始数据筛选与冻结划分、字模与合成池生成、三模型训练与严格断点恢复、VAL/TEST 评测）：见 [复现步骤](docs/REPRODUCIBILITY.md) 与 [路径配置说明](docs/PATHS.md)。
- **当前 TEST 版本与策略**：见 [当前 TEST 评估](docs/TILED_TEST_RESULTS.md)。
- **四项开源基准评测**（HyperLPR3、PP-Vehicle、EasyPR、NVIDIA TAO LPRNet）：各自拥有独立锁定环境与评测入口，见 [开源基准评估](docs/BASELINES.md)。

</details>

---

## 项目结构与文档

```text
├── src/            # 核心包 plate_recognition：定位、矫正、识别、训练、评测、推理与 GUI
├── configs/        # 数据集、输入尺度、采样、训练控制与权重校验配置
├── environments/   # CUDA 与开源基准的独立依赖锁
├── scripts/        # 环境安装、数据构建、资源核验与四基准评测脚本
├── tests/          # 数据准入、几何矫正、模型、评测、推理与 GUI 测试
├── docs/           # 实验结果、复现指南与机器可读指标
└── assets/         # 架构图、训练曲线、评测对比与样例插图
```

| 文档 | 内容说明 |
| --- | --- |
| [docs/RESULTS.md](docs/RESULTS.md) | 完整 TEST / VAL 成绩表、评测协议与口径披露 |
| [docs/INPUT_POLICY.md](docs/INPUT_POLICY.md) | 大图分块、边界越界矫正与 43–113 px 尺度策略 |
| [docs/RELEASES.md](docs/RELEASES.md) | 三份实验权重获取方式与 SHA-256 核验 |
| [docs/DESKTOP.md](docs/DESKTOP.md) | Python API、单图 CLI 与 PySide6 桌面程序 |
| [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) | 从原始数据到训练、断点恢复与测试的完整复现指南 |
| [docs/BASELINES.md](docs/BASELINES.md) | HyperLPR3 / PP-Vehicle / EasyPR / NVIDIA LPRNet 评测复现 |
| [docs/CODE_STRUCTURE.md](docs/CODE_STRUCTURE.md) | 各模块职责边界与默认执行设备说明 |
| [docs/metrics/README.md](docs/metrics/README.md) | 指标 JSON / CSV 证据索引与自动核对约定 |
