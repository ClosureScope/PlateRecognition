# 当前结果与证据

当前唯一自研TEST版本为`inference-20261117-boundary-v1`，对应[最新版本指针](../configs/evaluation/latest.json)和[完整机器指标](metrics/test_metrics.json)。TRAIN/VAL与四个官方baseline记录保留。

固定自留TEST为39,128场景、39,694目标；选定权重YOLO20、SVTR79、Color73。当前推理：长边统一960再padding，大图960原尺度块/重叠256＋整图补充，预测四角越界时保留原角点并填充后尝试识别，Color/OCR高度43–113px。

## TRAIN/VAL

| 模型 | 保存轮次 | 选定轮次 | 数值证据 |
| --- | --- | --- | --- |
| YOLO P2 | 1–26 | 20 | [yolo_epochs.csv](metrics/yolo_epochs.csv)：TRAIN/VAL分项损失、VAL框架/公共定位指标、LR |
| NativeSVTR | 1–87 | 79 | [svtr_epochs.csv](metrics/svtr_epochs.csv)：CTC loss、整牌exact、CER、LR |
| Color | 1–125 | 73 | [color_epochs.csv](metrics/color_epochs.csv)：loss、accuracy、平衡指标、LR |

YOLO按用户要求仅保留1–26轮；第26轮是当前独立LR/ES策略对已有VAL曲线的回放停止位置，不冒称历史训练按新策略实际早停。原记录未提供TRAIN AP，不反推或编造。训练在线指标含TRAIN增强，不能当作无增强验证指标。

## 自研定位与颜色TEST

| 模块/指标 | 当前成绩 |
| --- | --- |
| YOLO bbox AP50 | 99.7913% |
| YOLO bbox AP50:95 | 90.7114% |
| YOLO quad AP50 | 99.7901% |
| YOLO quad AP50:95 | 81.8719% |
| 四边形定位Precision | 96.9812% |
| 四边形定位Recall | 99.8715% |
| Color GT准确率 | 98.4910% |
| Color端到端Recall | 98.3373% |
| Color端到端Precision | 95.4914% |

Color分母包含全部GT，与OCR成功无关。定位AP为IoU=.50:.05:.95的all-points precision-envelope，非框架pose AP或官方COCO101点AP。混淆矩阵和角点指标保存在同一[当前指标文件](metrics/test_metrics.json)。

## 完整系统TEST：原图到文字

| 模型 | 正确/全部GT | Recall | Precision | 场景全对率 |
| --- | --- | --- | --- | --- |
| YOLO P2 + SVTR（当前版本） | 36279/39694 | 91.3967% | 88.7516% | 89.4040% |
| hyperlpr3 | 31738/39694 | 79.9567% | 80.1910% | 78.0055% |
| ppvehicle | 27392/39694 | 69.0079% | 66.3373% | 62.6789% |
| easypr | 8105/39694 | 20.4187% | 27.3947% | 18.2376% |

全部40,877个阈值以上检测均计入Precision分母，包括空文字或裁剪失败输出；漏检和错误文字计错，匹配不使用文字。当前GT参考CER为1.7572%。

## 独立OCR TEST：作者GT裁剪到文字

| 模型 | 正确/全部GT | Exact | CER |
| --- | --- | --- | --- |
| SVTR（43–113px） | 36362/39694 | 91.6058% | 1.6858% |
| NVIDIA LPRNet | 33612/39694 | 84.6778% | 3.6405% |

NVIDIA仅识别GT裁剪，不纳入端到端系统排名。自研忽略空格、·、•、-、.，四baseline严格Unicode、不纠正I/1或O/0；需披露此口径差异，不能将表格当作完全相同文字预处理的比较。

## 当前版本如何得到

已逐场景核对全部ID、源SHA及GT。全部TEST原图长边>960，分块与整图检测输入不变，因此复用原GPU BF16、未融合YOLO检测；39,694个GT OCR/Color结果及未受影响的38,990场景识别结果保持。138个旧越界失败目标用当前裁剪和选定SVTR/Color实际执行CPU FP32识别，再对完整39,128场景重新汇总。未将增量补评描述为全部模型重新前向，也不据此比较端到端速度；CPU与GPU浮点执行不承诺逐位一致。

完整记录和协议：`runs/CURRENT-TEST-20261117-boundary-v1`。指标中的当前源码哈希已同步CPU优化和清理后的最新文件，边界处理与评分规则一致；成绩、原评测协议和逐图记录不变，本次未重新评测。指标SHA和当前源码身份由`plate_recognition.evaluation.current.validate_current`核对。复现方法见[当前TEST策略](TILED_TEST_RESULTS.md)。四baseline的[独立汇总](metrics/baseline_test_metrics.json)保持原实测结果。

## 权重与训练来源

[权重导出证据](metrics/result_weight_export.json)固定原checkpoint、精简结果权重SHA及逐张量一致性；推理结果不用于恢复训练。[provenance.json](metrics/provenance.json)保留原TRAIN/VAL数值来源、训练谱系、Color日志SHA及当前TEST入口。正式展示仅保留当前成绩。
