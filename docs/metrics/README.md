# 数值证据索引

自研TEST只有一个正式文件：[test_metrics.json](test_metrics.json)。它包含当前推理版本的定位、端到端文字、GT OCR、独立Color、子集指标及源码/协议身份；[latest.json](../../configs/evaluation/latest.json)固定版本和文件SHA。

| 文件 | 作用 |
| --- | --- |
| test_metrics.json | 当前版本完整TEST，全部阈值以上检测计入分母 |
| baseline_test_metrics.json | 四baseline原实测TEST；严格Unicode，NVIDIA仅GT OCR |
| yolo_epochs.csv | YOLO1–26轮TRAIN/VAL及来源 |
| svtr_epochs.csv | SVTR1–87轮TRAIN/VAL及来源 |
| color_epochs.csv | Color1–125轮TRAIN/VAL及来源 |
| provenance.json | TRAIN/VAL来源SHA、恢复谱系、Color日志来源和当前TEST入口 |
| result_weight_export.json | 原checkpoint到结果权重的SHA及精确张量核验 |

当前TEST含真实增量识别及不变记录的复用，完整方法见[当前TEST策略](../TILED_TEST_RESULTS.md)。运行记录不入包；指标中的当前源码哈希统一对应最新文件；原评测协议、逐图记录和成绩保持不变。指标SHA和当前源码身份由`plate_recognition.evaluation.current.validate_current`核对。

TRAIN/VAL CSV保留原始精度与恢复段时间。YOLO框架pose AP不冒称quad AP；无TRAIN AP则不编造。GT OCR的CER为编辑距离/GT字符数，空值不填0。完整定义与正式表格见[RESULTS.md](../RESULTS.md)。


## 保存与核对约定

`test_metrics.json`及三个epoch CSV是自研数值来源，`baseline_test_metrics.json`是四baseline数值来源。`RESULTS.md`只展示这些已有数值，不另存一份手工计算的成绩。`latest.json`是当前自研TEST唯一版本指针；权重身份以`configs/assets.json`为准。

完整自研逐图结果、协议和状态保存在latest.json指定的run目录，baseline保存在各自run目录；它们不随源码包交付。新训练/评测输出使用配置workspace下的新目录，保留已有实验身份。

```bash
python3 scripts/check_results.py
```

该命令只读核对RESULTS.md的18行表格，包括自研/四baseline TEST、CSV轮次范围和选定权重轮次；不会推理、改写成绩或更新文档。更新成绩展示时先修改实际实验产生的数值文件，再同步Markdown并运行此检查。
