# 当前TEST评估

当前版本`inference-20261117-boundary-v1`，39,128场景、39,694目标。完整成绩见[RESULTS.md](RESULTS.md)及[metrics/test_metrics.json](metrics/test_metrics.json)，版本由[latest.json](../configs/evaluation/latest.json)固定。

采用[当前输入策略](INPUT_POLICY.md)。全部阈值以上检测均计入Precision分母，包括失败、空文字与额外输出；匹配使用文字无关的四边形IoU≥0.5最大基数匹配。

本次成绩由已核验的不变检测/GT/识别结果与138个边界目标的实际OCR/Color识别合并后，全量重算。检测为GPU BF16未融合，边界识别为CPU FP32；不把这一过程描述为全模型重新前向或端到端速度测试。数值未因源码清理而修改。

从外置原数据完整复现当前推理：

```bash
SPLIT_SHA=$(python3 -c 'import json; print(json.load(open("docs/raw-data-reference-v8.json"))["split_manifest_sha256"])')
bash scripts/run.sh --cuda python -m plate_recognition evaluate \
  --split test --allow-test --split-sha256 "$SPLIT_SHA" \
  --device cuda:0 --precision bf16 --output path:runs/test
```

输出目录必须全新；同版本断点续评使用`--resume`。逐图结果不入包。指标中的当前源码哈希统一对应最新文件，可用`plate_recognition.evaluation.current.validate_current`核验。原评测协议、逐图记录及成绩保持不变，CPU优化和清理不记作重新评测或速度测量。
