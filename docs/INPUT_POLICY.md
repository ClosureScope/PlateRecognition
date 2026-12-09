# 输入策略

| 模块 | TRAIN/VAL | TEST/实际推理 |
| --- | --- | --- |
| YOLO P2 | 等比缩放到长边960，右下stride32 padding | 小图同规则；大图使用960原尺度块、重叠256及长边960整图补充，全局NMS0.5 |
| 透视矫正 | 原图四角、原生采样尺度，严格校验GT | 预测四角允许越界，边缘复制填充 |
| Color | 原生RGB裁剪，stride8 padding | 裁剪高度43–113px，等比缩放后padding |
| SVTR | 原生RGB裁剪，仅CTC/网络padding | 裁剪高度43–113px，等比缩放后padding |

YOLO缩小采用INTER_AREA，放大采用INTER_LINEAR。大图先做整图检测，再做原尺度分块，覆盖右/下边界并映回原图去重；工作阈值0.25。960块至少有一边960，不额外缩放；TRAIN/VAL不分块。

43和113分别为317,555个真实TRAIN候选裁剪高度的P10/P90，来源见[evidence/input-scale.json](evidence/input-scale.json)。低于43双三次放大，高于113面积插值缩小，区间内不缩放。Color与SVTR分别从同一原生裁剪处理一次。

预测角点先映回整张原图，保留原始四角做透视矫正；图外采样用BORDER_REPLICATE。记录越界距离、裁剪尺寸、真实像素覆盖率，GUI提示核对号码。覆盖率不代表字符完整性。非有限、退化、无图内交集或超出分配上限的预测拒绝；越界裁剪单边上限为原图对角线2倍，像素数上限为原图4倍，触发后拒绝而非缩小。

透视矫正与缩放均发生重采样。模型内部步幅：YOLO P2为4/8/16/32，SVTR为H8/W4；它们与输入缩放不同。当前TEST版本及复现方法见[TILED_TEST_RESULTS.md](TILED_TEST_RESULTS.md)。
