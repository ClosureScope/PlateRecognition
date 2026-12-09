# 已训练模型接口与桌面程序

实验采用 YOLO P2第20轮、SVTR第79轮和Color第73轮结果权重，运行已有检测→原图原生矫正→43–113px尺度→独立OCR/Color流程。

## Python接口

安装包含 YOLO 依赖的 CUDA 软件环境，按[模型权重说明](RELEASES.md)准备权重后，在 Python 中调用接口。

```python
from plate_recognition.inference import PlateRecognizer, save_result

recognizer = PlateRecognizer(device="cpu", precision="fp32")
result = recognizer.recognize_file("车牌照片.jpg")
for plate in result["predictions"]:
    print(plate["text"], plate["color"], plate["score"], plate["quad"])
save_result(result, "识别结果.json")
```

也可传入`recognizer.recognize(bgr_uint8_array)`，反复复用同一实例。结果含原坐标检测、文字、颜色概率、异常、输入尺寸及模型SHA。`score`是检测置信度，不是OCR正确概率。取消在图片边界协作处理，不强制杀线程，也不返回半份结果。JSON导出拒绝覆盖已有文件。

接口需要模型权重、assets.json和输入尺度配置，不读取paths.json、原始数据集、split、训练job或GT。框架运行缓存放到系统用户缓存下的PlateRecognition目录；训练和评估仍使用其原workspace配置。

## 单图命令行

```bash
# 使用已有CUDA软件环境执行默认CPU推理；不要求paths.json或数据集
bash scripts/run.sh --cuda python -m plate_recognition predict \
  --image /path/to/photo.jpg --output /path/to/result.json
```

`predict`直接复用Python API的模型加载和推理流程，保留`--device`、`--precision`、`--threads`及`--yolo/--svtr/--color`参数。普通输入/输出路径不读取数据配置；显式的workspace命名引用才使用paths.json。输出保留原有检测、文字、颜色、失败及执行信息字段，已有输出文件拒绝覆盖。

## GUI

```bash
bash scripts/run.sh --cuda python -m plate_recognition gui
```

左侧显示原图及预测四角/序号，右侧显示车牌表、选中目标的原生裁剪和处理详情。支持打开本地JPEG/PNG/BMP、异步识别、取消和JSON导出。默认CPU/FP32，以便无需NVIDIA设备运行；首次加载后模型会复用。文字与Color独立输出，OCR异常不会阻塞Color。
