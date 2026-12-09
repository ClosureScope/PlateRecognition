# 模块职责

公开包名为`plate_recognition`，物理代码位于`src/`，由setup.py映射。统一命令入口是`src/__main__.py`，按需载入业务命令。

| 模块 | 职责 | 边界 |
| --- | --- | --- |
| `paths.py` | 三个独立原始根、workspace生成布局、包内权重与命名引用迁移 | 不包含模型或训练逻辑 |
| `detection/` | YOLO版本/加载、精度、输入尺寸、预测转换、几何 | 运行时与训练共同使用，不反向导入training |
| `preprocessing/` | 原图四角几何、透视矫正、阶段尺度策略 | 不选择训练样本或修改GT |
| `recognition/color/` | Color模型、RGB输入、类别结果与推理 | OCR失败不影响Color |
| `recognition/sequence/` | NativeSVTR、CTC、padding | 训练与推理共享网络和collator |
| `pipeline/` | 当前检测器/SVTR读取器及检测→裁剪→Color/SVTR组合 | 通过模型接口组合，不导入训练入口 |
| `evaluation/` | 定位/GT OCR/端到端/颜色指标、协议与记录恢复 | GT与检测输出分开计数 |
| `training/workflow/` | 任务准备、最新配方、job、数据与采样 | 不隐式启动训练 |
| `training/recognition/` | runner编排、epoch单轮训练、evaluation完整验证、state严格恢复，以及当前loader/渲染/增强 | 只接受最新Color/SVTR job，不含warm start、旧渐进训练阶段或无VAL训练 |
| `training/detector/` | YOLO P2正式CLI、分桶、控制与严格恢复 | `native/`管loader/框架扩展，`framework/`管初始化/证据/完整状态 |
| `training/data/` | 数据准入/冻结划分、ocr_planning当前配额规划、ocr_synthetic原生生成、采样与日志 | 只接受最新联合长尾策略；禁止VAL/TEST回流TRAIN |
| `training/synthesis/` | 固定字模校验/mask与字符表 | 字模经配置定位；渲染只在TRAIN采样尺寸上进行，无替代字体或旧尺寸回退 |
| `training/augmentation.py` | 真实TRAIN光度增强 | 不改变像素网格 |
| `training/synthetic_augmentation.py` | 合成TRAIN动态增强 | 不应用到VAL/TEST |
| `training/control.py` | LR、ES、Best和恢复状态 | 与框架默认patience分离 |

Color/SVTR正式入口为`workflow prepare|jobs|check|run`，YOLO为`yolo check|train`。默认值只来自当前配方；机制测试仍可显式指定CPU/FP32及小型夹具。

识别训练由runner、epoch、evaluation、state分别负责生命周期、数值训练、完整验证和严格恢复。

四baseline独立使用`scripts/evaluation/baselines.py`及`baseline_support/`，EasyPR有C++ worker；依赖与模型身份不混入自研训练环境。baseline与自研的匹配实现分别保留，避免独立部署时引入训练依赖。

`scripts/data/`负责冻结数据与合成池构建，`scripts/cloud/`提供下载/解包。单图`predict`由`src/predict.py`处理，直接复用`inference.PlateRecognizer`；`evaluation/runner.py`仅处理批量VAL/TEST。四baseline使用独立评估入口。

冻结数据核心及其依赖保持原字节。原生几何统一使用preprocessing实现，训练侧保留同一导入接口；实现文件SHA与合并前相同，合成身份同时核验接口和实现。YOLO预测转换也由训练/推理共享同一实现。重构产生新的源码身份，严格恢复仅用于同一版本生成的完整状态，不提供旧源码迁移绕过。

`inference.py`负责权重校验、模型复用、原BGR图片推理和JSON导出。`gui/app.py`只负责异步任务、原图/四角/表格/裁剪展示及交互，直接调用该接口。桌面缓存走用户系统目录，不读取paths.json或任何原始数据。详见[DESKTOP.md](DESKTOP.md)。

CPU推理执行统一在`pipeline/runtime.py`的`NativeDetector`初始化：Conv/BN融合后设置channels-last，使用`detection/cpu_execution.py`的batch1缓冲复用及自动1–8线程策略。Python API、predict、GUI默认CPU；训练及批量VAL/TEST评测（含独立Color评测）默认CUDA，不自动回退CPU。显式使用CPU评测时共享此优化实现。

## 入口与默认执行方式

| 入口 | 实现 | 默认执行 | 是否需要paths.json |
| --- | --- | --- | --- |
| Python API / GUI | `inference.py`及`gui/` | CPU FP32，统一优化实现 | 不需要 |
| 单图predict | `predict.py`，复用PlateRecognizer | CPU FP32；保留显式设备/精度及权重参数 | 普通文件路径不需要；workspace引用需要 |
| 批量evaluate / color evaluate | `evaluation/runner.py`及`evaluation/color.py` | CUDA；精度按命令参数 | 需要数据根及workspace |
| 三模型训练与验证 | `training/detector/`、`training/recognition/`及workflow | 当前配方中的CUDA设置 | 需要 |

CLI的`--cuda`脚本参数选择软件环境，模型执行设备仍由各命令默认值或`--device`决定。CUDA软件环境也可执行CPU推理。

当前保持检测器训练的framework/native/上层trainer职责及恢复逻辑，不改变继承关系。`native`是既有内部命名，YOLO实际输入仍按当前长边960策略处理；具体尺度以[INPUT_POLICY.md](INPUT_POLICY.md)为准。

结果保存位置和权威文件见[数值证据索引](metrics/README.md)。`scripts/check_results.py`只核对展示表与已有JSON/CSV，不执行模型或生成新指标。
