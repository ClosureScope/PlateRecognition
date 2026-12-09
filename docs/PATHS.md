# 四个外部路径

训练、数据准备和批量评测需要在`configs/paths.json`中填写四个路径值。独立Python推理API、单图`predict`、GUI使用外部提供的权重与用户图片，普通文件路径不需要此配置；显式使用`path:runs/...`等workspace引用时才读取它。

数据配置示例：

```json
{
  "datasets": {
    "ccpd": "/disk-a/CCPD2019",
    "ccpd-green": "/different-device/ccpd_green",
    "crpd": "/third-location/CRPD"
  },
  "workspace": "/writable-place/plate-reproduction"
}
```

三个原始数据集互不推导，也不要求与代码、配置文件或工作目录相邻。每项可位于不同磁盘。数据集自身需保留作者的格式，例如CRPD的images/labels；这是输入格式，不是数据集之间的路径约定。

`workspace`是程序可写的产物根目录，初次可以不存在。它必须在项目目录外，并与原始数据分离；程序不会修改原始图像或标签。工作目录可以是这些原始目录的共同父目录，但程序拥有的reproduction/字模下载区域不能与原始目录重叠。

仓库内的paths.json提供填写示例，使用时逐项替换为真实路径。相对值统一相对于该配置文件所在目录解释；绝对路径直接使用，与启动时的工作目录无关。

## 不需要预先准备或配置的内容

划分、审计、检测release、裁剪、OCR池、job、cohort、GT裁剪、缓存和输出都由程序创建。它们不是外部输入，不再提供逐项paths配置：

| 内容 | 程序在workspace下生成的位置 |
| --- | --- |
| 准入审计及核验回执 | `reproduction/audit/` |
| 冻结TRAIN/VAL/TEST划分 | `reproduction/split/` |
| 准备过程回执 | `reproduction/prepared/` |
| YOLO release / 原生裁剪 / OCR池 / job | `reproduction/prepared/{detector,crops,ocr-pool,jobs}/` |
| 公共TEST cohort / GT裁剪 | `reproduction/test/{cohort,gt-crops}/` |
| 训练、评估和baseline输出 | `reproduction/runs/`，baseline默认在其`baselines/`子目录 |
| 可重建缓存 | `reproduction/cache/` |
| 公开OCR字模 | `assets/fonts/plate-atlas-df4757f9/` |
| 官方通用初始化与baseline资产 | `reproduction/assets/` |

这些内部位置是程序生成的布局；不要求复现者已有这些文件，也不会去其他目录寻找历史中间产物。移动整个workspace后，只修改一个字段，不编辑其中清单或job。

三份自训结果权重单独获取，获取方式和访问条件见[模型权重](RELEASES.md)。放入项目根目录后按`configs/assets.json`定位和校验；不加入数据路径配置。公开字模/官方权重通过显式setup命令下载到workspace，并核对固定来源/版本/SHA，不暗中寻找开发机资产。

## 命名引用与迁移

程序持久化清单和job时使用命名引用，读取时才展开：

| 写法 | 含义 |
| --- | --- |
| `dataset:ccpd/xxx` | 相对于paths.json指定的该原始数据集 |
| `workspace:xxx` | 相对于配置的workspace |
| `path:crops/xxx`等 | 应用生成的某类产物 |
| `split:val.jsonl` | 应用生成的划分文件 |
| `project:configs/training.json` | 随仓库交付的资源 |

上述引用属于程序内部格式，paths.json本身只接受四个普通文件系统路径，不接受别名、locations或中间产物字段。未知的显式CLI绝对路径保持绝对路径，不编造`../`兄弟目录关系；需要随workspace迁移的自定义输出应位于workspace内。

`--paths`或`PLATE_PATHS_CONFIG`可选择另一份配置文件。显式选配置的相对路径在CLI切换工作目录前解析；配置内相对路径始终锚定配置文件。不再提供data_root、PLATE_DATA_ROOT或第二套roots映射。

## 从原始数据开始

```bash
# 查看四个输入路径和应用将创建的产物位置，不读取数据图片
bash scripts/run.sh --cuda python -m plate_recognition --paths /path/to/paths.json data paths
# 不要求已有split、cohort、裁剪、OCR池或job
python3 scripts/data/setup_glyph_atlas.py --paths /path/to/paths.json --download
bash scripts/run.sh --cuda python -m plate_recognition --paths /path/to/paths.json data prepare
bash scripts/run.sh --cuda python -m plate_recognition --paths /path/to/paths.json data verify
bash scripts/run.sh --cuda python -m plate_recognition --paths /path/to/paths.json workflow prepare --task all
```

后续命令应选择同一配置；也可统一设置`PLATE_PATHS_CONFIG`，避免每条命令重复传参。训练和TEST均须显式调用，准备不会自动开始训练。

冻结数据内核和wrapper保持原字节；公开data入口为它们显式传入三个原始路径、审计、split和两份输出回执，不使用内核的历史默认路径。其他低层数据工具同样从paths配置获取位置。

路径测试位于`tests/test_paths.py`，训练/评测迁移检查位于`tests/test_repro_pipeline.py`，独立推理检查位于`tests/test_inference_api.py`和`tests/test_cpu_execution.py`。这些检查覆盖根目录独立迁移、路径逃逸/重叠拒绝，以及缺少paths.json时的单图推理。
