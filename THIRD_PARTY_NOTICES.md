# 第三方依赖与模型

项目源代码采用 Apache-2.0。源码 ZIP 仅包含项目代码、安装配置和文档。第三方 Python 包与模型单独获取并适用各自许可证。

| 项目 | 上游许可与来源 |
| --- | --- |
| PySide6 / Qt Essentials | LGPL-3.0 / GPL-3.0 / 商业许可路径。社区分发需核对使用的 Qt 模块、DLL、许可文本和替换条件。[Qt for Python 6.8.3 源码](https://code.qt.io/cgit/pyside/pyside-setup.git/tree/?h=v6.8.3) · [Qt 6.8.3 源码](https://download.qt.io/archive/qt/6.8/6.8.3/single/) |
| PyTorch / torchvision | BSD-3-Clause。分发 CUDA wheels 时同时核对 NVIDIA 及上游随附组件条款。[PyTorch](https://github.com/pytorch/pytorch/blob/v2.7.1/LICENSE) · [torchvision](https://github.com/pytorch/vision/blob/v0.22.1/LICENSE) |
| NumPy / SciPy / scikit-learn | BSD-3-Clause，wheel 所带的 BLAS 等组件另含许可。[NumPy](https://github.com/numpy/numpy/blob/v2.2.6/LICENSE.txt) · [SciPy](https://github.com/scipy/scipy/blob/v1.15.3/LICENSE.txt) · [scikit-learn](https://github.com/scikit-learn/scikit-learn/blob/1.6.1/COPYING) |
| Pillow | HPND；部分随附组件另含许可。[Pillow](https://github.com/python-pillow/Pillow/blob/11.3.0/LICENSE) |
| Transformers / Hugging Face Hub / Safetensors | Apache-2.0。[Transformers](https://github.com/huggingface/transformers/blob/v4.53.3/LICENSE) · [Hub](https://github.com/huggingface/huggingface_hub/blob/v0.33.4/LICENSE) · [Safetensors](https://github.com/huggingface/safetensors/blob/v0.5.3/LICENSE) |
| ModelScope / Requests | Apache-2.0。[ModelScope](https://github.com/modelscope/modelscope/blob/v1.28.0/LICENSE) · [Requests](https://github.com/psf/requests/blob/v2.32.5/LICENSE) |
| PyInstaller | GPL-2.0-or-later，附 bootloader 分发例外。仅构建使用。[PyInstaller](https://github.com/pyinstaller/pyinstaller/blob/v6.14.2/COPYING.txt) |
| Python / SQLite | PSF 许可及 SQLite 公共领域。[Python](https://docs.python.org/3/license.html) · [SQLite](https://sqlite.org/copyright.html) |

## 模型权重

下表记录预设的 Hugging Face 模型卡所标记的许可。改变版本、来源或镜像时，应独立复核许可证、许可范围和模型来源。项目不附带权重。

| 权重 | 提交 | 模型卡 |
| --- | --- | --- |
| DINOv2 Small | `ed25f3a31f01632728cabb09d1542f84ab7b0056` | [Apache-2.0](https://huggingface.co/facebook/dinov2-small/tree/ed25f3a31f01632728cabb09d1542f84ab7b0056) |
| DINOv2 Base | `f9e44c814b77203eaa57a6bdbbd535f21ede1415` | [Apache-2.0](https://huggingface.co/facebook/dinov2-base/tree/f9e44c814b77203eaa57a6bdbbd535f21ede1415) |
| DINOv2 Large | `47b73eefe95e8d44ec3623f8890bd894b6ea2d6c` | [Apache-2.0](https://huggingface.co/facebook/dinov2-large/tree/47b73eefe95e8d44ec3623f8890bd894b6ea2d6c) |
| Grounding DINO Tiny | `a2bb814dd30d776dcf7e30523b00659f4f141c71` | [Apache-2.0](https://huggingface.co/IDEA-Research/grounding-dino-tiny/tree/a2bb814dd30d776dcf7e30523b00659f4f141c71) |

模型卡许可记录用于依赖审核，发布者应独立确认完整二进制发行包的适用条款。第三方包的许可证目录和对应源代码获取方式应随实际二进制构建一起分发。附件旧版用于了解已有功能，裁剪框去重及图像加载等实现已按本项目独立重写。



ModelScope 预设包括 [Meta DINOv2 Small](https://modelscope.cn/models/facebook/dinov2-small)、[Base](https://modelscope.cn/models/facebook/dinov2-base)、[Large](https://modelscope.cn/models/facebook/dinov2-large) 和 [muse Grounding DINO Base](https://www.modelscope.cn/models/muse/grounding-dino-base)。软件保存其固定提交与配套文件哈希，模型文件由用户单独下载。