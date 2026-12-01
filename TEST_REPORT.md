# Kig Head Cluster 测试报告

0.1.1 发布包从全新解压目录复跑 8 项自动化测试，包含缩略图卡片尺寸、原图与裁剪切换。以下性能和模型冒烟数据来自 0.1.0 基线。

测试日期 2026-12-01。Windows 11 x64，Python 3.12.12，NVIDIA GeForce RTX 3090 24GB，驱动 616.64。运行依赖为 Pillow 11.3.0、NumPy 2.2.6、scikit-learn 1.6.1、PySide6 6.8.3、Transformers 4.53.3 与 PyTorch 2.7.1 CPU / CUDA 12.6 wheels。

## 已实测

| 验证项 | 结果 |
| --- | --- |
| `python -m unittest discover -s tests -v` | 8 项通过。含三种真实聚类算法、合成照片导入、损坏文件、多人头壳记录、增量缓存、模型哈希、停止续跑、暂停、裁剪失效与撤销、锁定、Qt 分页和缩略图。 |
| 文件安全 | 多分组索引、导出副本 SHA-256 与原照片一致、源文件重写后的校验失败、CSV 公式转义及 HTML 转义。 |
| `python -m tests.benchmark_10k` | 10,000 张 16×16 合成 BMP 首扫 3.25 秒，未修改复扫 1.21 秒。独立的 10,000×64 合成向量 HDBSCAN 2.08 秒，恢复 40 个预设合成组。耗时来自一次运行，指标仅适用于该测试输入。 |
| 安装与环境检查 | 使用已准备好的 Python 3.12 运行 CPU 安装脚本，并从项目虚拟环境完成环境检查与模型测试。CUDA wheels 在独立测试环境中导入并成功执行 GPU 张量运算。 |
| Hugging Face | 下载固定提交的 DINOv2 Small 与 Grounding DINO Tiny，校验元数据和文件完整性。进度回调通过实际缓存调用验证。 |
| ModelScope | 下载固定提交的 DINOv2 Small，并从 4 MiB safetensors 部分文件恢复，完成 SHA-256 校验。固定版本的 Grounding DINO Base 也通过下载校验和 RTX 3090 离线推理冒烟。 |
| CPU / RTX 3090 | 在模型库离线开关启用时，正式 DINOv2 Small 和 Grounding DINO Tiny 可加载并推理。两张合成图得到 2×768 有限特征矩阵，合成图检测路径返回一个候选框，整图流水线成功写 SQLite 并放入待确认组。候选框数量只用于证明推理路径执行。 |
| CPU 桌面应用 | 通过 Qt 窗口启动、正式模型、SQLite 和 scikit-learn 冒烟检查。 |
| Windows CPU 便携 EXE | PyInstaller onedir 构建完成。补齐 Transformers 延迟加载的模型配置后，便携 EXE 以退出码 0 通过离屏 Qt、CPU 正式权重推理及 scikit-learn 测试。 |

## 待验证范围

没有真实 Kigurumi 评测图库，尚无法量化跨假发、服装、角度和光照的分组效果，也未用真实多人样本验证头壳召回。误检、漏检与侧脸可在待确认列表人工处理。SAM 2 分割未纳入 0.1.0。DINOv2 Small 完成 CPU 与 CUDA 正式权重冒烟。Base、Large 在 RTX 3090 上分别输出 1,536、2,048 维有限特征，尚未进行实际图库对比。低显存显卡和真实 OOM 回退、完整的万张高分辨率端到端推理耗时、不同 Windows 机器兼容性、完全新系统上的 WinGet Python 安装均尚未测试。网络重连与续传验证覆盖了 ModelScope 样本，Hugging Face 续传沿用 SDK。

## 复现命令

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m tests.benchmark_10k
$env:HF_HUB_OFFLINE='1'
$env:TRANSFORMERS_OFFLINE='1'
$env:PYTHONUTF8='1'
.\.venv\Scripts\python.exe -m tests.smoke_models <DINOv2-Small目录> <Grounding-DINO-Tiny目录> --device CPU
```

在装有 CUDA 构建的环境中可将最后的设备改为 `CUDA`。测试中的照片由脚本动态生成。

