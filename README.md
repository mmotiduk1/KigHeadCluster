# Kig Head Cluster

面向 Windows 的 Animegao Kigurumi 头壳外观聚类工具。选定本地图库后，软件递归索引 JPG、JPEG、PNG、WebP 和 BMP，根据预训练视觉特征自动分组，并提供裁剪预览和人工复核。流程在本机运行，源照片以只读方式打开。

## 快速开始

1. 解压源码 ZIP。CPU 电脑双击 `Install-CPU.bat`，NVIDIA 电脑双击 `Install-NVIDIA.bat`。
2. 双击 `Start-Kig-Head-Cluster.bat`。在「获取模型」分别下载 DINOv2 Small 和 Grounding DINO Tiny，或使用「浏览」选择已准备的离线模型目录。
3. 选择照片文件夹。先把「抽样上限」设为 100，选择「面壳优先」和 HDBSCAN，点击「运行／续跑」。
4. 检查「待确认」中的裁剪。人工分组完成后可锁定。验证样本后，把抽样上限设为 0，继续处理全库。
5. 点击「导出」生成 CSV、JSON 和本地 HTML 报告，可选复制照片。多人照片按头壳记录统计，能关联多个组。

[中文安装与使用](docs/使用说明.md) · [测试报告](TEST_REPORT.md) · [Gitee/GitHub 发布指南](docs/发布指南.md) · [第三方许可证](THIRD_PARTY_NOTICES.md) · [隐私](PRIVACY.md)

## 识别模式

| 模式 | 输入 | 待确认条件 |
| --- | --- | --- |
| 面壳优先 | Grounding DINO 先定位完整头部，再在头部内定位面壳 | 面壳候选缺失或不唯一、聚类离群 |
| 完整头部 | 对每个头框分别提取特征 | 漏检、聚类离群 |
| 原始图片 | 每张图作为单独的特征记录 | 聚类离群 |

DINOv2 使用 CLS 与 patch 均值特征。模型天然会对构图、角度、光线及假发作出响应。面壳模式通过候选定位减少干扰，细节敏感度仍需要真实图库人工抽样检查。待确认记录可以手动绘制或补加头框。相似度和离群比例用于复核，真实分类准确率仍需独立标注样本评估。SAM 2 像素级分割留待后续版本验证。

自有代码采用 [Apache License 2.0](LICENSE)。

