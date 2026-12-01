# 参与开发

使用 Windows、Python 3.12，并按 README 安装依赖。PR 请描述用户可见变化、测试方式和验证环境。提交前运行：

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

请使用脚本生成的合成照片与向量复现问题。新的依赖或模型需要提供确切版本、许可证来源及必要理由。涉及原图的代码必须保持只读，导出应创建独立目标并以排他方式写入。提交前检查暂存区，无私人照片、截图、日志、数据库、模型权重和缓存。
