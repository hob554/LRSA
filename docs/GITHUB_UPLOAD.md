# 上传GitHub

本目录可作为独立仓库根目录。压缩包需先解压，再上传内部文件和目录；只上传zip不会自动展开成代码仓库。README、代码、configs、results、assets和来源记录已包含在内。

在GitHub创建空仓库后，可使用网页上传或Git。以下命令需在本发布目录中运行，将示例地址换成自己的仓库：

```bash
git init -b main
git add .
git commit -m "Package native-resolution geometry anomaly detection experiments"
git remote add origin https://github.com/YOUR_ACCOUNT/YOUR_REPOSITORY.git
git push -u origin main
```

发布目录没有预设远程地址，也没有自动提交或推送。作者、论文DOI/期刊状态和本项目原创材料许可证尚未登记，未代填；第三方许可和署名已保留。若以开源项目形式发布，先由作者选定原创代码的许可证。自有数据/权重放在已忽略的data、weights或outputs中。

上传前运行`python verify_release.py`核对清单。原始工作目录的runs、archive、.venv、文献PDF、论文草稿和授权记录不在发布目录中。
