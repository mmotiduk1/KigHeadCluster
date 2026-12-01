import fnmatch
import hashlib
import json
from io import StringIO
import os
import re
from pathlib import Path

from .photos import digest

MODEL_IDS = {
    "Small": "facebook/dinov2-small", "Base": "facebook/dinov2-base",
    "Large": "facebook/dinov2-large", "detector": "IDEA-Research/grounding-dino-tiny",
}
REVISIONS = {
    "Small": "ed25f3a31f01632728cabb09d1542f84ab7b0056",
    "Base": "f9e44c814b77203eaa57a6bdbbd535f21ede1415",
    "Large": "47b73eefe95e8d44ec3623f8890bd894b6ea2d6c",
    "detector": "a2bb814dd30d776dcf7e30523b00659f4f141c71",
}
MODELSCOPE_PRESETS = {
    "Small": ("facebook/dinov2-small", "3368852df502d7b60bf506eb3abde87533f55164"),
    "Base": ("facebook/dinov2-base", "f1df7050191d50505100e3f845b5014e64dda0b3"),
    "Large": ("facebook/dinov2-large", "b8c1ab6eb90a82f1fd5f228985cd8b80efffc0fc"),
    "detector": ("muse/grounding-dino-base", "8cda6bc5005d5813136ebe5ed2c6223fdcef9978"),
}
FILES = ("*.json", "*.safetensors", "*.txt", "*.model")


def local_model(folder):
    if not folder:
        raise ValueError("请指定本地模型目录")
    path = Path(folder).resolve(strict=True)
    files = sorted(p for p in path.iterdir()
                   if p.is_file() and any(p.match(pattern) for pattern in FILES))
    if not (path / "config.json").is_file() or not any(p.suffix == ".safetensors" for p in files):
        raise ValueError(f"模型目录缺少 config.json 或 safetensors 权重：{path}")
    expected = path / "sha256-manifest.json"
    manifest = {p.name: digest(p) for p in files if p != expected}
    if expected.exists() and json.loads(expected.read_text(encoding="utf-8")) != manifest:
        raise ValueError(f"模型 SHA-256 清单不匹配：{path}")
    key = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    return path, key


def download(source, repo, revision, destination, progress=None, checkpoint=lambda: None):
    if not revision or revision in ("main", "master", "latest"):
        raise ValueError("请提供固定提交或不可变版本")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repo) or any(part in (".", "..") for part in repo.split("/")):
        raise ValueError("请输入公开模型仓库 ID，格式为 发布者/模型名")
    checkpoint()
    destination = str(destination)
    if source == "Hugging Face":
        if not re.fullmatch(r"[0-9a-f]{40}", revision):
            raise ValueError("Hugging Face 修订必须是 40 位提交哈希")
        os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
        os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
        from huggingface_hub import HfApi, snapshot_download
        from tqdm.auto import tqdm

        class Progress(tqdm):
            def __init__(self, *args, **kwargs):
                kwargs["disable"] = False
                kwargs["file"] = StringIO()
                super().__init__(*args, **kwargs)

            def update(self, amount=1):
                checkpoint()
                result = super().update(amount)
                if progress and getattr(self, "total", None):
                    progress(min(self.n, self.total), self.total, f"下载 {self.desc}")
                return result

        metadata = HfApi().model_info(repo, revision=revision, files_metadata=True, token=False)
        path = snapshot_download(repo, revision=revision, allow_patterns=FILES, max_workers=1,
                                 local_dir=destination, token=False,
                                 tqdm_class=Progress if progress else None)
        for file in metadata.siblings:
            name = file.rfilename
            if not any(fnmatch.fnmatchcase(name, pattern) for pattern in FILES):
                continue
            checkpoint()
            local = Path(path) / name
            if file.size is not None and local.stat().st_size != file.size:
                raise ValueError(f"模型文件大小校验失败：{name}")
            if file.lfs and digest(local) != file.lfs.sha256:
                raise ValueError(f"模型 SHA-256 校验失败：{name}")
            if not file.lfs and file.blob_id:
                data = local.read_bytes()
                expected = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
                if expected != file.blob_id:
                    raise ValueError(f"模型 Git 文件校验失败：{name}")
    elif source == "ModelScope":
        path = download_modelscope(repo, revision, destination, progress, checkpoint)
    else:
        raise ValueError("未知模型来源")
    checkpoint()
    return local_model(path)[0]



def download_modelscope(repo, revision, destination, progress, checkpoint):
    import requests
    from modelscope.hub.api import HubApi
    from modelscope.hub.file_download import get_file_download_url

    api = HubApi()
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        tags = api.list_model_revisions_detail(repo)
        revision = next((tag["Sha"] for tag in tags if tag["Revision"] == revision), "")
        if not re.fullmatch(r"[0-9a-f]{40}", revision):
            raise ValueError("请输入有效的 ModelScope 提交哈希或已发布标签")
    files = api.get_model_files(repo, revision=revision, recursive=False)
    folder = Path(destination)
    folder.mkdir(parents=True, exist_ok=True)
    for info in files:
        name = info["Path"]
        wanted = info.get("Sha256", "")
        if (not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name)
                or not any(fnmatch.fnmatchcase(name, pattern) for pattern in FILES)):
            continue
        if not re.fullmatch(r"[0-9a-f]{64}", wanted):
            raise ValueError(f"上游缺少 SHA-256：{name}")
        checkpoint()
        target = folder / name
        size = info["Size"]
        if target.is_file() and target.stat().st_size == size and digest(target) == wanted:
            continue
        partial = folder / f".{name}.{wanted[:12]}.part"
        start = partial.stat().st_size if partial.is_file() else 0
        if start != size:
            if start > size:
                start = 0
            url = get_file_download_url(repo, name, revision, api.endpoint)
            headers = {"Accept-Encoding": "identity"}
            if start:
                headers["Range"] = f"bytes={start}-"
            with requests.get(url, headers=headers, timeout=(15, 30), stream=True) as response:
                response.raise_for_status()
                if response.status_code == 200:
                    start = 0
                elif (response.status_code != 206
                      or not response.headers.get("Content-Range", "").startswith(f"bytes {start}-")):
                    raise OSError(f"下载服务器返回了无效的文件范围：{name}")
                with partial.open("ab" if start else "wb") as output:
                    for block in response.iter_content(chunk_size=1024*1024):
                        checkpoint()
                        output.write(block)
                        start += len(block)
                        if progress:
                            progress(min(size, start), size, f"下载 {name}")
        if partial.stat().st_size != size or digest(partial) != wanted:
            partial.unlink(missing_ok=True)
            raise ValueError(f"ModelScope 文件校验失败：{name}")
        partial.replace(target)
    return folder