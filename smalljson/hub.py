"""Downloading the pretrained model from Hugging Face with plain Python (urllib), once, into a local folder.

Everything is pinned: one exact revision of the model, and the SHA-256 fingerprint of every file. So everyone gets
the same bytes, and a file that was changed or cut short is caught.
"""
import hashlib
import os
import tempfile
import urllib.request
from pathlib import Path

BASE_MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"
REVISION = "12fd25f77366fa6b3b4b768ec3050bf629380bac"
SHA256 = {  # the three files the project needs: the model's settings, its tokenizer and its weights
    "config.json": "8eb740e8bbe4cff95ea7b4588d17a2432deb16e8075bc5828ff7ba9be94d982a",
    "tokenizer.json": "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c",
    "model.safetensors": "5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c",
}


class ModelFiles:
    """The base model's files in a local folder, downloaded the first time they are needed."""

    def __init__(self, cache=None, base_url=None, files=None):
        root = cache or os.environ.get("SMALLJSON_CACHE") or Path.home() / ".cache" / "smalljson"
        self.folder = Path(root) / f"SmolLM2-135M-Instruct-{REVISION[:7]}"
        self.base_url = (base_url or f"https://huggingface.co/{BASE_MODEL}/resolve/{REVISION}").rstrip("/")
        self.files = SHA256 if files is None else files
        if any(name in ("", ".", "..") or Path(name).name != name for name in self.files):
            raise ValueError("each file name must be a plain name, without folders, so it stays in the cache folder")

    def fetch(self):
        """Downloads every missing or damaged file, checks all of them, and returns the folder."""
        self.folder.mkdir(parents=True, exist_ok=True)
        for name, digest in self.files.items():
            path = self.folder / name
            if path.exists() and self.sha256(path) == digest:
                continue
            print(f"downloading {name} into {self.folder} ...", flush=True)
            # A new temporary file for each download: a cut-off or wrong download never takes the file's name,
            # and two programs downloading at once do not write into the same file.
            with tempfile.NamedTemporaryFile(dir=self.folder, prefix=f".{name}.", suffix=".part", delete=False) as tmp:
                part = Path(tmp.name)
            try:
                self.download(f"{self.base_url}/{name}", part)
                if self.sha256(part) != digest:
                    raise ValueError(f"{name}: the downloaded file is not the pinned one (its SHA-256 differs)")
                part.replace(path)
            finally:
                part.unlink(missing_ok=True)
        return self.folder

    @staticmethod
    def download(url, path):
        with urllib.request.urlopen(url, timeout=60) as response, open(path, "wb") as out:
            while chunk := response.read(1 << 20):
                out.write(chunk)

    @staticmethod
    def sha256(path):
        digest = hashlib.sha256()
        with open(path, "rb") as stream:
            while chunk := stream.read(1 << 20):
                digest.update(chunk)
        return digest.hexdigest()


def model_folder(source):
    """A model folder for `source`: the base model's name (downloaded once) or a folder on this computer."""
    if source in (BASE_MODEL, "base"):
        return ModelFiles().fetch()
    folder = Path(source)
    if not (folder / "model.safetensors").exists():
        raise FileNotFoundError(f"{folder}: no model.safetensors here (give a model folder or {BASE_MODEL!r})")
    return folder
