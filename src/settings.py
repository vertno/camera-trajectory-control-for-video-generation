"""读取实验参数与上游版本。所有入口都能从仓库以外的工作目录运行。"""
import hashlib
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RECIPE = ROOT / "reference" / "experiment.toml"


def read_toml(path):
    with Path(path).open("rb") as stream:
        return tomllib.load(stream)


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()
