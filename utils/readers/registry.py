"""按名称查找数据集适配器，支持通过已安装的 atsr.readers 入口点注册的读取器。"""

import hashlib
import inspect
from importlib.metadata import entry_points
from pathlib import Path

import numpy as np

from .volleyball import Volleyball


def reader_type(name):
    if name == "volleyball_hrnet":
        return Volleyball
    matches = list(entry_points(group="atsr.readers", name=name))
    if len(matches) != 1:
        raise ValueError(f"Expected one registered dataset reader for {name!r}, found {len(matches)}")
    return matches[0].load()


def audit_factory(name):
    """单独登记原始核验入口，不改变历史片段读取器的实现指纹。"""
    if name == "volleyball_hrnet":
        from .volleyball_audit import VolleyballSource
        return VolleyballSource
    return reader_type(name).audit_source


def reader_identity(name, adapter):
    source = Path(inspect.getfile(adapter))
    with source.open("rb") as stream:
        source_sha = hashlib.file_digest(stream, "sha256").hexdigest()
    identity = dict(
        adapter=name, implementation=f"{adapter.__module__}.{adapter.__qualname__}", sha256=source_sha
    )
    matches = list(entry_points(group="atsr.readers", name=name))
    if name != "volleyball_hrnet" and len(matches) == 1 and matches[0].dist is not None:
        dist = matches[0].dist
        identity.update(distribution=dist.metadata["Name"], version=dist.version)
        record = dist.read_text("RECORD")
        if record is not None:
            identity["distribution_record_sha256"] = hashlib.sha256(record.encode()).hexdigest()
    return identity


def checked_samples(samples):
    if not isinstance(samples, list) or not samples or len(set(samples)) != len(samples):
        raise ValueError("Expected an ordered, nonempty list of unique sample IDs")
    for name in samples:
        if (
            not isinstance(name, str)
            or not name
            or Path(name).name != name
            or name
            in {
                ".",
                "..",
                "scores",
                "evaluation_only",
                "manifest.json",
                "effective.yaml",
                "run.json",
                "predictions.json",
                "predictions_frozen.json",
                "run.log",
            }
            or "\\" in name
            or "\x00" in name
        ):
            raise ValueError(f"Invalid sample ID: {name!r}")
    return samples


def sample_seed(reader, sample, seed):
    if hasattr(reader, "seed_words"):
        return [seed, *reader.seed_words(sample)]
    key = hashlib.sha256(sample.encode("utf-8")).digest()
    return [seed, *np.frombuffer(key, dtype="<u4").tolist()]


def training_validator(name):
    """数据集负责解释原始样本名、来源视频与真实帧窗。"""
    if name == "volleyball_hrnet":
        from .volleyball_training import validate_training_record

        return validate_training_record
    return reader_type(name).validate_training_record


def partition_validator(name):
    if name == "volleyball_hrnet":
        from .volleyball_training import verify_partition

        return verify_partition
    return reader_type(name).verify_partition


def b2_registration(name):
    """独立保管已核准的验证回执摘要。选档和权重只从决定原件读取。"""
    if name == "volleyball_hrnet":
        return (
            Path(__file__).resolve().parents[2] / "config/volleyball/b2-verify.json",
            "ff5ad244d65e3f21990a65d3be9032976ca3eeca4590500e887f97f7e683c0f2",
        )
    raise ValueError(f"No reviewed B2 registration for {name}")


def check_b2_inventory(name, source, split):
    """单独核对适用的人体名册，返回本次核验实现指纹。"""
    if name == "volleyball_hrnet":
        from .volleyball_b2 import check_inventory
    else:
        check_inventory = reader_type(name).check_b2_inventory
    check_inventory(source, split)
    return hashlib.sha256(Path(inspect.getfile(check_inventory)).read_bytes()).hexdigest()
