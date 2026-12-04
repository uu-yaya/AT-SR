import hashlib
import os
from importlib.resources import files
from pathlib import Path

import yaml


def resource(name):
    if name in {"mpgcn_epoch50.yaml", "composer_original.yaml"}:
        return files("atsr_recognizer_configs").joinpath(name)
    return files("atsr.resources.volleyball").joinpath(name)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify(path, expected):
    actual = digest(path)
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch for {path}: {actual} != {expected}")
    return actual


def artifact(root, spec, key):
    override = os.environ.get(spec.get(key+"_env", ""))
    return (Path(root) / (override or spec[key])).resolve()


def default_mpgcn():
    return yaml.safe_load(resource("mpgcn_epoch50.yaml").read_bytes())
