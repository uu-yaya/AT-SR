"""Resolve coordinates by sample identity in one fingerprinted, ordered split."""
import json
from functools import lru_cache

import numpy as np

from atsr.recognizers.profiles import resource, verify


class FrozenSplit:
    def __init__(self, root, dataset, split, binding):
        path = root / binding["path"]
        verify(path, binding["sha256"])
        manifest = json.loads(path.read_bytes())
        if (manifest["dataset"], manifest["split"]) != (dataset, split):
            raise ValueError(f"Frozen dataset or split mismatch for {path}")
        roster = root / manifest["roster"]
        verify(roster, manifest["roster_sha256"])
        self.samples = json.loads(roster.read_bytes())
        self.indices = {name: row for row, name in enumerate(self.samples)}
        if not self.samples or len(self.indices) != len(self.samples):
            raise ValueError(f"Empty or ambiguous roster: {roster}")
        self.directory = path.parent
        self.versions = manifest["versions"]
        self.roster_sha256 = manifest["roster_sha256"]
        self.arrays = {}

    def array(self, version):
        if version not in self.arrays:
            record = self.versions[version]
            path = self.directory / record["path"]
            verify(path, record["sha256"])
            array = np.load(path, mmap_mode="r", allow_pickle=False)
            if (array.shape != (len(self.samples), 20, 12, 17, 2)
                    or list(array.shape) != record["shape"] or array.dtype.name != record["dtype"]):
                raise ValueError(f"Frozen input shape or dtype mismatch: {path}")
            self.arrays[version] = array
        return self.arrays[version]

    def row(self, version, sample):
        return self.array(version)[self.indices[sample]]


PORTABLE_INPUTS_SHA256 = "68331075d05d4dffbfcb858c375c84ef3270dbb571ef6f6210563328442cc75c"


@lru_cache(maxsize=1)
def _portable_inputs():
    path = resource("portable_inputs.json")
    verify(path, PORTABLE_INPUTS_SHA256)
    return json.loads(path.read_bytes())


def verify_sample_binding(exp, version, sample, sha256):
    """Return True for a published slice; other windows require the registered batch."""
    archive = exp.frozen
    record = _portable_inputs().get(sha256)
    if record is None:
        if archive is None or version not in archive.versions or sample not in archive.indices:
            raise ValueError(f"Unregistered frozen sample: {version}/{sample}")
        return False

    identity = (exp.dataset["id"], exp.spec["split"], version, sample)
    if tuple(record[key] for key in ("dataset", "split", "version", "sample")) != identity:
        raise ValueError(f"Frozen sample identity mismatch: {version}/{sample}")
    if archive is not None and (
        archive.roster_sha256 != record["roster_sha256"]
        or archive.indices.get(sample) != record["row"]
        or archive.versions.get(version, {}).get("sha256") != record["batch_sha256"]
    ):
        raise ValueError(f"Frozen sample disagrees with split manifest: {version}/{sample}")
    return True


def read_sample_file(exp, version, sample, binding):
    path = exp.root / binding["path"]
    sha256 = binding["sha256"]
    portable = verify_sample_binding(exp, version, sample, sha256)
    verify(path, sha256)
    window = np.load(path, allow_pickle=False)
    if not portable:
        reference = exp.frozen.row(version, sample)
        if (window.shape != reference.shape or window.dtype != reference.dtype
                or window.tobytes() != reference.tobytes()):
            raise ValueError(f"Frozen sample differs from its registered row: {version}/{sample}")
    return window
