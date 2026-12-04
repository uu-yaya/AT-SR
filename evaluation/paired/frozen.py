"""Resolve coordinates by sample identity in one fingerprinted, ordered split."""
import json

import numpy as np

from atsr.recognizers.profiles import verify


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
        self.sample_files = binding.get("sample_files", {})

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

    def registered_sample(self, version, sample, sha256):
        identity = self.sample_files.get(sha256)
        if identity is None:
            return False
        if (identity["version"], identity["sample"]) != (version, sample):
            raise ValueError(f"Frozen sample identity mismatch: {version}/{sample}")
        return True

    def sample_file(self, version, sample, path, expected_sha256):
        """Verify an extracted window against its registered identity or its batch row."""
        verify(path, expected_sha256)
        window = np.load(path, allow_pickle=False)
        if not self.registered_sample(version, sample, expected_sha256):
            reference = self.row(version, sample)
            if (window.shape != reference.shape or window.dtype != reference.dtype
                    or window.tobytes() != reference.tobytes()):
                raise ValueError(f"Frozen sample differs from its registered row: {version}/{sample}")
        return window
