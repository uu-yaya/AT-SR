"""Portable random-stream identities for generated experiment inputs."""

import hashlib
import json
import re

import numpy as np

from utils.readers.registry import sample_seed


def anonymous_scope(dataset, reader, clip):
    # Paths locate files; roles describe how the reader interprets each file.
    sources = clip.sources
    if not sources or any(
        not isinstance(role, str) or not re.fullmatch(r"[\w.-]+", role)
        or (value is not None and not re.fullmatch(r"[0-9a-fA-F]{64}", str(value)))
        for role, value in sources.items()
    ):
        raise ValueError(f"{clip.name}: anonymous sampling requires source hashes keyed by logical role")
    fields = ("task", "layout", "units", "fields", "observation_policy", "occupancy_policy",
              "frame_offsets", "stride", "person_ids", "joint_names", "ball_first_offset", "ball_frame_count")
    interpretation = {key: dataset[key] for key in fields if key in dataset}
    if hasattr(reader, "sampling_config"):
        interpretation["reader_options"] = reader.sampling_config()
    return dict(reader=dataset["adapter"], interpretation=interpretation, sources=sources)


def domain_words(domain):
    encoded = json.dumps(domain, sort_keys=True, allow_nan=False).encode()
    return list(map(int, np.frombuffer(hashlib.sha256(encoded).digest(), "<u4")))


def independent_seed(exp, reader, clip, condition):
    seed = sample_seed(reader, clip.name, condition["seed"])
    if not exp.dataset.get("id"):
        scope = anonymous_scope(exp.dataset, reader, clip)
        seed.extend(domain_words([scope, exp.spec["split"], condition["id"]]))
    return seed
