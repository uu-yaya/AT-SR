"""Portable random-stream identities for generated experiment inputs."""

import hashlib
import json
import re

import numpy as np

from utils.io import bits
from utils.readers.anatomy import canonical_names, joint_names
from utils.readers.registry import sample_seed


def validate_source_roles(sample, sources):
    if not isinstance(sources, dict) or not any(sources.values()) or any(
        not isinstance(role, str) or not re.fullmatch(r"[\w.-]+", role)
        or (value is not None and (not isinstance(value, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", value)))
        for role, value in sources.items()
    ):
        raise ValueError(f"{sample}: anonymous sampling requires source hashes keyed by logical role")


def anonymous_scope(dataset, reader, clip):
    # Paths locate files; roles describe how the reader interprets each file.
    sources = {role: value.lower() if value else None for role, value in clip.sources.items()}
    fields = ("task", "layout", "units", "fields", "observation_policy", "occupancy_policy",
              "frame_offsets", "stride", "person_ids", "ball_first_offset", "ball_frame_count")
    interpretation = {key: dataset[key] for key in fields if key in dataset}
    interpretation["joint_names"] = canonical_names(joint_names(dataset))
    interpretation["canonical_xy_sha256"] = bits(clip.xy)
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
