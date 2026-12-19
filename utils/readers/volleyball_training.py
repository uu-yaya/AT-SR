"""不打开其他分路，从登记的 Volleyball 片段身份恢复训练人体来源。"""

from .volleyball_inventory import SAMPLE


def validate_training_record(record):
    sample = record["sample"]
    match = SAMPLE.fullmatch(sample)
    if not match:
        raise ValueError(f"Invalid training sample {sample}")
    v, a = map(int, match.groups())
    if (
        record["video"] != v
        or record["label_key"] != sample
        or record["frames"] != list(range(a - 10, a + 10))
        or record["sources"]["human"]["path"] != f"joints/{v}/{a}.pickle"
    ):
        raise ValueError(f"{sample}: training source identity or frame window mismatch")


def verify_partition(source, split, videos, samples, names):
    from .anatomy import COCO
    from .volleyball_inventory import EXPECTED

    count, size = EXPECTED[split]
    if (
        tuple(names) != COCO
        or len(videos) != count
        or (len(samples) != size and (not source.synthetic or split != "train"))
    ):
        raise ValueError(f"Incomplete {split} roster or inconsistent joint order")
    others = {
        int(s.split("-")[0])
        for group, rows in source.registry["roster"].items()
        if group != split
        for s in rows
    }
    if set(videos).intersection(others):
        raise ValueError(f"Repeated source video in {split}")
