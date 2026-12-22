"""F03 合成配对范围、随机用途和估权证据。无正式登记入口。"""

from hashlib import sha256

import numpy as np
import yaml

from . import preflight_source_volleyball as source
from .inputs import weight_evidence
from .inputs.acceptance import compare
from .inputs.batch_records import versions
from .preflight import digest
from .preflight_volleyball import P0, PINS, ROOT

MODE = "synthetic-Verify"
PROTOCOL = "synthetic-pairs.v1"
BATCH = "fixture-v1"
WEIGHTED = frozenset(f"C{i}" for i in range(3, 13))


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def pair_plan():
    """按固定表 29 展开计划。专项和定量不合并。"""
    raw = (ROOT / P0).read_bytes()
    need(sha256(raw).hexdigest() == PINS[P0], "P0 matrix version")
    matrix = yaml.safe_load(raw)

    def expand(groups):
        return versions([f"C{i}" for i in sorted(set().union(*groups))])

    local = expand(matrix["test"].values())
    validation = expand(matrix["validation"].values())
    sensitivity = expand([matrix["validation"]["1.3A"]])
    test = sorted(local + versions(["C13"]), key=lambda k: (int(k[0][1:]), k[1]))
    special = versions(["C14"])
    need(
        len(local) == 40
        and len(test) == len(set(test)) == 43
        and len(validation) == 10
        and len(sensitivity) == 7
        and set(sensitivity) <= set(validation)
        and not set(special) & set(validation)
        and {c for c, _ in test} == {f"C{i}" for i in range(15)},
        "Unexpected Table 29 scope",
    )
    return dict(
        mode=MODE,
        formal_eligible=False,
        matrix=PINS[P0],
        validation=validation,
        sensitivity=sensitivity,
        local=local,
        test=test,
        special=special,
        special_quantitative=0,
        records={
            s: len(v) * matrix["target"][s]
            for s, v in (("validation", validation), ("test", test))
        },
        formal_seeds=dict(perturbation=[None] * 3, video_resampling=None),
    )


def pair_request(split, conditions=None, *, draws=None, sample_size=1, special=False):
    """只允许 F02 初始名册的有序小样本，不接受路径、外部随机数或运行权限。"""
    need(type(special) is bool and split in ("test", "validation"), "pair split")
    need(not special or split == "validation", "special split")
    need(type(sample_size) is int and 1 <= sample_size <= 3, "fixture size")
    plan = pair_plan()
    scope = plan["special" if special else split]
    allowed = list(dict.fromkeys(c for c, _ in scope))
    cs = allowed if conditions is None else conditions
    need(
        type(cs) is list
        and cs
        and all(type(c) is str and c in allowed for c in cs)
        and len(set(cs)) == len(cs),
        "pair conditions",
    )
    if cs == ["C0"]:
        need(draws is None, "C0 has no draw")
    elif draws is not None:
        need(
            type(draws) is list
            and draws
            and all(type(d) is int and 1 <= d <= 3 for d in draws)
            and len(set(draws)) == len(draws),
            "pair draws",
        )
    selected = [
        [c, d] for c, d in scope if c in cs and (not d or draws is None or d in draws)
    ]
    return dict(
        mode=MODE,
        formal_eligible=False,
        protocol=PROTOCOL,
        batch=BATCH,
        split=split,
        special=special,
        sample_size=sample_size,
        versions=selected,
        matrix=plan["matrix"],
        formal_seeds=plan["formal_seeds"],
        streams=dict(
            purpose="perturbation-special" if special else "perturbation",
            derivation="sha256-le32-v1",
            generator="PCG64",
            numpy=np.__version__,
        ),
    )


def validate_request(request):
    need(
        type(request) is dict and type(request.get("versions")) is list,
        "invalid request",
    )
    try:
        pairs = request["versions"]
        cs = list(dict.fromkeys(c for c, _ in pairs))
        draws = list(dict.fromkeys(d for _, d in pairs if d is not None))
        expected = pair_request(
            request["split"],
            cs,
            draws=draws or None,
            special=request["special"],
            sample_size=request["sample_size"],
        )
    except (TypeError, KeyError) as exc:
        raise ValueError("invalid pair request") from exc
    compare("request", request, expected)
    return bool(WEIGHTED.intersection(cs))


def stream_key(row, request, draw):
    """同一划分、片段与轮次不随条件子集变化。用途由各 P0 生成器分配。"""
    domain = [PROTOCOL, BATCH, request["streams"], draw]
    return dict(
        split=request["split"],
        video=row["video"],
        anchor=row["anchor"],
        draw=draw,
        data=source.NAME,
        protocol=PROTOCOL,
        seed=None if draw is None else int(digest(domain)[:16], 16),
        source_id=row["member"],
    )


def synthetic_b2():
    """独立人工统计夹具，不冒充 F02 匀速骨架的实测估权或正式冻结记录。"""
    # 30,600 个中心。前 14 个关节各有 2 个尾部值，其余各 1 个。
    counts = [2] * 14 + [1] * 3
    samples = [np.repeat([1.0, 2.0], [1800 - n, n]) for n in counts]
    levels = weight_evidence.estimates({"synthetic-train": samples})
    estimate = next(r for r in levels if r["level"] == "P99.9")
    need(estimate["exceed"] == counts and estimate["n"] == 30600, "B2 training sample")
    training = dict(
        mode=MODE,
        split="train",
        version="fixture-tail.v1",
        samples=digest([x.tolist() for x in samples]),
        estimate=estimate,
    )
    freeze = dict(
        training=digest(training),
        level=estimate["level"],
        threshold=estimate["threshold"],
        weights=estimate["weights"].copy(),
    )
    validation = np.array([1.0, 1.25, 1.5, 2.0])
    review = dict(
        split="validation",
        freeze=digest(freeze),
        sample=digest(validation.tolist()),
        above=int((validation > freeze["threshold"]).sum()),
    )
    return dict(
        mode=MODE,
        formal_eligible=False,
        training=training,
        freeze=freeze,
        review=review,
    )


def validate_b2(evidence):
    """逐项核对来源、二进制浮点值与独立保存的估权身份。"""
    expected = synthetic_b2()
    need(
        digest(expected)
        == "098fc807e23a1c46f17cca621f68fc0c9e87ae6ff75a2126db7aa7790632fa09",
        "B2 fixture drift",
    )
    compare("B2", evidence, expected)
    return digest(expected), np.asarray(expected["freeze"]["weights"], dtype=np.float64)
