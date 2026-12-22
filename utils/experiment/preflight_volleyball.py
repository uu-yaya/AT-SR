"""Volleyball 的计划适配器。只碰锁文件、代码和按需读取的静态配置，不打开名册或运行目录。"""

from hashlib import sha256
from math import ceil
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
P0 = "config/volleyball/p0-batches.yaml"
PAD = "config/volleyball/pad-calibration.yaml"
P5 = "atsr/resources/volleyball/effective_train_mps.yaml"
P6 = "config/volleyball/recognition-verify.yaml"
BOOTSTRAP = "config/volleyball/recognition-bootstrap.yaml"
PINS = {
    BOOTSTRAP: "9b58b2dc6b32f8302fbe9f5747f0213bd55568cfdf4b8d6a00b905de02063df7",
    PAD: "d976be8474e369bb9fa83f2e9c1b13298f2aad30334ce32b42ebc74163e4aab0",
    P0: "d3e30b6ca93040f7aa83c37fc4df7b4698a7b5226e9d45fc447b2318996d9039",
    P5: "4633277dfc5ffb25160268acb05ee3ec1fd00ee7f9efea52deba6d2c157fd1e3",
    P6: "3e3ab4fbce72272eb4f9a792eb373ff6e4d9351ed86bf4c23575178a356752e6",
}


def _methods(cfg):
    main = {("Clean-Ref", "C0")}
    for c in cfg["table59a"]:
        main.add(("AT-SR", c))
        if c != "C0":
            main.add(("Unrepaired", c))
    main.update((m, c) for c, m in cfg["table59b"])
    table62 = {
        (m, c)
        for module, cs in cfg["table61"].items()
        for c in cs
        for m in ("AT-SR", "w/o " + module)
    }
    ablation = table62 | {("Clean-Ref", "C0")}
    ablation.update(("Unrepaired", c) for c in cfg["table61"]["OFMR"])
    intervals = table62 | {(m, c) for c, m in cfg["table59b"] if c in {"C5", "C6"}}
    return {"4.4": main, "4.5": ablation, "intervals": intervals}


def expand(requests):
    from .preflight import digest

    sources = {}

    def read(name):
        body = (ROOT / name).read_bytes()
        sources[name] = sha256(body).hexdigest()
        if name in PINS and sources[name] != PINS[name]:
            raise ValueError(f"Static protocol version mismatch: {name}")
        return body

    for name in (
        "uv.lock",
        "utils/experiment/preflight.py",
        "utils/experiment/preflight_volleyball.py",
    ):
        read(name)
    code = digest(sources)
    p0 = yaml.safe_load(read(P0))
    local = {
        q: (split, cs)
        for split in ("validation", "test")
        for q, cs in p0[split].items()
    }
    allowed = {
        *local,
        "4.4",
        "4.5",
        "intervals",
        "train",
        "calibration",
        "C14-validation",
    }
    if set(requests) - allowed - {"all"}:
        raise ValueError("Outside protocol: " + str(sorted(set(requests) - allowed)))
    scope = allowed - {"C14-validation"} if "all" in requests else set()
    scope.update(set(requests) - {"all"})
    if {"4.4", "4.5"} <= scope:
        scope.add("intervals")
    sizes = dict(train=2720, **p0["target"])
    recognition = {}
    draws = (1, 2, 3)
    if scope.intersection({"4.4", "4.5", "intervals"}):
        rec = yaml.safe_load(read(P6))
        recognition = _methods(rec)
        draws = rec["draws"]
    batch = None
    if "train" in scope or recognition:
        train = yaml.safe_load(read(P5))
        epochs = train["scheduler_args"][train["lr_scheduler"]]["max_epoch"]
        batch = train["dataset_args"]["eval_batch_size"]
    tasks = {}
    inputs = set()
    predictions = set()
    references = {}

    def add(name, role, *deps, config=P0, **work):
        spec = dict(
            role=role,
            depends=list(deps),
            version=digest([code, sources[config]]),
            **work,
        )
        if tasks.setdefault(name, spec) != spec:
            raise ValueError("Conflicting dependencies for " + name)
        return name

    def source(name):
        return add(name, "source")

    def raw(split):
        return add(
            "raw/" + split,
            "inputs",
            source("roster/" + split),
            source("pose/" + split),
            source("ball/" + split),
            members=sizes[split],
        )

    if scope - {"train", "C14-validation"}:
        read(PAD)

    def calibration():
        return add(
            "calibration",
            "predict",
            source("roster/train"),
            source("pose/train"),
            config=PAD,
            thresholds=25,
            boundaries=2,
        )

    def features(piece, method):
        # 记录进入识别器的数值依赖。历史核验附带的轨迹不影响 Miss-Only 的填补。
        if method in {"Clean-Ref", "Unrepaired"}:
            return piece
        if method == "Mask-Only":
            return add("RMFM/Mask-Only/" + piece, "predict", piece)
        if method == "Miss-Only":
            filled = add("fill-Xin/" + piece, "predict", piece)
            return add("RMFM/Miss-Only/" + piece, "predict", filled)

        pad = add("PAD/" + piece, "predict", piece, calibration())
        branch = method + "/" + piece
        if method in {"w/o SCG", "w/o ITRC", "Naive-Rep"}:
            offset = add("variant/" + branch, "predict", pad, piece)
            filled = add(
                "OFMR/" + branch,
                "predict",
                offset,
                piece,
                endpoints="Xin" if method == "Naive-Rep" else "Xoff",
            )
            return add("RMFM/" + branch, "predict", filled)
        offset = add("SOR/" + piece, "predict", pad, piece)
        if method == "w/o OFMR":
            filled = add("input-endpoints/" + piece, "predict", offset, piece)
            return add("RMFM/" + branch, "predict", filled)
        filled = add("OFMR/" + piece, "predict", offset, piece)
        if method == "w/o RMFM":
            return filled
        return add("RMFM/" + piece, "predict", filled)

    def selected_model():
        # 逐轮汇总各阶段的工作量，训练更新与验证预测均不依赖验证标签。
        trained = add(
            "train",
            "train",
            raw("train"),
            source("labels/train"),
            config=P5,
            epochs=epochs,
            seed_reference=train["seed"],
            updates=epochs
            * ceil(sizes["train"] / train["dataset_args"]["train_batch_size"]),
            validation_batches=epochs * ceil(sizes["validation"] / batch),
            validation_scores=epochs * sizes["validation"],
        )
        sealed = add(
            "validation-seal",
            "train",
            trained,
            raw("validation"),
            config=P5,
            epochs=epochs,
            members_per_epoch=sizes["validation"],
            classes=8,
        )
        scores = add(
            "score/validation",
            "score",
            sealed,
            source("labels/validation"),
            config=P5,
            epochs=epochs,
            statistic="integer-correct",
        )
        return add(
            "selected-model",
            "train",
            trained,
            scores,
            config=P5,
            criterion="first-maximum",
        )

    def b2():
        # 对应 inputs/b2.py 的训练估计、冻结与验证复核。两路均只读取人体。
        return add(
            "B2",
            "inputs",
            source("roster/train"),
            source("pose/train"),
            source("B2/training-evidence"),
            source("B2/freeze"),
            source("roster/validation"),
            source("pose/validation"),
            source("B2/validation-review"),
        )

    def shards(split, c, *, special=False):
        deps = [raw(split)]
        if c != "C0":
            deps.append(
                source("C14-validation-streams" if special else "perturbation-streams")
            )
        if 3 <= int(c[1:]) <= 12:
            deps.append(b2())
        for draw in [None] if c == "C0" else draws:
            key = f"{split}/{c}" + (f"/{draw}" if draw else "")
            if not special:
                inputs.add(key)
            yield add(
                "inputs/" + key,
                "inputs",
                *deps,
                members=sizes[split],
                condition=c,
                draw=draw,
                special=special,
            )

    special = {}
    if "C14-validation" in scope:
        # 专项只读回查已登记的验证清单，不请求定量预测或评分。
        pieces = list(shards("validation", "C14", special=True))
        records = len(pieces) * sizes["validation"]
        special["C14-validation"] = dict(
            pieces=pieces, groups=len(pieces), records=records, quantitative_versions=0
        )
        add(
            "check/C14-validation",
            "score",
            *pieces,
            source("reference/special-C14"),
            members=records,
            special=True,
            quantitative_versions=0,
        )

    if "calibration" in scope:
        calibration()
    if "train" in scope:
        selected_model()
    for q in sorted(scope.intersection(local)):
        split, cs = local[q]
        pieces = [k for n in cs for k in shards(split, f"C{n}")]
        references[q] = pieces
        seals = []
        for piece in pieces:
            pad = add("PAD/" + piece, "predict", piece, calibration())
            if q.startswith("1."):
                variants = {"1.1": 2, "1.2": 4, "1.3A": 5, "1.3": 2}
                seal = add(
                    q + "/" + piece, "predict", pad, piece, schemes=variants.get(q, 1)
                )
            else:
                seal = add("SOR/" + piece, "predict", pad, piece)
                if q.startswith("3."):
                    seal = add("OFMR/" + piece, "predict", seal, piece)
            if q == "3.2":
                seal = add("RMFM/" + piece, "predict", seal)
            seals.append(seal)
        add(
            "score/" + q,
            "score",
            *seals,
            source("reference/" + split),
            members=len(pieces) * sizes[split],
        )

    for q in sorted(scope.intersection(recognition)):
        seals = []
        model = selected_model()
        for method, c in sorted(recognition[q]):
            for piece in shards("test", c):
                deps = [features(piece, method), model]
                key = add(
                    f"recognition/{method}/{piece}",
                    "predict",
                    *deps,
                    config=P6,
                    method=method,
                    members=sizes["test"],
                )
                predictions.add(key)
                seals.append(key)
        references[q] = seals
        if q == "intervals":
            # 表 59(b) 四项与表 62 八项只取本组两侧的预测，独立验封后关联标签。
            bootstrap = yaml.safe_load(read(BOOTSTRAP))
            add(
                "intervals",
                "score",
                *seals,
                source("labels/test"),
                source("resampling-index"),
                config=BOOTSTRAP,
                comparisons=sum(m != "AT-SR" for m, c in recognition[q]),
                draws=bootstrap["draws"],
                videos=bootstrap["videos"],
            )
        else:
            add("score/" + q, "score", *seals, source("labels/test"), config=P6)
    records = len(predictions) * sizes["test"]
    counts = {
        split: sum(x.startswith(split + "/") for x in inputs)
        for split in ("validation", "test")
    }
    summary = dict(
        scope=sorted(scope),
        references=references,
        special=special,
        sizes=sizes,
        input_groups=counts,
        input_records={s: n * sizes[s] for s, n in counts.items()},
        predictions=len(predictions),
        prediction_records=records,
        training=tasks.get("train"),
        prediction_batches=(
            len(predictions) * ceil(sizes["test"] / batch) if predictions else 0
        ),
        budget=dict(
            score_bytes=records * 8 * 4,
            validation_score_bytes=tasks.get("train", {}).get("validation_scores", 0)
            * 8
            * 4,
            central_window_xy_bytes_if_float32=(
                sum(n * sizes[s] for s, n in counts.items())
                + sum(item["records"] for item in special.values())
            )
            * 20
            * 12
            * 17
            * 2
            * 4,
            tensor_bytes_if_retained=records * 4 * 4 * 20 * 216 * 4,
            batch_size=batch,
            peak_memory_bytes=None,
            full_run_reserve_gib=150,
            measured=False,
        ),
    )
    return tasks, summary, sources
