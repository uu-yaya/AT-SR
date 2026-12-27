"""逐档重放 Formal 实验 2.1–3.2。每个进程只处理一个已标定的 PAD 档位。"""

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import sys
from uuid import uuid4

from atsr.sor import independent_temporal_reference_construction as itrc
from atsr.sor import neighbour_candidates
from utils.io import need, now, read, sha
from . import formal_features as features, formal_pad as pad
from . import formal_pairs as pairs, formal_pairs_source as fs
from . import formal_recover as recover, formal_recover_rules as rules
from . import formal_sor as sor, formal_sor_adjacent as adjacent
from . import formal_sor_score as sor_score, formal_sor_tables as sor_tables
from .inputs.acceptance import compare
from .inputs.build import fingerprint
from .pad_contract import checked_json, checked_ref

ORIGINAL = "922c1c7e146bafc41f81971c21f37d0d47e60fdfb276a4b624980671a4009eab"
PLAN = "sor/selection-plan.json"
RULES = "recover/rules.json"
VALIDATION = "sor/reports/validation/receipt.json"
D4 = "pad/evaluation/test/D4/report.json"


def _runtime(out, tau):
    cfg = sor._config()
    need(
        cfg["detector"]["threshold"] == pad.G == tau == rules.rules()["threshold"]
        and cfg["gate"]["threshold"] == rules.rules()["gate_cutoff"] == 0.18359375
        and cfg["offset"]["max_span"] == rules.rules()["max_span"] == 6,
        "PAD, SCG or reference span differs from the registered setting",
    )
    pad.params(out / "pad", "test")
    itrc.G_THRESHOLD = neighbour_candidates.G_THRESHOLD = tau


def _sources(x, out):
    base = checked_json(x / "analysis-freeze.json", ORIGINAL)
    for name, digest in base["pins"].items():
        if name.startswith(("pad/", "sor/", "recover/")):
            continue
        target = out / name
        if (
            name in ("W.txt", "doc.diff", "preregister-checks.log")
            and not target.exists()
        ):
            need(sha(x / name) == digest, f"Changed Formal attachment: {name}")
            fs.freeze_file(target, lambda stream: stream.write((x / name).read_bytes()))
        need(sha(target) == digest, f"Changed shared Formal dependency: {name}")
    need(
        fingerprint(base["matrix"]) == fingerprint(features.matrix()),
        "Recognition matrix",
    )
    return base


def _pad_evidence(out):
    root = out / "pad"
    val = read(root / "evaluation/validation/report.json")["seal"]
    d1 = read(root / "evaluation/validation/D1/report.json")
    cuts = read(root / "evaluation/validation/boundaries.json")
    test = read(root / "test-seal.json")
    d4 = read(out / D4)
    need(
        val["calibration"]
        == test["calibration"]
        == cuts["calibration"]
        == d1["rules"]["calibration"]
        == d4["calibration"]
        == pad.CAL
        and d1["seal"] == fingerprint(val)
        and d1["rules"]["thresholds"] == pad.G
        and d4["evidence"] == fingerprint(test)
        and val["pairs"] == pad.PAIRS["validation"]
        and test["pairs"] == pad.PAIRS["test"]
        and len(val["versions"]) == 10
        and len(test["versions"]) == 43,
        "Different calibration, PAD seals or endpoint evidence",
    )


def _sor_index(root, split):
    """只使用预测函数实际发布的版本摘要建立索引。续跑时保留已发布日志。"""
    jobs = sor.versions(split)
    names = ["validation"] if split == "validation" else ["test0", "test1"]
    for part, name in enumerate(names):
        with (root / f"{name}.log").open("a", encoding="utf-8") as log:
            for c, d in jobs[part :: len(names)]:
                key = pairs.version_key(c, d)
                if (root / "pins" / split / f"{key}.json").exists():
                    sor.checked(root, split, c, d)
                    continue
                print(now(), "SOR", split, key, flush=True)
                with redirect_stdout(log):
                    sor.predict(root, split, c, d)
    target = root / f"{split}.index.json"
    ref = target.with_suffix(".sha256")
    if not target.exists():
        with redirect_stdout(StringIO()) as output:
            sor_score.index(root, split)
        fs.freeze_file(ref, lambda stream: stream.write(output.getvalue().encode()))
    pin = checked_ref(ref)
    index = checked_json(target, pin)
    need(
        set(index["pins"]) == {pairs.version_key(c, d) for c, d in jobs}
        and index["registration"] == sor_score.REGISTERED
        and index["split"] == split,
        "Incomplete SOR index",
    )
    return pin


def _sor_report(root, split, pin):
    """原评分入口先逐版验封，再读取评分真值。未完整发布的尝试留在独立目录。"""
    dest = root / "reports" / split
    if not dest.exists():
        attempt = split + "-" + uuid4().hex
        argv = sys.argv
        try:
            sys.argv = [
                sor_score.__file__,
                str(root),
                split,
                "--index-sha256",
                pin,
                "--dest",
                attempt,
            ]
            sor_score.main()
        finally:
            sys.argv = argv
        (dest.parent / attempt).rename(dest)
    else:
        sor_score.verify(root, split, pin)
    receipt = read(dest / "receipt.json")
    expected = 10 if split == "validation" else 16
    need(
        receipt["index_sha256"] == pin
        and receipt["split"] == split
        and receipt["members"] == expected * pairs.SIZES[split]
        and receipt["versions"] == expected
        and receipt["registration"] == sor_score.REGISTERED
        and receipt["tables_sha256"] == sha(dest / "tables.json")
        and all(sha(fs.ROOT / k) == h for k, h in receipt["code"].items()),
        "SOR scoring receipt mismatch",
    )
    files = receipt["files"]
    if split == "test":
        need(
            files["plan"] == sor_tables.PLAN
            and files["analysis_freeze"] == features.FREEZE
            and files["cases"] == sha(dest / "cases.json"),
            "SOR analysis binding",
        )
    for c, d in sor.versions(split):
        if sor.scope(split, c, d) == "F07":
            continue
        key = pairs.version_key(c, d)
        need(files[key]["sha256"] == sha(dest / f"{key}.bin"), f"SOR records {key}")
        if split == "test":
            need(
                files[key]["summary"] == sha(dest / f"{key}.json"), f"SOR summary {key}"
            )


def _publish(path, value):
    """复用已登记的时间戳时，逐项核对当前依赖和原登记，其余字段不得改变。"""
    ref = path.with_suffix(".sha256")
    if path.exists():
        pin, name = ref.read_text().split()
        need(name == path.name, "Wrong registration filename")
        previous = checked_json(path, pin)
        compare(path.name, previous, dict(value, time=previous["time"]))
        return pin
    pin = fs.freeze(path, dict(value, time=now()))
    fs.freeze_file(ref, lambda stream: stream.write(f"{pin}  {path.name}\n".encode()))
    return pin


def _predict_recovery(x, out, tau, base):
    # 只在需要构造官方特征的进程导入 MP-GCN。纯评分进程可独立调用 bind。
    from . import formal_recover_archive as archive

    root = out / "recover"
    expected = checked_json(x / RULES, base["pins"][RULES])
    expected["settings"]["threshold"] = tau
    expected["implementation"] = sha(rules.__file__)
    rules.register(root)
    compare("Registered P4 rules", read(root / "rules.json"), expected)
    recover.RULE_PIN = sha(root / "rules.json")
    for key, (c, _) in rules.NAMES.items():
        target = "features" if c in rules.C32 else "pins"
        if not (root / target / f"{key}.json").exists():
            archive.run(root, key)
    # finish 重读全部 19 份预测及 10 份特征，逐项复核 FP64 与 FP32 指纹。
    archive.finish(root)
    ready = read(root / "ready.json")
    sealed = checked_json(root / "sealed.json", ready["aggregate"])
    need(
        ready["rules"] == sealed["rules"] == recover.RULE_PIN
        and ready["records"] == sealed["count"] == 25403
        and set(sealed["versions"]) == set(rules.NAMES)
        and set(ready["features"])
        == {k for k, (c, _) in rules.NAMES.items() if c in rules.C32},
        "P4 handoff coverage",
    )


def bind(out: Path, tau: float):
    """在已载入本档 PAD 的新进程中恢复冻结身份。此入口不导入训练框架。"""
    out = out.resolve(strict=True)
    _runtime(out, tau)
    pin, name = (out / "analysis-freeze.sha256").read_text().split()
    need(name == "analysis-freeze.json", "Wrong analysis registration")
    frozen = checked_json(out / name, pin)
    pins = frozen["pins"]
    for path, digest in pins.items():
        need(sha(out / path) == digest, f"Changed analysis dependency: {path}")
    plan = checked_json(out / PLAN, pins[PLAN])
    settings = checked_json(out / RULES, pins[RULES])
    validation = checked_json(out / VALIDATION, pins[VALIDATION])
    need(
        pins["registration.json"] == sor_score.REGISTERED
        and pins["pad/calibration.json"] == pad.CAL
        and plan["test_predictions"] == pins["sor/test.index.json"]
        and plan["validation_receipt"] == pins[VALIDATION]
        and plan["validation_tables"] == validation["tables_sha256"]
        and plan["tau"] == tau
        and plan["delta"] == 0.18359375
        and settings["settings"] == rules.rules()
        and settings["implementation"] == sha(rules.__file__),
        "Wrong grid identities",
    )
    features.FREEZE = sor_tables.FREEZE = pin
    sor_tables.PLAN = pins[PLAN]
    recover.RULE_PIN = pins[RULES]
    adjacent.TEST = pins["sor/test.index.json"]
    features.plan(out)
    return pin


def _score_recovery(out, freeze):
    from . import formal_recover_score as score, formal_recover_tables as tables
    from . import formal_recover_join as join

    root = out / "recover"
    score.FREEZE = tables.FREEZE = freeze
    sealed = score.authorize(root)
    # 单进程逐版调用原评分器，避免 macOS spawn 在子进程重新加载旧常量。
    parts = {key: score.score(root, key, sealed) for key in rules.NAMES}
    need(sealed == score.authorize(root), "P4 changed during scoring")
    metrics = score.metrics
    deps = (
        metrics.rmfm_bias,
        metrics.rmfm_case,
        metrics.rmfm,
        score.arch,
        recover,
        pairs,
    )
    index = fs.freeze(
        root / "score/index.json",
        dict(
            schema="atsr.formal.recover.scored.v1",
            freeze=freeze,
            parts=parts,
            sealed=sealed,
            code=sha(score.__file__),
            metrics=sha(metrics.__file__),
            dependencies={Path(m.__file__).name: sha(m.__file__) for m in deps},
        ),
    )
    tables.combine(root, index)
    join.D4 = sha(out / D4)
    join.D12 = sha(root / "tables/report.json")
    join.check(root)
    receipt = read(root / "joins/receipt.json")
    need(
        receipt["D4"] == join.D4
        and receipt["D12"] == join.D12
        and receipt["records"] == 6 * pairs.SIZES["test"]
        and receipt["table"] == sha(root / "joins/D4_D12.csv"),
        "D4 and D12 endpoint audit",
    )


def run(x: Path, out: Path, tau: float):
    """在独立单档目录运行全部 SOR、OFMR 和 RMFM，返回登记摘要。"""
    x, out = x.resolve(strict=True), out.resolve(strict=True)
    need(out != x, "Formal reference is read-only")
    _runtime(out, tau)
    base = _sources(x, out)
    _pad_evidence(out)
    initial = {
        k: sha(out / k) for k in base["pins"] if not k.startswith(("sor/", "recover/"))
    }
    d4 = sha(out / D4)
    root = out / "sor"
    for folder in (root, out / "recover"):
        need(folder.resolve() == folder, "Non-local output")
        folder.mkdir(exist_ok=True)
    validation = _sor_index(root, "validation")
    _sor_report(root, "validation", validation)
    test = _sor_index(root, "test")
    sor_score.verify(root, "test", test)
    plan = checked_json(x / PLAN, base["pins"][PLAN])
    plan.update(
        tau=tau,
        test_predictions=test,
        validation_receipt=sha(out / VALIDATION),
        validation_tables=sha(root / "reports/validation/tables.json"),
    )
    plan_pin = _publish(out / PLAN, plan)
    adjacent.TEST = test
    for c in ("C5", "C6"):
        for d in (1, 2, 3):
            if not (root / "adjacent" / pairs.version_key(c, d) / "pin.json").exists():
                adjacent.predict(root, c, d)
            for _ in adjacent.iter_adjacent(root, "test", c, d):
                pass
    _predict_recovery(x, out, tau, base)
    pins = {name: sha(out / name) for name in base["pins"]}
    need(
        all(pins[k] == h for k, h in initial.items())
        and sha(out / D4) == d4
        and pins["sor/test.index.json"] == test
        and pins[PLAN] == plan_pin
        and pins[RULES] == recover.RULE_PIN,
        "Changed inputs before analysis registration",
    )
    frozen = dict(
        base,
        pins=pins,
        stage="PAD grid: after SOR and recovery seals, before P3/P4 test scoring",
    )
    freeze = _publish(out / "analysis-freeze.json", frozen)
    need(bind(out, tau) == freeze, "Analysis registration changed")
    _sor_report(root, "test", test)
    need(sha(out / D4) == d4, "PAD endpoint evidence changed")
    _score_recovery(out, freeze)
    need(
        bind(out, tau) == freeze and sha(out / D4) == d4,
        "Changed inputs during scoring",
    )
    return freeze
