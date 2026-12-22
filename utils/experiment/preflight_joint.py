"""F14 受控方内存夹具。各角色只接收本阶段的投影，不交付联合包。"""

from utils.io import need, sha
from . import preflight as pf
from . import preflight_features as features
from . import preflight_joint_checks as checks
from . import preflight_joint_faults as faults
from . import preflight_pad as pad
from . import preflight_presentation as presentation
from . import preflight_recognition as recognition
from . import preflight_scoring as scoring
from . import preflight_selection as selection
from . import preflight_sor as sor
from . import preflight_timing as timing
from . import preflight_train_events as train
from .preflight_sources import synthetic_view

__all__ = ["build_joint", "replay_joint", "check_faults"]

_KEYS = frozenset(
    """meta plan rules calibration validation_private validation_pad validation_sor
       test_private test_pad test_sor features training series selection identity
       ticket recognition scoring presentation timing""".split()
)


def _meta(n):
    need(type(n) is int and 1 <= n <= 3, "F14 synthetic sample size must be 1..3")
    return dict(
        schema="atsr.preflight.synthetic.joint.v1",
        mode="synthetic-Verify",
        execution=False,
        measured=False,
        formal_eligible=False,
        sample_size=n,
        run_id="fixture-01",
        version=pf.digest(
            [sha(p) for p in (__file__, checks.__file__, faults.__file__)]
        ),
    )


def _presentation_args(a, pins):
    def source(split):
        return dict(
            private=a[split + "_private"],
            pad=(a[split + "_pad"], pins[split + "_pad"]),
            sor=(a[split + "_sor"], pins[split + "_sor"]),
        )

    context = source("test")
    context["features"] = (a["features"], pins["features"])
    return (
        (
            a["rules"],
            pins["rules"],
            a["recognition"],
            pins["recognition"],
            a["scoring"],
            pins["scoring"],
        ),
        dict(context=context, validation=source("validation")),
    )


def build_joint(sample_size=1):
    """仅合成。先登记规则，再封各阶段。返回联合原件和须独立保管的摘要。"""
    meta = _meta(sample_size)
    run = meta["run_id"]
    archive, pins = {}, {}

    def save(name, pair):
        archive[name], pins[name] = pair
        return pair

    save("meta", (meta, pf.digest(meta)))
    exported = pf.plan("score")
    save("plan", (exported, pf.digest(exported)))
    save("rules", presentation.register_presentation())
    training = save(
        "training",
        train.rehearse(
            synthetic_view("train", "train"), run_id=run, stub=train.BatchRecorder()
        ),
    )
    series = save(
        "series",
        selection.seal_validation(
            synthetic_view("validate", "validation"),
            *training,
            run_id=run,
            stub=selection.ValidationStub(),
        ),
    )
    ledger = save("selection", selection.select(*series, *training, run_id=run))
    identity = save(
        "identity", selection.review(*ledger, *series, *training, run_id=run)
    )
    calibration = save(
        "calibration", pad.fit.seal_calibration(synthetic_view("calibrate", "train"))
    )

    def local(split):
        public, private, anchor = pad.prepare_pad(split, sample_size=sample_size)
        save(split + "_private", (private, anchor["manifest_pin"]))
        p = save(split + "_pad", pad.seal_pad(public, anchor, *calibration))
        s = save(split + "_sor", sor.seal_sor(*p, supplement=split == "test"))
        return p, s

    local("validation")
    p, s = local("test")
    f = save("features", features.seal_features(*s, *p))
    ticket = save(
        "ticket",
        recognition.prepare_recognition(
            *p, *s, *f, load_private=lambda: archive["test_private"]
        ),
    )
    predictions = save(
        "recognition",
        recognition.seal_recognition(
            *ticket,
            *identity,
            run_id=run,
            stub=recognition.RecognitionStub(identity[0]),
        ),
    )
    save(
        "scoring",
        scoring.score_recognition(*predictions, lambda: archive["test_private"]),
    )
    args, sources = _presentation_args(archive, pins)
    save("presentation", presentation.build_presentation(*args, **sources))
    save("timing", timing.simulate_timing(*predictions))
    need(archive.keys() == pins.keys() == _KEYS, "Incomplete joint build")
    return archive, dict(pins, root=pf.digest(pins))


def _admit(a, pins):
    need(type(a) is dict and type(pins) is dict, "F14 expected archive and pins")
    need(a.keys() == _KEYS, f"F14 missing or extra archive keys {a.keys() ^ _KEYS}")
    need(
        pins.keys() == _KEYS | {"root"}
        and all(type(x) is str for x in pins.values())
        and pf.digest({k: pins[k] for k in _KEYS}) == pins["root"],
        "F14 inconsistent external pins",
    )
    for name in sorted(_KEYS):
        need(type(a[name]) is dict, f"F14 expected a receipt for {name}")
    n = a["meta"].get("sample_size")
    need(
        pf.digest(_meta(n)) == pins["meta"] == pf.digest(a["meta"]),
        "F14 wrong joint version or purpose",
    )
    try:
        checks.receipts(a, pins)
    except (KeyError, TypeError, IndexError, AttributeError) as error:
        raise ValueError(f"F14 malformed receipt: {error}") from error
    return n


def replay_joint(archive, pins):
    """验全体签收与依赖后重建读数。缺件即停。仅 F09 复核既有符号分值与重载。"""
    a = archive
    n = _admit(a, pins)
    run = a["meta"]["run_id"]
    # F09 只接验证和训练回执，不接测试标签。复验不调用训练记录器或 F10 替身。
    identity, pin = selection.review(
        a["selection"],
        pins["selection"],
        a["series"],
        pins["series"],
        a["training"],
        pins["training"],
        run_id=run,
    )
    need(pin == pins["identity"] and identity == a["identity"], "F09 identity changed")
    # F12 内部由同一批 F03–07、F10 重新核 F11 计数、配对区间与 37 项来源。
    args, sources = _presentation_args(a, pins)
    figures = presentation.verify_presentation(
        a["presentation"], pins["presentation"], *args, **sources
    )
    clocks = timing.verify_timing(
        a["timing"], pins["timing"], a["recognition"], pins["recognition"]
    )
    counts = checks.workload(a, figures, clocks)
    return dict(
        mode="synthetic-Verify",
        execution=False,
        measured=False,
        formal_eligible=False,
        root=pins["root"],
        sample_size=n,
        verified=[f"F{i:02d}" for i in range(1, 14)],
        counts=counts,
        stops=faults.stops(),
        **checks.scope(a),
    )


def check_faults(archive, pins):
    """仅在局部副本注入故障。恢复从原封存读取，不生成新件或替换摘要。"""
    _admit(archive, pins)
    cases = faults.exercise(archive, pins)
    _admit(archive, pins)
    return dict(
        mode="synthetic-Verify",
        execution=False,
        formal_eligible=False,
        root=pins["root"],
        cases=cases,
        restored=True,
    )
