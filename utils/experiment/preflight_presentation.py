"""F12。试验前固定图表登记，按受控的 F03–F11 合成凭据重建 37 项读数和来源。"""

from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path

from utils.io import need, sha, read
from . import preflight_pad as pad, preflight_sor as sor, preflight_features as features
from . import preflight_recognition as recognition, preflight_scoring as scoring
from . import (
    preflight_presentation_local as local,
    preflight_presentation_items as items,
)
from . import presentation_catalog as base, presentation_extensions as extensions
from .preflight import digest
from .preflight_pad_score import _members, snapshot_private
from .preflight_scoring_tables import CLEAN, RAW, FULL, config


def _layout():
    # 一条登记对应一个实际母集。混合来源分别列出，图 19 同时读 P4 与 P6。
    layout = {}

    def windows(names, conditions, split="test"):
        for uid in names.split():
            layout.setdefault(uid, {})[split] = [f"C{i}" for i in conditions]

    windows("joint-sampling", [4, 13])
    windows("detection-transitions detection-examples", [0, 1, 2, 4, 5, 6])
    windows("pad-ablation threshold-policies", [0, 3, 4, 5, 6])
    windows("threshold-transfer", [0, 4])
    windows("threshold-transfer", [0, 3, 4], "validation")
    windows("amplitude-endpoints", [8, 9, 3, 10, 11, 12, 4, 5, 6])
    windows("endpoint-detection", [4, 5, 6])
    windows("interpolation-errors interpolation-examples offset-states", [5, 6])
    windows("candidate-density selection-quality", range(3, 8))
    windows("candidate-evidence writeback-effect equal-budget", [0, 3, 4, 5, 6, 7])
    windows("added-evidence no-evidence", [0, 4, 5, 6])
    windows("gate-thresholds gate-sweep", [0, 3, 4, 5], "validation")
    windows("fill-overall fill-modified", [1, 2, 5, 6, 7])
    windows("offset-endpoints", [5, 6, 7])
    windows("remaining-points dependent-components", [0, 2, 6, 14])
    windows("residual-error", [2, 6, 14])
    windows("endpoint-predictions", [5, 6])
    windows("missing-examples", [2, 14])
    for uid in ("residual-error", "missing-examples"):
        layout[uid]["reference"] = ["C0"]
    for uid in ("motion-tail", "weight-stability"):
        layout[uid] = dict(training="artificial-shards")
    layout["joint-sampling"]["training"] = "F03-B2"
    layout["threshold-transfer"]["training"] = "F04-G"
    cfg = config()
    pairs = cfg["table59b"]
    modules = cfg["table61"]
    matrix = recognition.matrix()["all"]

    def pieces(uid, targets, clean=False):
        names = {k for k, (m, c, _) in matrix.items() if (m, c) in targets}
        need(
            {matrix[k][:2] for k in names} == targets,
            "Unknown presentation method or condition",
        )
        if clean:
            names.add(CLEAN)
        layout.setdefault(uid, {})["pieces"] = sorted(names)

    main = {(m, c) for c in cfg["table59a"] if c != "C0" for m in (RAW, FULL)}
    pieces("recognition-main", main | {(FULL, "C0")}, True)
    pieces("prediction-states", main, True)
    controls = {(m, c) for c, k in pairs for m in (FULL, k)}
    pieces(
        "recognition-controls",
        controls | {(RAW, "C1"), (RAW, "C2"), ("Naive-Rep", "C0"), (FULL, "C0")},
        True,
    )
    ablated = {
        (m, c) for k, cs in modules.items() for c in cs for m in (FULL, "w/o " + k)
    }
    for uid in ("recognition-ablation", "module-scope"):
        pieces(uid, ablated)
    pieces("confusion-c5", {(RAW, "C5"), (FULL, "C5")}, True)
    for uid, methods in (
        ("endpoint-predictions", (RAW, FULL, "w/o OFMR")),
        ("repair-predictions", (RAW, FULL)),
    ):
        pieces(uid, {(m, c) for m in methods for c in ("C5", "C6")}, True)
    pieces(
        "missing-examples",
        {(m, "C2") for m in (RAW, "Mask-Only", FULL)}
        | {(FULL, "C14"), ("w/o RMFM", "C14")},
        True,
    )
    return layout


def _inventory(entries):
    groups = dict(Counter(r["group"] for r in entries.values()))
    kinds = dict(Counter(r["kind"] for r in entries.values()))
    need(
        groups == dict(A=3, B=4, C=7, D=12, E=4, F=7) and kinds == {"图": 17, "表": 20},
        "Incomplete P7 registry",
    )
    return dict(groups=groups, kinds=kinds, sha256=digest(entries))


def register_presentation():
    """取得独立的合成预登记与摘要，不读取任何待选样本或结果。"""
    entries = base.catalog()
    layout = _layout()
    need(entries.keys() == layout.keys(), "Missing registered scope")
    code = [
        Path(__file__),
        Path(local.__file__),
        Path(items.__file__),
        Path(__file__).with_name("preflight_presentation_overlap.py"),
        Path(base.__file__),
        Path(extensions.__file__),
        Path(local.weight_evidence.__file__),
    ]
    rules = dict(
        mode="synthetic-Verify",
        formal_eligible=False,
        version=digest([sha(p) for p in code]),
        catalog=entries,
        extension_pin=digest(
            read(pad.ROOT / "experiments/examples/presentation-c5-flips.json")
        ),
        inventory=_inventory(entries),
        scope=layout,
        draws=[1, 2, 3],
        exclusion=dict(
            geometry="only materialized cases",
            denominator="keep undefined values and report counts",
            empty="report mother set and omit case",
            damage="stop before selection",
        ),
        ties=["draw", "video", "anchor", "slot", "joint", "window_frame"],
        policies=dict(
            detection=dict(
                first="earliest nonempty batch, largest group",
                groups={k: list(v) for k, v in local.GROUPS.items()},
                reasons=["window", "scale", "scores"],
                metric="median distance to threshold",
                last_tie="condition",
            ),
            interpolation=dict(
                C5="endpoint", C6="fallback", metric="first draw, signed median delta"
            ),
            density=dict(
                priority=["C5", "C3", "C4", "C6", "C7"],
                metric="first eligible draw per class, median gain",
            ),
            C2=dict(
                length=5,
                start=[1, 13],
                boundaries=["enter", "leave"],
                required=["V_1/x", "M_1/x"],
            ),
            C14=dict(
                max_groups=3,
                priority=["J_relative", "V_1", "M_1"],
                component_order=["node", "frame", "channel"],
            ),
            repair=dict(
                states=deepcopy(items.CODES),
                conditions=["C5", "C6"],
                order="shared condition before separate matches",
                clip="first eligible draw, nearest signed median delta < 0",
                point="accepted, moved and beneficial, nearest median gain",
            ),
            eps=1e-6,
        ),
        style=dict(
            width_mm=147,
            colors=["#185A8D", "#C45636"],
            confusion_pct=[0, 100],
            density_grid=[0.25, 0.125],
            density_target=[44, 26],
            threshold_axis="linear",
            motion="same scale and orientation",
            precision="unrounded",
        ),
    )
    return rules, digest(rules)


def _admit(rules, pin):
    registered, expected = register_presentation()
    need(
        type(pin) is str and digest(rules) == pin == expected,
        "Unregistered presentation rules or scope",
    )
    return registered


def _source(context, split):
    p, k = context["pad"]
    s, h = context["sor"]
    req = sor.verify_sor(s, h, p, k)
    need(req["split"] == split, "Wrong presentation split")
    private = snapshot_private(context["private"])
    roster = defaultdict(list)
    for rec, row, truth in _members(p, req, private):
        roster[row["condition"], row["draw"]].append((rec, row, truth))
    windows = []
    for (c, d), batch in roster.items():
        need(len(batch) == req["sample_size"], "Missing presentation window")
        windows.append(
            dict(
                condition=c,
                draw=d,
                split=split,
                members=[
                    dict(
                        token=row["token"],
                        member=row["source_id"],
                        video=row["video"],
                        anchor=row["anchor"],
                    )
                    for _, row, _ in batch
                ],
            )
        )
    score5 = pad.score_pad(
        p, k, lambda: private, load_calibration=lambda: p["calibration_receipt"]
    )
    score6 = sor.score_sor(s, h, p, k, lambda: private)
    return private, roster, windows, score5, score6


def _collect(rules, R, K, report11, pin11, context, validation):
    need(
        type(context) is dict
        and {"private", "pad", "sor", "features"} <= context.keys()
        and type(validation) is dict
        and set(validation) == {"private", "pad", "sor"},
        "Missing F12 source",
    )
    doc = recognition.verify_recognition(R, K)
    need(
        all(context[key][1] == doc[key + "_pin"] for key in ("pad", "sor"))
        and context["features"][1] == doc["feature_pin"],
        "Different F10 artifacts",
    )
    f, feature_pin = context["features"]
    need(
        f["pad_pin"] == doc["pad_pin"]
        and f["sor_pin"] == doc["sor_pin"]
        and f["manifest_pin"] == doc["manifest_pin"]
        and report11.get("scope") == "all",
        "Different F07 or F11 scope",
    )
    p = context["pad"][0]
    vp = validation["pad"][0]
    need(
        p["calibration_pin"] == vp["calibration_pin"]
        and p["source"]["manifest_pin"] == doc["manifest_pin"],
        "Different shared calibration or F03 source",
    )
    private, roster, tw, t5, t6 = _source(context, "test")
    _, _, vw, v5, v6 = _source(validation, "validation")
    r7 = features.score_features(f, feature_pin, lambda: private)
    r11 = scoring.verify_scoring(report11, pin11, R, K, load_private=lambda: private)
    from .preflight_presentation_overlap import crosscheck

    items.check_references(rules["scope"], r11)
    overlap = crosscheck(f, r7, doc, r11, private)
    data = local.sampling(private["manifest"], roster)
    data.update(local.detection(p, t5, vp, v5, roster))
    data.update(items.repair_tables(t6, v6, roster, context["sor"][0]))
    data.update(items.feature_tables(r7, overlap))
    data.update(items.recognition_tables(doc, r11, overlap))
    need(data.keys() == rules["catalog"].keys(), "Source coverage differs from P7")
    provenance = dict(
        F03=doc["manifest_pin"],
        F04=p["calibration_pin"],
        F05=doc["pad_pin"],
        F06=doc["sor_pin"],
        F07=feature_pin,
        F10=K,
        F11=pin11,
        validation=dict(
            F03=vp["source"]["manifest_pin"],
            F05=validation["pad"][1],
            F06=validation["sor"][1],
        ),
    )
    registry = {}
    for key, piece in doc["pieces"].items():
        registry[key] = dict(
            condition=piece["condition"],
            draw=piece["draw"],
            method=piece["method"],
            input_id=piece["input_id"],
            members_sha256=piece["members_sha256"],
            inputs_sha256=digest(piece["inputs"]),
            piece_pin=R["pins"][key],
            tokens=[x["token"] for x in piece["cases"]],
        )
    records = {}
    for uid, entry in rules["catalog"].items():
        spec = rules["scope"][uid]
        refs = [w for w in tw + vw if w["condition"] in spec.get(w["split"], [])]
        pieces = spec.get("pieces", [])
        for split in ("test", "validation"):
            expected = {
                (c, d)
                for c in spec.get(split, [])
                for d in ([None] if c == "C0" else rules["draws"])
            }
            actual = [(w["condition"], w["draw"]) for w in refs if w["split"] == split]
            need(
                set(actual) == expected and len(actual) == len(expected),
                f"Different {uid} source rounds",
            )
        need((refs or pieces or "training" in spec) and data[uid], "Empty item source")
        records[uid] = dict(
            kind=entry["kind"],
            locator=entry["locator"],
            rule_pin=digest([entry, spec]),
            sources=dict(
                windows=refs,
                references=[
                    w for w in tw if w["condition"] in spec.get("reference", [])
                ],
                pieces=pieces,
                training=spec.get("training"),
            ),
            values=data[uid],
            value_pin=digest(data[uid]),
        )
    return dict(
        items=records,
        provenance=provenance,
        pieces=registry,
        members=doc["members"],
        sample_size=doc["sample_size"],
        validation_size=vp["source"]["sample_size"],
    )


def build_presentation(rules, rules_pin, R, K, report11, pin11, *, context, validation):
    """从同批合成源重建全部读数。先核完整登记，禁止按结果替换失效来源。"""
    registered = _admit(rules, rules_pin)
    content = _collect(registered, R, K, report11, pin11, context, validation)
    result = dict(
        mode="synthetic-Verify",
        formal_eligible=False,
        rendered=False,
        measured=False,
        rules_pin=rules_pin,
        inventory=registered["inventory"],
        **content,
    )
    return result, digest(result)


def verify_presentation(
    report, pin, rules, rules_pin, R, K, report11, pin11, *, context, validation
):
    """回到每份已封源离线重建。比较有序身份、案例与全精度数值，不进行前向或绘制。"""
    need(type(pin) is str and digest(report) == pin, "Damaged presentation evidence")
    rebuilt, check = build_presentation(
        rules, rules_pin, R, K, report11, pin11, context=context, validation=validation
    )
    need(check == pin, "Different presentation records, sources or denominators")
    return rebuilt


def preview_change(
    report, pin, rules, rules_pin, change, *, item=None, token=None, extension=None
):
    """按既有签收记录预览影响。只识别已登记变更，不代替验封或审批。"""
    registered = _admit(rules, rules_pin)
    need(
        digest(report) == pin and report["rules_pin"] == rules_pin,
        "Unverified presentation sources",
    )
    entries = report["items"]
    out = dict(change=change, formal_eligible=False, automatic_recompute=False)
    need(
        (item is not None) == (change == "color")
        and (token is not None) == (change == "input")
        and (extension is not None) == (change == "addition"),
        "Unexpected or missing change request",
    )
    if change == "color":
        need(item in entries, "Unknown display")
        out.update(
            stage="render_only",
            affected=[item],
            reuse_value_pin=entries[item]["value_pin"],
        )
    elif change == "input":
        touched = []
        for uid, row in entries.items():
            refs = row["sources"]
            windows = refs["windows"] + refs["references"]
            if any(token == m["token"] for w in windows for m in w["members"]) or any(
                token in report["pieces"][p]["tokens"] for p in refs["pieces"]
            ):
                touched.append(uid)
        need(touched, "Unknown changed input")
        out.update(
            stage="recheck_input",
            affected=sorted(touched),
            token=token,
            freeze_reusable=False,
        )
    elif change in ("denominator", "addition"):
        target = extensions.BASE
        rows = [
            r for r in entries[target]["values"]["table60"] if r["condition"] == "C5"
        ]
        values = [
            dict(
                draw=r["draw"],
                pf=r["pf"],
                nf=r["nf"],
                denominator=r["n"],
                net_pp=100 * (r["pf"] - r["nf"]) / r["n"],
            )
            for r in rows
        ]
        need([v["draw"] for v in values] == [1, 2, 3], "Missing C5 flip population")
        out.update(source=target, original=values, freeze_reusable=False)
        if change == "denominator":
            out.update(
                stage="recompute_from_decisions",
                affected=[target],
                requires_registration=True,
            )
        else:
            proposed, metadata = extensions.release(extension)
            need(
                digest(extension) == registered["extension_pin"]
                and set(proposed) - entries.keys() == {extensions.FLIPS},
                "Unregistered figure extension",
            )
            out.update(
                stage="new_derived_display",
                affected=[extensions.FLIPS],
                registration=metadata,
            )
    else:
        raise ValueError("Unregistered change")
    return out
