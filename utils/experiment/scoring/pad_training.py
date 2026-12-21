"""完整验封后只读训练 C0 的判定，不运行标定或检测。"""

from uuid import uuid4

import numpy as np

from utils.io import need, save, sha

from ..inputs.acceptance import compare
from ..inputs.build import fingerprint
from ..pad_contract import arrays, attempt, checked_json
from ..predict.pad_training import parameters, unseal
from .detection import aggregate_detection_metrics, detection_metrics


def score(run, rescore):
    run = run.absolute()
    need(
        run.is_dir()
        and run.resolve() == run
        and run.parent.name == "calibration"
        and run.parents[2].name == "Verify",
        "Expected a training run",
    )
    base = run.parents[1]
    dest = base / "scores" / run.name
    dest.mkdir(parents=True, exist_ok=True)
    with attempt(dest, "atsr-score") as record:
        record.update(rescore=rescore, implementation=sha(__file__))
        doc, ref, out, all_rates = evaluate(run, record)
        path = dest / (uuid4().hex + ".json")
        save(
            path,
            dict(
                record,
                ok=True,
                actual=len(out),
                members=out,
                metrics={k: all_rates[k] for k in ("cov", "uar")},
                alarm_rate=ref["rate"],
                threshold=ref["threshold"],
                scope_version=doc["parameters"]["G"],
            ),
        )
        return path


def evaluate(run, record, paired=None):
    base = run.parents[1]
    doc, rows = unseal(run, record)
    parameters(run, doc, "G")
    if paired is not None:
        compare("training calibration", record["seal"], paired["calibration"])
        compare("training scope", doc["scope"], paired["scope"])
        parameters(run, doc, "J")
    profile = doc["contract"]["profile"]
    target = profile["global_alpha"].index(profile["joint_alpha"])
    ref = doc["global"][target]
    alarms = arrays(run / "decisions/G.npz", doc["decisions"]["G"])[f"g{target}"]
    joint = None
    if paired is not None:
        joint = arrays(run / "decisions/J.npz", doc["decisions"]["J"])["j"]
        compare("joint dimensions", joint.shape, alarms.shape)
        compare("J counts", joint.sum(0).tolist(), [r["alarms"] for r in doc["joints"]])
    # 所有分数与判定先验封，再关联原视频、帧、槽位。C0 无人工缺失或偏移。
    reg = checked_json(base / "prepared.json", doc["preparation_sha256"])
    compare("public", reg["public"], doc["public_sha256"])
    private = checked_json(base / "private.json", reg["private"])
    compare("training scope", private["config"]["scope"], doc["scope"])
    compare("training purpose", private["config"]["purpose"], "calibration")
    out = []
    start = 0
    for pred, m in zip(rows, private["members"], strict=True):
        record["current"] = token = pred["token"]
        compare("member", m["token"], token)
        compare(
            "training identity",
            fingerprint({k: v for k, v in m.items() if k != "token"}),
            token,
        )
        need(
            m["split"] == "train"
            and m["condition"] == "C0"
            and m["draw"] is None
            and m["seed"] is None,
            "Non-training or perturbed member",
        )
        data = arrays(run / (token + ".npz"), pred["sha256"])
        compare("token", data["token"].item(), token)
        compare("input", data["restricted_id"].item(), m["restricted_id"])
        compare("source frames", data["source_frames"].tolist(), m["frames"])
        compare("original slots", data["persons"].tolist(), m["persons"])
        compare("joints", data["joints"].tolist(), list(range(len(profile["joints"]))))
        n = data["can"].size // len(profile["joints"])
        marked = alarms[start : start + n].reshape(data["can"].shape)
        if doc["scope"] == "registered-Verify":
            need(np.array_equal(marked, data["alarm"]), "Frozen G alarm mismatch")
        observed = data["observed"]
        empty = np.zeros_like(observed)
        args = dict(
            frames=data["frames"],
            detection_domain=data["detection_domain"],
            can=data["can"],
            reference_observed=observed,
            missing=empty,
            offset=empty,
        )
        metrics = detection_metrics(**args, alarm=marked)
        if joint is None:
            out.append(dict(token=token, sample=m["sample"], metrics=metrics))
        else:
            j = joint[start : start + n].reshape(marked.shape)
            out.append(
                dict(
                    token=token,
                    sample=m["sample"],
                    video=m["video"],
                    metrics={"G": metrics, "J": detection_metrics(**args, alarm=j)},
                )
            )
        start += n
    need(start == len(alarms), "Extra calibration decisions")
    all_rates = aggregate_detection_metrics(
        x["metrics"] if joint is None else x["metrics"]["G"] for x in out
    )
    compare("eligible", all_rates["cov"]["numerator"], ref["included"])
    compare("alarms", all_rates["uar"]["numerator"], ref["alarms"])
    record.pop("current")
    return doc, ref, out, all_rates
