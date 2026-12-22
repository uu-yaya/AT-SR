"""V14。只按比较联合键取验封预测，标签来自同一张受控登记。"""

from io import BytesIO
from statistics import fmean

import numpy as np
import yaml

from utils.io import bits, need
from .. import recognition_contract as rc
from ..inputs.build import fingerprint as fp
from ..mpgcn_verify import version
from ..pad_contract import ROOT, checked_bytes, checked_json
from . import (
    recognition_59a,
    recognition_59b,
    recognition_62,
    recognition_ablation,
    recognition_bootstrap as boot,
    recognition_comparison as cmp,
    recognition_intervals as ci,
)


def scopes():
    """从两张源表恢复顺序，与抽样器的列定义按条件和方法共同核对。"""
    cfg = rc.config()
    order = [(c, m) for c, m in cfg["table59b"] if c in ("C5", "C6")]
    keys = [f"59b/{c}/{m}" for c, m in order]
    for name in recognition_62.groups(None):
        c, module = name.split("/")
        keys.append("62/" + name)
        order.append((c, "w/o " + module))
    need(
        order == rc.comparisons(cfg) and len(set(keys)) == 12,
        "Different comparison order",
    )
    rows = {k: rc.expand([k]) for k in keys}
    need(
        set().union(*rows.values()) == rc.expand(["intervals"]).keys(),
        "Different interval jobs",
    )
    return rows


def registered_sample(videos):
    cfg, indices, counts = boot.sample(videos)
    expected = yaml.safe_load(checked_bytes(ROOT / boot.CONFIG, boot.SHA))
    need(fp(cfg) == fp(expected), "Different sampling registration")
    boot.check(indices, counts, videos, rc.config()["video_sizes"])
    n = expected["videos"]
    replay = np.random.Generator(np.random.PCG64(expected["seed"])).integers(
        n, size=(expected["draws"], n), dtype=np.int64
    )
    need(np.array_equal(indices, replay), "Different registered video indices")
    return cfg, indices, counts


def recover(doc, data, plan, replayed):
    """从已验封张量取类别。相同原始成员跨轮复用，按各自任务查模板。"""
    ticket = doc["ticket"]
    tokens = ticket["members"]
    need(tuple(tokens) == rc.tokens(), "Different public roster")
    sources = recognition_62.references(doc, plan)
    sources["assignment"] = ticket["assignment"]
    predictions = {}
    for name, task in plan.items():
        ref = sources["pieces"][name]
        job = ticket["jobs"][fp(name)]
        ids = ref["templates"]
        # 同类预测也可能引用了另一模板，类别一致不足以证明配对正确。
        need(
            ref["job"] == fp(name)
            and ref["source"] == job["source"]
            and task["method"] == job["method"]
            and ids
            == [fp([task["method"], sid, job["basis"]]) for sid in job["inputs"]]
            and ref["calls"] == [doc["cases"][k]["call"] for k in ids],
            f"Different registered templates at {name}",
        )
        classes = [int(data[k]["logits"].argmax()) for k in ids]
        need(
            fp(classes) == fp([doc["cases"][k]["prediction"] for k in ids]),
            f"Different sealed classes for {name}",
        )
        predictions[name] = {
            t: classes[i] for t, i in zip(tokens, ticket["assignment"], strict=True)
        }
        if task["method"].startswith("w/o "):
            full = rc.name(rc.FULL, task["condition"], task["draw"])
            for x, y in zip(ids, sources["pieces"][full]["templates"], strict=True):
                recognition_ablation.review(data[x], data[y], replayed)
    return sources, predictions


def pair_references(row, start, items, sources, labels, left, right):
    """原表的片段引用另算同口径摘要，增补字段不改变上游的核对依据。"""
    a, b = row["a"], row["b"]
    original = []
    for i, (ref, token, member) in enumerate(
        zip(items, rc.tokens(), rc.roster(), strict=True)
    ):
        expected = dict(
            comparison=row["comparison"],
            draw=row["draw"],
            token=token,
            member=member,
            a=a,
            b=b,
            a_correct=left[i] == labels[i],
            b_correct=right[i] == labels[i],
        )
        need(fp(ref) == fp(expected), f"Different member at {a} / {b} index {i}")
        slot = sources["assignment"][i]
        record = dict(
            index=i,
            token=token,
            key=member,
            a_case=sources["pieces"][a]["templates"][slot],
            b_case=sources["pieces"][b]["templates"][slot],
            a_correct=ref["a_correct"],
            b_correct=ref["b_correct"],
        )
        original.append(record)
        ref.update(
            record,
            comparison_key=row["key"],
            label=labels[i],
            a_prediction=left[i],
            b_prediction=right[i],
        )
    row.update(
        reference_start=start,
        references_sha256=fp(items),
        table59b_references_sha256=fp([a, b, row["draw"], original]),
    )


def confirm(report, arrays, refs, sources, predictions, truth):
    """按表键、轮、视频逐项复核，保留双侧原始类别和实际调用索引。"""
    cfg = rc.config()
    joint = list(scopes())
    order = rc.comparisons(cfg)
    draws = cfg["draws"]
    tokens, keys = rc.tokens(), rc.roster()
    labels = [truth[t] for t in tokens]
    n = len(tokens)
    expected_jobs = rc.expand(["intervals"])
    need(
        predictions.keys() == sources["pieces"].keys() == expected_jobs.keys()
        and tuple(truth) == tokens,
        "Different interval members or predictions",
    )
    for k, item in sources["pieces"].items():
        need(tuple(predictions[k]) == tokens, f"Different ordered members at {k}")
        values = list(predictions[k].values())
        item.update(
            metrics=recognition_59a.measures(labels, values),
            predictions_sha256=fp(values),
        )
    need(
        report["comparison_order"] == order
        and report["draw_order"] == draws
        and len(report["comparisons"]) == len(joint)
        and len(report["rounds"]) == len(joint) * len(draws)
        and len(refs) == 4 * len(draws) * n,
        "Wrong comparison order or coverage",
    )
    for j, (c, method) in enumerate(order):
        summary = report["comparisons"][j]
        need(
            (summary["comparison"], summary["condition"], summary["a"], summary["b"])
            == (j, c, method, rc.FULL),
            f"Wrong summary at {joint[j]}",
        )
        summary["key"] = joint[j]
        deltas = []
        for d, draw in enumerate(draws):
            row = report["rounds"][j * len(draws) + d]
            a, b = rc.name(method, c, draw), rc.name(rc.FULL, c, draw)
            left, right = ([predictions[k][t] for t in tokens] for k in (a, b))
            check = recognition_59b.round_pair(
                a, b, draw, labels, left, right, tokens, keys
            )
            expected = dict(
                comparison=j,
                draw=draw,
                a=a,
                b=b,
                n=n,
                a_correct=check["left"],
                b_correct=check["right"],
                pf=check["pf"],
                nf=check["nf"],
                a_mca=check["a_mca"],
                b_mca=check["b_mca"],
                delta_pp=check["pp"],
            )
            need(
                fp({k: row[k] for k in expected}) == fp(expected),
                f"Different pair at {a} / {b}",
            )
            for v, video in enumerate(check["videos"]):
                need(
                    (video["video"], video["n"], video["left"], video["right"])
                    == (
                        arrays["columns"][v],
                        arrays["video_size"][v],
                        arrays["a_correct"][v, j, d],
                        arrays["b_correct"][v, j, d],
                    ),
                    f"Different video counts at {a} / {b} video {video['video']}",
                )
            row.update(
                key=joint[j],
                videos=check["videos"],
                mpca_pp=check["mpca_pp"],
                changed=check["changed"],
                wrong_to_wrong=check["wrong_to_wrong"],
            )
            deltas.append(check["mpca_pp"])
            if j >= 4:
                continue
            start = (j * len(draws) + d) * n
            pair_references(
                row, start, refs[start : start + n], sources, labels, left, right
            )
        summary["mpca_pp"] = None if None in deltas else fmean(deltas)
    report.update(
        comparison_keys=joint,
        sources=sources,
        table62a=dict(summary=report["comparisons"][4:], rounds=report["rounds"][12:]),
    )


def compare(path, pin, report, arrays, refs):
    """从原受控回执取得摘要。旧件只读，与重新验封得到的内容逐项比较。"""
    previous = checked_json(path.absolute(), pin)
    table = previous["table59b"]
    need(
        table["pairs"] == "table59b-pairs.json"
        and previous["arrays"] == "replicates.npz",
        "Unexpected interval archive paths",
    )
    old_refs = checked_json(
        path.absolute().with_name(table.pop("pairs")), table.pop("pairs_sha256")
    )
    need(fp(old_refs) == fp(refs), "Different paired references")
    raw = checked_bytes(
        path.absolute().with_name(previous.pop("arrays")), previous.pop("arrays_sha256")
    )
    with np.load(BytesIO(raw), allow_pickle=False) as archive:
        need(sorted(archive.files) == sorted(arrays), "Different replicate fields")
        for k, expected in arrays.items():
            saved = archive[k]
            need(
                saved.dtype == expected.dtype
                and np.array_equal(saved, expected)
                and previous["array_sha256"][k] == bits(expected),
                f"Different interval array {k}",
            )
    need(
        previous.pop("array_sha256").keys() == arrays.keys(),
        "Different array registration",
    )
    need(previous.keys() == report.keys(), "Different report fields")
    for k, v in report.items():
        need(fp(previous[k]) == fp(v), f"Different interval report {k}")


def score(
    source,
    *,
    seal_sha256,
    grant_sha256,
    binding,
    out,
    compare_intervals=None,
    intervals_sha256=None,
    replay_receipt=None,
    replay_sha256=None,
):
    need(
        (compare_intervals is None) == (intervals_sha256 is None),
        "Missing independent interval reference",
    )
    groups = scopes()
    doc, data = cmp.verify(
        source,
        seal_sha256,
        grant_sha256,
        scopes=groups,
        out=out,
        joint_intervals=True,
    )
    replayed = cmp.replay(source, doc, replay_receipt, replay_sha256, grant_sha256)
    plan = rc.expand(["intervals"])
    sources, predictions = recover(doc, data, plan, replayed)
    declared, private = cmp.registered_binding(doc, binding)
    need(plan.keys() <= declared.keys(), "Wrong binding scope")
    labels = cmp.keyed_labels(private, doc["ticket"])
    truth = dict(zip(rc.tokens(), labels, strict=True))
    report, arrays, refs = ci.calculate(predictions, truth, sample=registered_sample)
    confirm(report, arrays, refs, sources, predictions, truth)
    pins = dict(
        seal_sha256=seal_sha256,
        grant_sha256=grant_sha256,
        binding_sha256=doc["grant"]["binding_sha256"],
        replay_sha256=replay_sha256,
    )
    report.update(
        **pins,
        classes=list(rc.CLASSES),
        config_sha256=rc.CONFIG_SHA,
        schema="atsr.recognition.synthetic.comparison.intervals.v1",
    )
    report["version"]["files"].update(
        version(
            "utils/experiment/recognition_contract.py",
            "utils/experiment/recognition_evidence.py",
            "utils/experiment/recognition_comparison.py",
            *(
                f"utils/experiment/scoring/recognition_{name}.py"
                for name in (
                    "59a",
                    "59b",
                    "62",
                    "ablation",
                    "comparison",
                    "comparison_intervals",
                    "paths",
                )
            ),
        )["files"]
    )
    if compare_intervals is not None:
        compare(compare_intervals, intervals_sha256, report, arrays, refs)
    return ci.publish(
        out, report, arrays, refs, **pins, compared_sha256=intervals_sha256
    )
