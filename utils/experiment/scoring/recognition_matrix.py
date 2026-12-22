"""从同一批已验封的合成前向结果重建表、图、区间和交接索引。"""

from utils.io import need
from .. import recognition_contract as rc
from ..inputs.build import fingerprint as fp
from ..pad_contract import checked_json
from . import (
    recognition_59a as base,
    recognition_association as association,
    recognition_chain as chain,
    recognition_comparison as cmp,
    recognition_comparison_intervals as intervals,
    recognition_states as states,
)


def baseline(result, labels):
    """表 59(a)、表 60 和图 17 共用有序片段，无扰动只读一次 Clean-Ref。"""
    cfg = rc.config()
    metrics = result["metrics"]
    predictions = {}
    for name in rc.expand(["59a"]):
        pred = [r["prediction"] for r in result["records"][name]]
        need(
            len(pred) == len(labels)
            and fp(metrics[name]) == fp(base.measures(labels, pred)),
            f"Wrong baseline metrics at {name}",
        )
        predictions[name] = pred
    table = {c: base.row(c, labels, predictions, metrics) for c in cfg["table59a"]}
    original = rc.name(rc.CLEAN, "C0", None)
    panels = {"clean": [metrics[original]], "raw": [], "full": []}
    rows = []
    for c in cfg["table59a"]:
        if c == "C0":
            continue
        for pair in table[c]["rounds"]:
            raw, full = pair["raw"], pair["full"]
            counts = states.count(
                predictions[original], predictions[raw], predictions[full], labels
            )
            need(
                counts["n"] == len(labels)
                and all(counts[k] == pair["full_minus_raw"][k] for k in ("pf", "nf")),
                f"State mismatch {c}",
            )
            rows.append(dict(condition=c, draw=pair["draw"], **counts))
            if c == "C5":
                panels["raw"].append(metrics[raw])
                panels["full"].append(metrics[full])
    result.update(
        table59a=table,
        sampling_compare=base.sampling_compare(table),
        table60=rows,
        figure17=dict(
            classes=list(rc.CLASSES),
            condition="C5",
            scale_percent=[0, 100],
            **{k: states.panel(v) for k, v in panels.items()},
        ),
    )


def figure19(result, doc, data):
    """图 19 按轮和模板建立可直接读取的报告指针及预测文件索引。"""
    cases = chain.pieces(doc["ticket"])
    (rmfm,) = [
        i
        for i, r in enumerate(result["table62"])
        if r["module"] == "RMFM" and r["condition"] == "C14"
    ]
    common = [
        "xy",
        "observed",
        "persons",
        "frames",
        "occupied",
        "features",
        "ball",
        "ball_frames",
    ]
    mask = ["pre", "post", "dependencies"]
    fill = ["fill_coordinates", "fill_post_valid", "fill_M_remain"]
    items = {}
    for panel, c, root, rounds, methods in (
        (
            "19a",
            "C2",
            "/gaps/C2",
            result["gaps"]["C2"]["rounds"],
            [rc.RAW, "Mask-Only", rc.FULL],
        ),
        (
            "19b",
            "C14",
            f"/table62/{rmfm}",
            result["table62"][rmfm]["rounds"],
            ["w/o RMFM", rc.FULL],
        ),
    ):
        refs = []
        for i, (draw, row) in enumerate(zip(rc.config()["draws"], rounds, strict=True)):
            need(draw == row["draw"], "Wrong figure 19 draw")
            for t, template in enumerate(row["templates"]):
                prefix = f"{root}/rounds/{i}/templates/{t}"
                jobs = {}
                for method in [rc.CLEAN, *methods]:
                    job = (
                        rc.name(method, c, draw)
                        if method != rc.CLEAN
                        else rc.name(rc.CLEAN, "C0", None)
                    )
                    ident = cases[job][t]
                    fields = common
                    if method not in (rc.CLEAN, rc.RAW):
                        fields = common + mask
                    if method in (rc.FULL, "w/o RMFM"):
                        fields = fields + fill
                    need(
                        set(fields) <= data[ident].keys(),
                        f"Missing {panel} source {job}/{t}",
                    )
                    jobs[job] = dict(case=ident, fields=fields)
                if panel == "19a":
                    links = {"pairs": prefix + "/pairs"}
                    for name in ("V_1", "M_1"):
                        motion = template["motion"][name]["figure19a"]
                        n = len(motion["index"])
                        need(
                            motion["last_pair"] is None
                            and len(motion["hit"]) == n
                            and all(
                                len(motion["errors"][s]) == n
                                for s in ("raw", "mask", "full")
                            )
                            and all(0 <= x[0] < 18 for x in motion["index"]),
                            "Invalid figure 19(a) scope",
                        )
                        links[name] = prefix + "/motion/" + name + "/figure19a"
                else:
                    links = {k: prefix + "/" + k for k in ("figure19b", "precision")}
                    links.update(
                        {
                            k: prefix + "/figure19b/" + k
                            for k in (
                                "candidate",
                                "groups",
                                "persons",
                                "source_frames",
                                "eligible_bits",
                                "artificial_remaining_bits",
                            )
                        }
                    )
                refs.append(dict(draw=draw, template=t, paths=links, jobs=jobs))
        items[panel] = dict(
            condition=c,
            lookup=[
                "members",
                "assignment",
                "records",
                "seal.json:cases",
                "<case>.npz",
            ],
            references=refs,
        )
    return items


def figures(doc, data, d, labels, samples, replayed, result):
    sub = rc.expand(["59a/C5", "59a/C6"])
    detail = association.evaluate(doc, data, sub, d, labels, samples, replayed)
    lookup = {(r["condition"], r["draw"]): r for r in result["table60"]}
    for row in detail["association"]:
        original = lookup[row["condition"], row["draw"]]
        need(row["codes"] == original["codes"], "Different figure 20 members")
    for group in result["table62"]:
        if group["module"] != "OFMR":
            continue
        for row in group["rounds"]:
            counts = lookup[group["condition"], row["draw"]]["counts"]
            panel = row["figure18b"]
            need(
                [sum(col) for col in zip(*panel["matrix"], strict=True)]
                == [counts["101"], counts["100"]],
                "Different figure 18(b) columns",
            )
    result.update(
        association=detail["association"],
        figure20_rule=detail["figure20_rule"],
        scores_by_case={k: v["scores"] for k, v in doc["cases"].items()},
        figure_sources={
            "17": "figure17",
            "18a": "table62[OFMR].rounds[].figure18a",
            "18b": "table62[OFMR].rounds[].figure18b",
            **figure19(result, doc, data),
            "20": "association[].figure20 + templates + records[name][index].case -> scores_by_case",
        },
    )


def match(pair, row, index):
    fields = dict(
        comparison=index,
        a=pair["a"],
        b=pair["b"],
        draw=pair["draw"],
        n=pair["n"],
        a_correct=pair["left"],
        b_correct=pair["right"],
        pf=pair["pf"],
        nf=pair["nf"],
        delta_pp=pair["pp"],
    )
    need(
        fp(fields) == fp({k: row[k] for k in fields}),
        f"Interval source differs at {pair['a']}",
    )
    # 联合区间前四列取自表 59(b)，逐轮同时核对成员顺序和两侧的来源摘要。
    if index < 4:
        refs = pair.get("references")
        need(
            type(refs) is list
            and len(refs) == pair["n"]
            and fp([pair["a"], pair["b"], pair["draw"], refs])
            == pair.get("references_sha256")
            == row.get("table59b_references_sha256"),
            f"Different table 59(b) members at {pair['a']}",
        )


def attach(result, archive):
    groups = {
        f"59b/{r['condition']}/{r['method']}": r
        for r in result["table59b"]
        if r["condition"] in ("C5", "C6")
    }
    groups.update({f"62/{r['condition']}/{r['module']}": r for r in result["table62"]})
    keys = list(intervals.scopes())
    need(list(groups) == keys, "Wrong joint interval order")
    rows = iter(archive["rounds"])
    for i, (key, summary) in enumerate(zip(keys, archive["comparisons"], strict=True)):
        need(summary["key"] == key, "Interval column mismatch")
        group = groups[key]
        for pair in group["rounds"]:
            match(pair, next(rows, {}), i)
        group["interval"] = dict(status="synthetic-Verify", **summary)
    need(next(rows, None) is None, "Extra interval rows")


def handoff(run, doc):
    settings = doc["version"]["network"]
    # 当前封存仅记录执行条件和调用。不能用生成/复评脚本的用时推算分阶段性能。
    return dict(
        stages=[
            dict(
                stage="配置与输入",
                status="synthetic-Verify",
                config_sha256=rc.CONFIG_SHA,
                admission_sha256=doc["grant"]["admission_sha256"],
                sources=["proof", "chain.json", "seal.json:ticket,version,grant"],
            ),
            dict(
                stage="验证集检查",
                status="not_run",
                reason="synthetic only",
                examples=["C1", "C2", "C5", "C6", "C14"],
            ),
            dict(
                stage="前置统计与处理",
                status="synthetic-Verify",
                sources=[
                    "c0",
                    "gaps",
                    "table62_sources",
                    "table62[].rounds[].templates",
                    "association",
                ],
            ),
            dict(
                stage="结果汇总与案例核验",
                status="synthetic-Verify",
                sources=[
                    "table59a",
                    "table59b",
                    "table60",
                    "table61",
                    "table62",
                    "figure_sources",
                    "intervals.json",
                ],
            ),
        ],
        timing=dict(
            environment=run["environment"],
            backend=settings["backend"],
            batch_size=settings["batch_size"],
            network=settings["network"],
            hardware=run["environment"]["platform"],
            warmup=None,
            synchronization=None,
            file_io=None,
            measured=False,
            repair_ms=None,
            feature_and_mask_ms=None,
            inference_ms=None,
            end_to_end_ms=None,
        ),
    )


def score(
    source,
    *,
    receipt_sha256,
    ancestor,
    ancestor_sha256,
    binding,
    out,
    replay_receipt=None,
    replay_sha256=None,
):
    run, doc, data, summary = chain.recover(
        source, receipt_sha256, ancestor, ancestor_sha256, out
    )
    expected = rc.expand(["all"])
    need(
        {fp(n) for n in expected} == doc["ticket"]["jobs"].keys()
        and run["pieces"] == 99
        and run["members"] == 132363,
        "Expected the full synthetic matrix",
    )
    sealed = source.parent / "seal.json"
    digest, grant = run["seal_sha256"], run["grant_sha256"]
    replayed = cmp.replay(sealed, doc, replay_receipt, replay_sha256, grant)
    plan, d, labels, proof, samples = cmp.join(doc, data, binding)
    need(fp(plan) == fp(expected), "Different matrix registration")
    result = cmp.evaluate(doc, data, plan, d, labels, samples, replayed)
    baseline(result, labels)
    figures(doc, data, d, labels, samples, replayed, result)
    # 保留 48 份投影入口的独立验封、逐视频重算和版本身份。
    archive = intervals.score(
        sealed,
        seal_sha256=digest,
        grant_sha256=grant,
        binding=binding,
        out=out,
        replay_receipt=replay_receipt,
        replay_sha256=replay_sha256,
    )
    need(
        archive["predictions"] == 48
        and archive["replicates_checked"] == 120000
        and archive["forward_calls"] == 0,
        "Incomplete interval reconstruction",
    )
    attach(result, checked_json(out / "intervals.json", archive["report_sha256"]))
    result.update(
        table61=rc.config()["table61"],
        table64=handoff(run, doc),
        chain_sha256=summary["chain_sha256"],
        intervals_sha256=archive["report_sha256"],
        binding_sha256=doc["grant"]["binding_sha256"],
    )
    receipt = cmp.publish(
        out,
        digest,
        grant,
        proof,
        plan,
        labels,
        result,
        replay_sha256,
        extra=(
            "recognition_chain",
            "recognition_matrix",
            "recognition_association",
            "sor_quality",
            "recognition_comparison_intervals",
            "recognition_intervals",
        ),
    )
    return dict(**summary, **receipt, intervals=archive)
