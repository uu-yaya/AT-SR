"""仅消费表 60 签收和有序片段明细，不再访问 P6 归档。"""

import json
import math
from pathlib import Path
import numpy as np

from utils.io import need, save, sha
from .. import recognition_contract as rc
from ..inputs.build import fingerprint as fp
from ..pad_contract import ROOT, checked_bytes, key
from ..presentation_catalog import catalog
from ..presentation_extensions import BASE, CONDITIONS, FLIPS, validate_flip
from . import presentation_archive as archive
from . import presentation_states as states
from .presentation_archive import document

DRAWS = [1, 2, 3]


def exact(record, expected, context):
    for name, value in expected.items():
        need(name in record and fp(record[name]) == fp(value), f"{context}.{name} 缺失或不符")


def read_table(receipt, digest):
    run = document(receipt, digest)
    exact(
        run,
        dict(
            schema="atsr.presentation.verify.v1",
            entry="--verify-presentation",
            ok=True,
            mode="Verify",
            scope="synthetic",
            formal=False,
            formal_eligible=False,
            index="index.json",
            blocked=[],
        ),
        "表 60 签收",
    )
    need(BASE in run["exported"], "签收未覆盖表 60")
    root = Path(receipt).parent
    index = document(root / "index.json", run["index_sha256"])
    exact(
        index,
        dict(
            schema="atsr.presentation.index.v1",
            mode="synthetic-Verify",
            formal_eligible=False,
            complete=True,
            query=run["request"]["query"],
        ),
        "索引",
    )
    rows = [r for r in index["items"] if r["id"] == BASE]
    need(len(rows) == 1, "索引缺少或重复表 60")
    row = rows[0]
    exact(row, dict(catalog()[BASE], status="checked"), BASE)
    module = "scoring/presentation_states"
    need(
        row["code"][module] == run["code"][module] == sha(states.__file__),
        "表 60 状态计算代码版本不一致",
    )
    result = row["result"]
    detail = f"{BASE}/detail.json"
    pin = result["files"][detail]
    data = document(root / detail, pin)
    exact(data, dict(source=result["source"]), BASE)
    source = data["source"]
    entry = source["entry"]
    need(entry in archive.SCHEMA, "表 60 来源不是合成识别归档")
    profile = json.loads(
        checked_bytes(ROOT / "config/volleyball/recognition-59a.json", archive.PROFILE_SHA)
    )
    exact(
        source,
        dict(
            receipt_sha256=key(run["request"]["receipt_sha256"]),
            profile_sha256=archive.PROFILE_SHA,
            config_sha256=rc.CONFIG_SHA,
            protocol=profile,
        ),
        "表 60 来源",
    )
    exact(source["grant"], dict(schema=archive.SCHEMA[entry]), "授权")
    for obj, names in (
        (source, ("report_sha256", "seal_sha256", "proof_sha256")),
        (source["grant"], ("ticket_sha256", "binding_sha256", "admission_sha256")),
        (source["model"], ("parameters", "buffers")),
    ):
        for name in names:
            key(obj[name])
    if entry == archive.MATRIX:
        key(source["chain_sha256"])
    version = source["version"]
    network = version["network"].copy()
    exact(network.pop("backend"), dict(device="cpu", dtype="float32", threads=1), "预测后端")
    need(fp(dict(version, network=network)) == archive.PREDICTORS[entry], "预测版本不符")
    need(fp(source["scoring"]) in archive.SCORERS[entry], "评分版本不符")
    rows = verify_members(data, len(profile["templates"]))
    return (
        dict(
            receipt_sha256=digest,
            index_sha256=run["index_sha256"],
            detail_sha256=pin,
            upstream=source,
        ),
        data,
        rows,
    )


def flips(item):
    """PF 和 NF 均保存片段序号，不用净差反推人数。"""
    codes = item["codes"]
    need(len(codes) == item["n"] > 0 and set(codes) <= set(states.CODES), "片段编码或分母错误")
    pos = [i for i, code in enumerate(codes) if code in ("101", "001")]
    neg = [i for i, code in enumerate(codes) if code in ("110", "010")]
    net = len(pos) - len(neg)
    return dict(
        condition=item["condition"],
        draw=item["draw"],
        n=len(codes),
        codes=codes,
        pf=len(pos),
        nf=len(neg),
        pf_indices=pos,
        nf_indices=neg,
        net=net,
        pp=100 * net / len(codes),
    )


def verify_members(data, templates):
    members = rc.tokens()
    exact(
        data,
        dict(
            schema="atsr.presentation.prediction-states.v1",
            mode="synthetic-Verify",
            formal_eligible=False,
            split=rc.SPLIT,
            unit="clip",
            conditions=CONDITIONS,
            draws=DRAWS,
            members=members,
            roster=rc.roster(),
            classes=rc.CLASSES,
            code_order=states.CODES,
            assignment=[i % templates for i in range(len(members))],
            excluded=[],
        ),
        BASE,
    )
    need(data.get("formal", False) is False, "表 60 来源混入正式结果")
    labels = data["labels"]
    need(
        len(labels) == len(members)
        and all(type(y) is int and 0 <= y < len(rc.CLASSES) for y in labels),
        "表 60 标签缺失或类别错误",
    )
    pred, pieces, cases = {}, data["pieces"], data["cases"]
    plan = rc.expand(["60"])
    need(pieces.keys() == plan.keys(), "表 60 预测份名不符")
    used = set()
    for name, spec in plan.items():
        ids = pieces[name]
        need(len(ids) == templates, f"表 60 模板缺失 {name}")
        values = []
        for i, ident in enumerate(ids):
            case = cases[key(ident)]
            used.add(ident)
            for field in ("call", "input", "file"):
                key(case[field])
            scores = case["scores"]
            need(
                len(scores) == len(rc.CLASSES)
                and all(type(x) is float and math.isfinite(x) for x in scores),
                f"表 60 八类得分错误 {name}/{i}",
            )
            exact(
                case,
                dict(
                    method=spec["method"],
                    prediction=max(range(len(scores)), key=scores.__getitem__),
                ),
                f"{name}/{i}",
            )
            values.append(case["prediction"])
        pred[name] = np.asarray(values)[data["assignment"]]
    need(used == cases.keys(), "表 60 多出未使用的预测件")
    need(
        len(data["table60"]) == len(CONDITIONS) * len(DRAWS)
        and set(data["table59a"]) == set(CONDITIONS),
        "表 60 条件或轮数错误",
    )
    rows = []
    for c in CONDITIONS:
        table = data["table59a"][c]
        need(
            table["condition"] == c and len(table["rounds"]) == len(table["flip_indices"]) == 3,
            f"{c} 缺配对轮",
        )
        for draw in DRAWS:
            pair = table["rounds"][draw - 1]
            exact(
                pair,
                dict(
                    draw=draw,
                    clean=rc.name(rc.CLEAN, "C0", None),
                    raw=rc.name(rc.RAW, c, draw),
                    full=rc.name(rc.FULL, c, draw),
                ),
                f"{c}/{draw}",
            )
            item = data["table60"][len(rows)]
            exact(
                item,
                dict(condition=c, draw=draw, **states.states(np.asarray(labels), pred, pair)),
                f"表 60 {c}/{draw}",
            )
            result = flips(item)
            exact(
                pair["full_minus_raw"],
                {k: result[k] for k in ("n", "pf", "nf", "net", "pp")},
                f"表 59(a) {c}/{draw}",
            )
            exact(
                table["flip_indices"][draw - 1],
                dict(draw=draw, pf=result["pf_indices"], nf=result["nf_indices"]),
                f"翻转成员 {c}/{draw}",
            )
            rows.append(result)
    return rows


def screening(rows, selection):
    if selection == "fixed-c5":
        return dict(
            rule="指定 C5，不排序",
            selected="C5",
            screened=[],
            excluded=[c for c in CONDITIONS if c != "C5"],
        )
    # 各轮分母相同。先比较整数净翻转合计，避免浮点误差造成虚假排序。
    totals = {c: sum(row["net"] for row in rows if row["condition"] == c) for c in CONDITIONS}
    best = [c for c, v in totals.items() if v == max(totals.values())]
    need("C5" in best, "按八条件最大净翻转择优时，C5 不在最高组")
    return dict(
        rule="三轮净翻转合计最高，最高组含 C5 时取 C5",
        selected="C5",
        screened=CONDITIONS,
        totals=totals,
        tied=best,
        excluded=[c for c in CONDITIONS if c != "C5"],
    )


def export(out, row, receipt, receipt_sha256):
    from .presentation_flips_plot import publish

    validate_flip(row)
    source, data, rows = read_table(receipt, receipt_sha256)
    selected = screening(rows, row["analysis"]["selection"])
    result = dict(
        schema="atsr.presentation.c5-flips.v1",
        mode="synthetic-Verify",
        formal_eligible=False,
        source=source,
        analysis=row["analysis"],
        design=row["design"],
        style=row["style"],
        screening=selected,
        condition="C5",
        draws=DRAWS,
        unit="clip",
        split=rc.SPLIT,
        excluded=[],
        members=data["members"],
        labels=data["labels"],
        assignment=data["assignment"],
        roster=data["roster"],
        rounds=[r for r in rows if r["condition"] == "C5"],
        rule=row["rule"],
        precision_unit="pp",
    )
    root = out / FLIPS
    root.mkdir()
    save(root / "detail.json", result)
    publish(root, result)
    return dict(
        source=source,
        files={p.relative_to(out).as_posix(): sha(p) for p in root.iterdir()},
        members=len(result["members"]),
        cell_count=6,
        rows=3,
        automatic="svg-checked",
        template="not_run",
        printing="not_run",
    )
