"""只读核对受控预测回执、逐件复用与实际调用。传入的顺序由本次向首次追溯。"""

from datetime import datetime, timedelta
from pathlib import Path

from utils.io import need, save, sha
from .. import (
    recognition_comparison as cc,
    recognition_contract as rc,
    recognition_evidence as ev,
    recognition_execution as execution,
    recognition_table as spec,
    recognition_windows as windows,
)
from ..inputs.build import fingerprint as fp
from ..mpgcn_verify import version
from ..pad_contract import checked_bytes, checked_json, key
from . import recognition_paths


def link(new, old, digest):
    a, b = new["ticket"], old["ticket"]
    need(new["previous"] == digest, "Different previous seal")
    need(
        fp(new["before"]) == fp(old["before"])
        and new["grant"]["admission_sha256"] == old["grant"]["admission_sha256"]
        and fp(a["members"]) == fp(b["members"])
        and fp(a["assignment"]) == fp(b["assignment"]),
        "Different donor model, members or assignment",
    )
    expected = {
        i
        for k, j in a["jobs"].items()
        if fp(j) == fp(b["jobs"].get(k))
        for i in ev.task_ids(j)
    }
    need(expected and sorted(expected) == new["reused"], "Different reuse coverage")
    for i in new["reused"]:
        sid = old["cases"][i]["input"]
        need(a["windows"][sid] == b["windows"][sid], f"Different source window {i}")
        need(
            fp(new["cases"][i]) == fp(old["cases"][i]),
            f"Different donor case or call {i}",
        )


def _options(command, entry, grant, previous):
    need(
        type(command) is list and all(type(x) is str for x in command),
        "Invalid command",
    )
    opts = {}
    args = iter(command)
    for arg in args:
        flag, sep, value = arg.partition("=")
        if not sep:
            value = next(args, "")
        need(value and flag not in opts, "Invalid prediction argument")
        opts[flag] = value
    names = {entry, "--output-root", "--grant-sha256"}
    # 传入完整的上一批参数也可能没有交集。只在封存声明复用时沿 previous 取件。
    attempt = None
    if previous is not None or {"--previous", "--previous-sha256"} & opts.keys():
        names.update(("--previous", "--previous-sha256"))
        attempt = key(opts.get("--previous-sha256"))
        need(
            (previous is None or attempt == previous)
            and Path(opts.get("--previous", "")).name == "seal.json",
            "Previous command differs",
        )
    need(
        set(opts) == names
        and opts["--grant-sha256"] == grant
        and Path(opts[entry]).name == "grant.json",
        "Different prediction command",
    )
    return attempt


def _read(path, pin):
    # 命令里留存的绝对路径只用于核对运行身份。实际读取始终相对于传入回执。
    run = checked_json(path.absolute(), pin)
    digest, grant = key(run["seal_sha256"]), key(run["grant_sha256"])
    doc = windows.document(path.parent / "seal.json", digest)
    base = doc["grant"]["schema"] == spec.SCHEMA
    entry = "--predict-59a" if base else "--predict-comparison"
    target = Path(run["seal"])
    need(target.name == "seal.json", "Wrong prediction target")
    if base:
        cc.check_generators(doc["grant"])
        ev.header(doc, spec.implementation(), grant)
        ticket = doc["ticket"]
        meta = dict(
            seal=str(target),
            seal_sha256=digest,
            grant_sha256=grant,
            unique_inputs=len(doc["cases"]),
            pieces=len(ticket["jobs"]),
            members=len(ticket["jobs"]) * len(ticket["members"]),
            computed=len(doc["computed"]),
            reused=len(doc["reused"]),
            calls=len(doc["batches"]),
            padding=sum(b["padding"] for b in doc["batches"]),
            formal_eligible=False,
        )
    else:
        cc.header(doc, cc.implementation(), grant)
        item = doc["execution"]
        need(
            target.parent.name == item["id"]
            and fp(run["command"]) == item["command"]
            and fp(run["environment"]) == item["environment"],
            "Different execution metadata",
        )
        meta = execution.receipt(doc, target, digest, grant)
    attempt = _options(run["command"], entry, grant, doc["previous"])
    when = datetime.fromisoformat(run["time"])
    need(
        when.utcoffset() == timedelta(hours=8)
        and when.isoformat(timespec="seconds") == run["time"],
        "Wrong prediction time",
    )
    expected = dict(
        schema="atsr.mpgcn.verify.v1",
        entry=entry,
        mode="Verify",
        formal=False,
        scope="synthetic",
        command=run["command"],
        time=run["time"],
        environment=run["environment"],
        ok=True,
        **meta,
    )
    need(fp(run) == fp(expected), "Different prediction metadata or counts")
    return run, doc, attempt


def pieces(ticket):
    names = {fp(n): n for n in rc.expand(["all"])}
    return {names[k]: ev.task_ids(j) for k, j in ticket["jobs"].items()}


def impact(ticket, failed):
    lost = set(failed)
    hits = {}
    for name, ids in pieces(ticket).items():
        indexes = [n for n, i in enumerate(ticket["assignment"]) if ids[i] in lost]
        if indexes:
            hits[name] = indexes
    # 组键由研究配置定义。方法本身也可能带斜杠，例如 w/o SCG。
    from .recognition_comparison_intervals import scopes

    names = pieces(ticket).keys()
    cfg = rc.config()
    selected = [
        *(f"59a/{c}" for c in cfg["table59a"]),
        *(f"59b/{c}/{a}" for c, a in cfg["table59b"]),
        *(f"62/{c}/{m}" for m, cs in cfg["table61"].items() for c in cs),
        *(f"18b/{c}" for c in cfg["table61"]["OFMR"]),
        "C0/Naive-Rep",
        "C0/AT-SR",
        "C1/Mask-Only",
        "C2/Mask-Only",
        "C4-C13",
        "60",
        "17",
        "18a",
    ]
    consumers = {k: set(rc.expand([k])) for k in selected}
    consumers.update(
        {
            "19a": consumers["C2/Mask-Only"] | consumers["59a/C2"],
            "19b": consumers["62/C14/RMFM"],
            "20/C5": consumers["59a/C5"],
            "20/C6": consumers["59a/C6"],
        }
    )
    rows = [k for k, v in consumers.items() if v & hits.keys()]
    intervals = scopes()
    direct = [k for k, v in intervals.items() if v.keys() & hits.keys()]
    return dict(
        pieces=list(hits),
        references=sum(map(len, hits.values())),
        member_indices=sorted(set().union(*hits.values())),
        table62=[k[3:] for k in rows if k.startswith("62/")],
        groups=rows,
        can_continue=[k for k, v in consumers.items() if v <= names and k not in rows],
        not_covered=[k for k, v in consumers.items() if not v <= names],
        intervals=bool(direct),
        direct_intervals=direct,
        unaffected_intervals=[k for k in intervals if k not in direct],
        requires_full_interval_recheck=bool(direct),
    )


def _cases(paths, docs, out):
    data, errors = {}, []
    current = docs[0]
    # 已验证每一代复用行内容完全相同。祖先只核对真正引用的文件，直至首次计算。
    for ident, row in current["cases"].items():
        for depth, (path, doc) in enumerate(zip(paths, docs, strict=True)):
            try:
                target = path.parent / (ident + ".npz")
                if depth:
                    checked_bytes(target.absolute(), row["file"])
                else:
                    value = spec.arrays(target, row["file"])
                    audit = (
                        ev.check_case
                        if doc["grant"]["schema"] == spec.SCHEMA
                        else recognition_paths.check_case
                    )
                    audit(doc, ident, value)
                    data[ident] = value
            except (
                ValueError,
                OSError,
                KeyError,
                IndexError,
                TypeError,
                RuntimeError,
            ) as exc:
                errors.append(dict(level=depth, case=ident, reason=str(exc)))
            if ident not in doc["reused"]:
                break
    if errors:
        summary = impact(current["ticket"], [x["case"] for x in errors])
        save(
            out / "blocked.json",
            dict(
                first=errors[0],
                errors=errors,
                impact=summary,
                action="restore pinned files and recheck the full chain",
            ),
        )
        raise ValueError(
            f"Blocked case {errors[0]['case']} at level {errors[0]['level']}"
        )
    return data


def recover(source, receipt_sha256, ancestor, ancestor_sha256, out):
    paths = [source, *(ancestor or [])]
    pins = [receipt_sha256, *(ancestor_sha256 or [])]
    need(
        len(paths) == len(pins) and len(set(pins)) == len(pins),
        "Missing or repeated ancestor pin",
    )
    runs: list[dict] = []
    docs: list[dict] = []
    identities = set()
    provenance = []
    for path, pin in zip(paths, pins, strict=True):
        run, doc, attempt = _read(path, pin)
        provenance.append(
            dict(
                attempt=attempt,
                donor=doc["previous"],
                status="reused" if doc["reused"] else "no_match" if attempt else "cold",
            )
        )
        identity = run.get("execution_id", run["seal_sha256"])
        need(identity not in identities, "Repeated execution")
        identities.add(identity)
        if docs:
            link(docs[-1], doc, run["seal_sha256"])
        runs.append(run)
        docs.append(doc)
    need(docs[-1]["previous"] is None, "Missing original prediction receipt")
    owners: dict = {}
    for depth in reversed(range(len(docs))):
        doc = docs[depth]
        owners = {k: owners[k] for k in doc["reused"]}
        for batch, b in enumerate(doc["batches"]):
            for slot, ident in enumerate(b["keys"]):
                owners[ident] = dict(level=depth, batch=batch, slot=slot, call=fp(b))
        need(owners.keys() == doc["cases"].keys(), "Missing invocation")
    data = _cases(paths, docs, out)
    ticket = docs[0]["ticket"]
    chain = out / "chain.json"
    save(
        chain,
        dict(
            schema="atsr.verify.chain.v1",
            receipt_sha256=pins,
            levels=runs,
            provenance=provenance,
            owners=owners,
            pieces=pieces(ticket),
            members=ticket["members"],
            assignment=ticket["assignment"],
            version=version("utils/experiment/scoring/recognition_chain.py"),
        ),
    )
    summary = dict(
        chain=str(chain),
        chain_sha256=sha(chain),
        levels=len(runs),
        prediction={
            k: runs[0][k]
            for k in ("members", "pieces", "computed", "reused", "calls", "padding")
        },
    )
    return runs[0], docs[0], data, summary


def verify(source, *, receipt_sha256, ancestor, ancestor_sha256, out):
    *_, summary = recover(source, receipt_sha256, ancestor, ancestor_sha256, out)
    return dict(**summary, forward_calls=0, formal_eligible=False)
