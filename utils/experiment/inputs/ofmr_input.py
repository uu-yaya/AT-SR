"""从 P0 当前可观测件及可选的 P3 完整写回构造 P4 匿名票据。"""

from hashlib import sha256
from pathlib import Path
from uuid import uuid4
import numpy as np
import yaml

from utils.io import need, save, sha
from . import pad, sor, sor_handoff
from .acceptance import compare
from .batch_records import identity
from .build import fingerprint
from .ofmr_source import observable, registered, plan, PLAN, SCHEMA
from .. import ofmr_contract as contract
from ..pad_contract import attempt, checked_json, checked_ref, arrays, arrays_id
from ..scoring.sor_writeback import full_result


def previous(run, batch, selected):
    """仅接收完整 B，逐件使用只读交接身份验证 PAD 轨迹和 SCG 决定。"""
    # 由 P3 的交接函数先验封，等整批验毕再打开用途和分组绑定。只缓存逐件身份。
    entries = {}
    for w in sor_handoff.read_xoff(run):
        need(w.token not in entries, "Duplicate P3 member")
        entries[w.token] = dict(group=w.group, position=w.position, full_id=w.full_id)
    base = run.parents[1]
    reg = checked_json(base / "prepared.json", checked_ref(base / "prepared.ref"))
    private = checked_json(base / "private.json", reg["private_sha256"])
    compare("P3 batch", private["source"]["batch"], batch)
    groups = {
        g["group"]: (g["condition"], g["draw"]) for g in private["source"]["groups"]
    }
    wanted = {
        pad.token(row): identity(row)[3:]
        for row in selected
        if identity(row)[3:] in groups.values()
    }
    need(wanted, "No requested P3 members")
    need(wanted.keys() <= entries.keys(), "Incomplete P3 source")
    for token, pair in wanted.items():
        compare("P3 group", groups[entries[token]["group"]], pair)
    return {k: entries[k] for k in wanted}


def reuse(run, token, entry, x):
    path = run.parents[1] / "public" / (token + ".npz")
    need(path.resolve() == path, "Wrong PAD path")
    digest = sha(path)
    z = arrays(path, digest)
    file = run / (token + ".npz")
    need(file.resolve() == file, "Wrong SOR path")
    d = full_result(arrays(file, sha(file)))
    compare("P3 token", d.pop("token").item(), token)
    compare("P3 method", d.pop("method").item(), "O-FB")
    compare(
        "P3 projection", fingerprint([token, digest, arrays_id(d)]), entry["full_id"]
    )
    need(
        z["scheme"].item() == "B"
        and z["token"].item() == token
        and np.array_equal(z["joints"], np.arange(17)),
        "Wrong PAD method",
    )
    for k, src in (
        ("persons", "persons"),
        ("source_frames", "frames"),
        ("anchor", "anchor"),
    ):
        compare("P3 " + k, z[k].tolist(), x[src].tolist())
    z = {k: z[k] for k in contract.PADS}
    contract.restore(x, z, d)
    return contract.pack(z, d)


def snapshot(spec, folder, rec, *, issue):
    """重验时重新从当前登记投影。既不重做检测，也不复制评价侧数据。"""
    scope = plan(spec)
    need(spec["schema"] == SCHEMA, "Plan has no members")
    with registered(spec, scope["requests"]) as (root, batch, rows, originals, sparse):
        run = Path(spec["writeback_run"]) if "writeback_run" in spec else None
        prior = previous(run, batch, rows) if run else {}
        items = []
        private = []
        rec.update(expected=len(rows), reused=len(prior))
        for row in rows:
            token = pad.token(row)
            rec.update(current=token)
            x = observable(root, row, originals[row["source_id"]], sparse)
            contract.measured(x)
            if token in prior:
                x.update(reuse(run, token, prior[token], x))
            path = folder / (token + ".npz")
            if issue:
                np.savez_compressed(path, **dict(sorted(x.items())))
            need(path.resolve() == path, "Wrong public input path")
            digest = sha(path)
            compare(
                "observable " + token, arrays_id(arrays(path, digest)), arrays_id(x)
            )
            items.append(dict(token=token, sha256=digest))
            private.append(
                dict(
                    pad.member(row, originals[row["source_id"]]), prior=prior.get(token)
                )
            )
        rec.pop("current")
        pairs = [(q["condition"], q["draw"]) for q in scope["requests"]]
        groups, names = sor.groups(rows, items, pairs, len(originals))
        public = dict(schema=contract.PUBLIC, mode="Verify", groups=groups)
        return public, dict(batch=batch, groups=names, members=private, plan=scope)


def prepare(experiment):
    cfg = experiment.resolve()
    base = cfg.parent / "workdir/ofmr/Verify" / uuid4().hex
    folder = base / "public"
    folder.mkdir(parents=True)
    with attempt(base, "atsr-inputs") as rec:
        raw = cfg.read_bytes()
        spec = yaml.safe_load(raw)
        query = plan(spec)
        rec.update(
            schema=spec["schema"], config=spec, config_sha256=sha256(raw).hexdigest()
        )
        if spec["schema"] == PLAN:
            save(base / "plan.json", dict(rec, ok=True, plan=query))
            return base / "plan.json"
        version = contract.version()
        public, source = snapshot(spec, folder, rec, issue=True)
        ticket = folder / (fingerprint(public) + ".json")
        save(ticket, public)
        save(
            base / "private.json", dict(rec, ok=True, source=source, public=ticket.name)
        )
        save(
            base / "prepared.json",
            dict(
                public_sha256=sha(ticket),
                private_sha256=sha(base / "private.json"),
                version=version,
            ),
        )
        (base / "prepared.ref").write_text(sha(base / "prepared.json"))
        return ticket
