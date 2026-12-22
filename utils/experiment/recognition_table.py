"""合成表 59(a) 的匿名成员、窗口和预测份。原始帧号由每件的中心帧平移还原。"""

from hashlib import sha256
from io import BytesIO
import json
import zipfile
import zlib
import numpy as np

from utils.io import need, sha
from . import recognition_contract as rc
from . import recognition_windows as windows
from .inputs.build import fingerprint as fp
from .inputs.manifests import content
from .mpgcn_verify import version
from .pad_contract import ROOT, checked_bytes, key
from .predict.mpgcn_frozen import wire

SCHEMA = "atsr.recognition.synthetic.59a.v1"
PROFILE = "config/volleyball/recognition-59a.json"
PROFILE_SHA = "2a005581665c739ebfaff13075c39c09c98995f358eca37e81ee7288ccfb19c5"
WEIGHTED = frozenset({"C3", "C4", "C5", "C6", "C7"})
FIELDS = windows.FIELDS
TEMPLATES = 4


def profile():
    return json.loads(checked_bytes(ROOT / PROFILE, PROFILE_SHA))


def conditions(request):
    order = rc.config()["table59a"]
    if request is None:
        return order
    need(
        type(request) is list
        and request
        and len(set(request)) == len(request)
        and set(request) <= set(order),
        "Invalid comparison conditions",
    )
    return [c for c in order if c in request]


def pieces(cs):
    return rc.expand(["59a/" + c for c in conditions(cs)])


def window_name(c, draw):
    return c if draw is None else f"{c}/{draw}"


def scope(cs):
    return dict.fromkeys(
        window_name(r["condition"], r["draw"]) for r in pieces(cs).values()
    )


def members():
    return rc.tokens()


def schedule():
    # 所有份按同一个数值有序名册关联。一个匿名成员在各条件保持同一原始模板。
    return dict(
        members=list(members()),
        assignment=[i % TEMPLATES for i in range(len(members()))],
    )


def identity(x):
    return fp({k: int(v) if k == "anchor" else content(v) for k, v in x.items()})


def observable(data):
    need(data.keys() == FIELDS, "Unexpected public fields")
    xy, obs = data["xy"], data["observed"]
    need(
        xy.shape == (20, 12, 17, 2)
        and xy.dtype == np.float64
        and np.isfinite(xy).all()
        and obs.dtype == bool
        and obs.shape == xy.shape[:-1]
        and not (obs & (xy == 0).all(-1)).any()
        and data["occupied"].dtype == bool
        and np.array_equal(data["occupied"], obs.any((0, 2)))
        and data["ball"].shape == (41, 2)
        and data["ball"].dtype == np.float64
        and np.isfinite(data["ball"]).all(),
        "Invalid observable values",
    )
    for k, v in dict(
        persons=np.arange(12),
        joints=np.arange(17),
        frames=np.arange(90, 110),
        anchor=np.asarray(100),
        ball_frames=np.arange(80, 121),
    ).items():
        need(
            data[k].dtype == v.dtype and np.array_equal(data[k], v),
            f"Unexpected template {k}",
        )
    return identity(data)


def arrays(path, digest):
    try:
        with np.load(
            BytesIO(checked_bytes(path, key(digest))), allow_pickle=False
        ) as f:
            need(len(set(f.files)) == len(f.files), "Duplicate array names")
            return dict(f)
    except (zipfile.BadZipFile, zlib.error, EOFError) as exc:
        raise ValueError(f"Invalid archive {path.name}") from exc


def store(path, data):
    np.savez_compressed(path, **dict(sorted(data.items())))
    return sha(path)


def table_jobs(cs, rows):
    result = {}
    for name, piece in pieces(cs).items():
        w = window_name(piece["condition"], piece["draw"])
        items = rows[w]
        # 上游使用的抽样分路单独绑定。C13 的键不含加权依赖。
        result[fp(name)] = dict(
            method=piece["method"],
            inputs=[r["sample"] for r in items],
            source=fp(items),
            basis=fp([SCHEMA, items[0].get("weight_sha256")]),
        )
    return result


def validate(grant, ticket):
    need(
        set(grant)
        == {
            "schema",
            "ticket_sha256",
            "binding_sha256",
            "admission_sha256",
            "generator",
        }
        and grant["schema"] == SCHEMA
        and grant["ticket_sha256"] == sha256(wire(ticket)).hexdigest(),
        "Invalid synthetic grant",
    )
    for k in ("binding_sha256", "admission_sha256", "generator"):
        key(grant[k])
    need(
        set(ticket)
        == {"schema", "mode", "members", "assignment", "model", "jobs", "windows"}
        and ticket["schema"] == SCHEMA
        and ticket["mode"] == "synthetic-Verify"
        and fp(schedule()) == fp({k: ticket[k] for k in ("members", "assignment")}),
        "Bad ticket or ordered anonymous members",
    )
    need(
        set(ticket["model"]) == {"parameters", "buffers"}
        and all(key(v) for v in ticket["model"].values()),
        "Model identity",
    )
    jobs = ticket["jobs"]
    declared = pieces(None)
    cs = [
        r["condition"]
        for n, r in declared.items()
        if r["method"] == rc.FULL and fp(n) in jobs
    ]
    allowed = {fp(n): r["method"] for n, r in pieces(list(dict.fromkeys(cs))).items()}
    need(jobs.keys() == allowed.keys(), "Missing or extra anonymous job")
    used: set[str] = set()
    sources: dict = {}
    for name, item in jobs.items():
        need(
            set(item) == {"method", "inputs", "source", "basis"}
            and item["method"] == allowed[name]
            and type(item["inputs"]) is list
            and len(item["inputs"]) == TEMPLATES
            and key(item["source"])
            and key(item["basis"]),
            f"Invalid anonymous job {name}",
        )
        used.update(key(v) for v in item["inputs"])
    for n, entry in declared.items():
        if fp(n) not in jobs:
            continue
        item = jobs[fp(n)]
        c = entry["condition"]
        label = (c, entry["draw"])
        same = (item["inputs"], item["source"], item["basis"])
        need(
            sources.setdefault(label, same) == same, f"Mismatched method inputs {fp(n)}"
        )
        need(
            (item["basis"] == fp([SCHEMA, None])) == (c not in WEIGHTED),
            "Wrong input scope",
        )
    need(
        used == ticket["windows"].keys()
        and all(key(v) for v in ticket["windows"].values()),
        "Incomplete input set",
    )


def implementation():
    from . import ofmr_contract

    # 固定资源与实现版本来自 P1–P4，预测阶段不读取私有抽样记录。
    network = windows.protocol(rc.CLEAN)
    network.update(schema=SCHEMA, scope="synthetic-table59a", classes=list(rc.CLASSES))
    del network["method"]
    return dict(
        schema=SCHEMA,
        network=network,
        inference=windows.predictor_version(),
        upstream=fp(ofmr_contract.version()),
        pipeline=version(
            "utils/experiment/recognition_table.py",
            "utils/experiment/predict/recognition_table.py",
            "utils/experiment/predict/recognition_io.py",
            "utils/experiment/predict/rmfm.py",
            "atsr/pipeline.py",
            "atsr/msfe/residual_missing_feature_masking.py",
            "atsr/ofmr/residual_missing_tagger.py",
            "atsr/ofmr/post_offset_endpoint_sampler.py",
        ),
    )
