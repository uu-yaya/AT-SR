"""表 62(b) 的 w/o OFMR。两份封存覆盖全部显式缺失，含原生缺失。"""

from uuid import uuid4

import numpy as np

from utils.io import need, save, sha
from ..inputs.manifests import content
from ..pad_contract import attempt
from . import ofmr_review

CONDITIONS = ("C5", "C6")
FIELDS = ("coordinates", "write", "post_valid", "M_remain")


def changes(explicit, a, b, artificial):
    """掩码不一致也保留判据，公共验封在发现此类错配时已阻止发布。"""
    need(
        explicit.dtype == artificial.dtype == bool
        and explicit.shape == artificial.shape
        and not (artificial & ~explicit).any(),
        "Wrong explicit mask",
    )
    status = explicit & (a["write"] != b["write"])
    common = explicit & a["write"] & b["write"]
    x, y = [r["coordinates"][common] for r in (a, b)]
    need(np.isfinite(x).all() and np.isfinite(y).all(), "Nonfinite OFMR handoff")
    moved = np.zeros_like(explicit)
    moved[common] = np.linalg.norm(x - y, axis=-1) > 1e-6
    affected = moved | status
    return dict(
        explicit=int(explicit.sum()),
        native=int((explicit & ~artificial).sum()),
        status=np.argwhere(status).tolist(),
        moved=np.argwhere(moved).tolist(),
        affected=np.argwhere(affected).tolist(),
        native_affected=np.argwhere(affected & ~artificial).tolist(),
    )


def clip(m, z, results, truth):
    tensors = {
        method: {k: content(r[k]) for k in FIELDS} for method, r in results.items()
    }
    return dict(
        file=m["token"] + ".npz",
        tensors=tensors,
        persons=z["persons"].tolist(),
        source_frames=z["source_frames"].tolist(),
        public={k: content(z[k]) for k in ("explicit_missing", "occupied", "ball")},
        **changes(
            z["explicit_missing"], results["M-A"], results["M-B"], truth["missing"]
        ),
    )


def score(runs, binding, output_root=None):
    dest = (output_root or runs[0].parents[1] / "scores") / uuid4().hex
    dest.mkdir(parents=True)
    with attempt(dest, "atsr-score") as rec:
        rec.update(
            schema="atsr.p6.ofmr.v1",
            verifier=sha(__file__),
            members=[],
            ablation="w/o OFMR",
            baseline="M-A",
            full="M-B",
            model_input="not_run",
        )
        selection = ofmr_review.select(runs, binding, rec, "3.1")
        groups = [g for g in selection[3] if g["condition"] in CONDITIONS]
        need(groups, "P6 requires C5 or C6")
        ids = {g["group"] for g in groups}
        expected = sum(m["group"] in ids for m in selection[4].values())
        for m, z, results, truth, *_ in ofmr_review.members(rec, selection):
            if m["group"] in ids:
                rec["members"].append(dict(m, p6=clip(m, z, results, truth)))
        rec.update(
            checked_31=rec["actual"], expected=expected, actual=len(rec["members"])
        )
        need(rec["actual"] == expected > 0, "Incomplete P6 skeletons")
        rounds = []
        for g in groups:
            items = [m for m in rec["members"] if m["group"] == g["group"]]
            need(
                len(items) == len({(m["video"], m["anchor"]) for m in items}) > 0,
                "Wrong P6 members",
            )
            tokens = sorted(m["token"] for m in items if m["p6"]["affected"])
            rounds.append(
                dict(
                    g,
                    clips=len(items),
                    local_tokens=tokens,
                    local_count=len(tokens),
                    explicit=sum(m["p6"]["explicit"] for m in items),
                    native=sum(m["p6"]["native"] for m in items),
                    affected=sum(len(m["p6"]["affected"]) for m in items),
                )
            )
        rec.update(ok=True, rounds=rounds)
        save(dest / "verification.json", rec)
    return dest / "verification.json"
