"""D13(a)。全窗先按位置计数，再按片段去重。"""

from uuid import uuid4
import numpy as np
from utils.io import need, save, sha
from ..pad_contract import attempt
from ..inputs.manifests import totals
from . import ofmr_review, ofmr_c14
from .sor_offsets import stats


def counts(z, r, artificial):
    missing = z["explicit_missing"]
    remain = r["M_remain"]
    write = r["write"]
    no_endpoints = np.broadcast_to(missing.all(0), missing.shape)
    need(
        not (artificial & ~missing).any()
        and not (remain & write).any()
        and np.array_equal(remain | write, missing)
        and not (write & no_endpoints).any(),
        "Invalid OFMR partition",
    )
    if no_endpoints.any():
        need(
            bool(z["reject"]) and not z["alarm"].any() and not z["can"].any(),
            "Expected PAD skip",
        )
    return dict(
        remaining=int(remain.sum()),
        artificial_remaining=int((remain & artificial).sum()),
        artificial_filled=int((write & artificial).sum()),
        native_remaining=int((remain & ~artificial).sum()),
        native_filled=int((write & ~artificial).sum()),
        no_endpoints=int(no_endpoints.sum()),
        pad_skipped=bool(z["reject"]),
        ofmr_rows=len(r["idx"]),
    )


def summary(rows):
    return dict(
        remaining=sum(r["remaining"] for r in rows),
        artificial_remaining=sum(r["artificial_remaining"] for r in rows),
        affected=stats(rows, lambda r: r["affected"]),
        ratio=stats(rows, lambda r: r["ratio"]),
    )


def score(runs, binding, output_root=None):
    dest = (output_root or runs[0].parents[1] / "scores") / uuid4().hex
    dest.mkdir(parents=True)
    with attempt(dest, "atsr-score") as rec:
        rec.update(
            schema="atsr.ofmr.D13a.v1",
            verifier=sha(__file__),
            mask_check=sha(ofmr_c14.__file__),
            members=[],
        )
        selection = ofmr_review.select(runs, binding, rec, "3.2")
        masks = {}
        for m, z, r, truth, _, _, mask in ofmr_review.members(rec, selection):
            row = counts(z, r["M-B"], truth["missing"])
            if m["condition"] == "C14":
                ofmr_c14.check_mask(truth["reference_observed"], truth["missing"], mask)
                masks[m["token"]] = mask
                need(not row["artificial_filled"], "C14 artificial endpoint exists")
            rec["members"].append(dict(m, **row))
        rounds = []
        for g in selection[3]:
            members = [m for m in rec["members"] if m["group"] == g["group"]]
            n = len(members)
            need(
                n > 0 and n == len({(m["video"], m["anchor"]) for m in members}),
                "Wrong clip denominator",
            )
            affected = sum(m["remaining"] > 0 for m in members)
            row = dict(g, clips=n, affected=affected, ratio=affected / n)
            for k in (
                "remaining",
                "artificial_remaining",
                "artificial_filled",
                "native_remaining",
                "native_filled",
                "no_endpoints",
                "pad_skipped",
                "ofmr_rows",
            ):
                row[k] = sum(m[k] for m in members)
            if g["condition"] == "C14":
                (row["mask"],) = totals([masks[m["token"]] for m in members])
            rounds.append(row)
        rec.update(
            ok=True,
            rounds=rounds,
            D13a={
                c: summary([r for r in rounds if r["condition"] == c])
                for c in sorted({g["condition"] for g in rounds})
            },
        )
        save(dest / "verification.json", rec)
    return dest / "verification.json"
