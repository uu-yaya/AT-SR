"""C14 独立回查。只读 P0 的已登记验证专项，不生成缺失或进入定量汇总。"""

from pathlib import Path
from uuid import uuid4, UUID
import fcntl
import numpy as np
from utils.io import need, read, save, sha
from utils.readers.volleyball_features import feature_versions
from utils.readers.registry import audit_factory
from ..inputs import acceptance, batch, batch_records, dependencies, whole_window
from ..inputs.acceptance import compare
from ..inputs.build import fingerprint
from ..inputs.manifests import PART_NAMES, PART_JOINTS, totals
from ..inputs.ofmr_source import ADAPTER, observable
from ..inputs.reconstruction import check_identity
from ..pad_contract import ROOT, arrays, attempt, checked_json
from .pad import truth_arrays
from . import rmfm


def check_mask(observed, missing, m):
    """每次从原观测重新核算新增数与失去全部观测的槽位。只统计最后一次。"""
    occupied = observed.any((0, 2))
    slots = np.flatnonzero(occupied).tolist()
    compare("Part-20f slots", m["slots"], slots)
    compare("original observations", m["observations"], int(observed.sum()))
    attempts = m["attempts"]
    need(
        m["purpose"] == "Part-20f"
        and m["skipped"] is (not slots)
        and bool(slots) == bool(attempts)
        and len(attempts) == m["attempt_count"] <= whole_window.LIMIT
        and m["retries"] == max(0, len(attempts) - 1),
        "Invalid C14 attempts",
    )
    compare("accepted regions", m["regions"], attempts[-1]["regions"] if slots else [])
    mask = np.zeros_like(observed)
    for i, trial in enumerate(attempts, 1):
        mask.fill(False)
        seen = set()
        for region in trial["regions"]:
            p, name = region["slot"], region["part"]
            need(
                p in slots and name in PART_NAMES and (p, name) not in seen,
                "Duplicate or ineligible region",
            )
            seen.add((p, name))
            pos = (slice(None), p, PART_JOINTS[PART_NAMES.index(name)])
            mask[pos] = observed[pos]
            compare(
                "region",
                region,
                dict(slot=p, part=name, start=0, length=20, added=int(mask[pos].sum())),
            )
        lost = np.flatnonzero(occupied & ~(observed & ~mask).any((0, 2))).tolist()
        need(
            len(seen) == len(slots)
            and trial["attempt"] == i
            and bool(lost) == (i < len(attempts)),
            "Invalid C14 redraw",
        )
        compare("lost slots", trial["lost"], lost)
    compare(
        "Part-20f positions", m["added"], np.argwhere(mask.transpose(1, 2, 0)).tolist()
    )
    need(np.array_equal(mask, missing), "C14 mask mismatch")


def validation_config(spec, *, special):
    opts = spec["p0"]
    need(
        spec["schema"] == "atsr.experiment.v2"
        and opts["mode"] == "Verify"
        and opts["splits"] == ["validation"]
        and not ({"fixture", "observations", "fixture_weights"} & opts.keys()),
        "Expected registered validation source",
    )
    if special:
        compare("special conditions", opts.get("conditions", ["C14"]), ["C14"])


def purpose(a):
    validation_config(a["config"], special=False)
    matrix = batch.matrix_config(ROOT, audit_factory(ADAPTER))
    compare(
        "validation plan",
        a["plan"],
        batch.scope("validation", a["request"]["experiments"], 773, matrix),
    )
    for k, v in (
        ("gaps", a["gates"]["verify_gaps"]),
        ("blocked", a["scan"]["blocked"]),
        ("not_checked", a["scan"]["not_checked"]),
    ):
        compare(k, v, [])
    special = [
        u
        for u in a["upstream"]
        if u["special"]
        or u["stage"] == "c14"
        or u["receipt"] == a["request"]["special"]
    ]
    need(
        len(special) == 1
        and special[0]["special"] is True
        and special[0]["stage"] == "c14",
        "Expected exactly one C14 special",
    )
    entry = special[0]
    compare("special errors", entry["errors"], [])
    compare("special blocked", entry["blocked"], [])
    compare("special receipt", entry["receipt"], a["request"]["special"])
    return entry


def coverage(rows, checked, scan):
    expected = [list(batch_records.identity(r)) for r in rows]
    need(
        len(expected) == len(set(map(tuple, expected)))
        and expected == sorted(expected),
        "Duplicate or unsorted C14 cohort",
    )
    compare("C14 checked", checked, expected)
    compare("C14 batch scan", [x for x in scan if x[3] == "C14"], expected)


def registration(ref):
    a = read(ref)
    compare("batch fingerprint", ref.stem, fingerprint(a))
    need(
        a["state"] == "verified"
        and a["entry"] == "atsr-inputs"
        and a["operation"] in ("verify", "restore")
        and a["ok"] is True
        and a["scope"] == "registered-Verify"
        and a["mode"] == "Verify"
        and a["formal"] is False
        and not a["gates"]["formal_allowed"],
        "Expected registered validation Verify",
    )
    entry = purpose(a)
    receipt = Path(entry["receipt"])
    r = checked_json(receipt, entry["sha256"])
    validation_config(r["experiment"], special=True)
    compare("special acceptance", entry["acceptance"], r["acceptance"])
    compare("special fingerprint", receipt.stem, fingerprint(r))
    need(r["ok"] is True and r["independent_checks"] == 2319, "Incomplete validation")
    s = r["acceptance"]
    folder = Path(s["path"]).parent
    root = folder.parents[1]
    need(folder.resolve() == root / "Verify" / "accepted", "Invalid C14 location")
    proof = root / "Verify/generations" / (UUID(hex=r["run_id"]).hex + ".json")
    need(proof.resolve() == proof, "Unexpected special registration location")
    compare(
        "special generation",
        read(proof),
        dict(receipt=receipt.stem, binding=s["binding"]),
    )
    return a, r, root


def authorized(a, r, root):
    s = r["acceptance"]
    folder = root / "Verify" / "accepted"
    compare("special pointer", read(folder / (s["binding"] + ".ref")), s)
    base = acceptance.read_seal(s, scope="registered-Verify")
    compare(
        "active registration",
        acceptance.consumers(folder, active=True)[s["binding"]],
        acceptance.usage(s, base["inputs"]),
    )
    entry = purpose(a)
    coverage(base["inputs"], entry["checked"], a["scan"]["checked"])
    compare("special versions", entry["versions"], base["versions"])
    compare("special verifier", entry["verifier"], base["implementation"])
    compare("P0 verifier", base["implementation"], acceptance.verifier_version())
    material = Path(r["artifact"])
    need(
        material.parent == root / "Verify" / "c14" and base["stage"] == "c14",
        "Wrong special source",
    )
    z = checked_json(material, r["sha256"])
    need(
        z["ok"]
        and z["mode"] == "Verify"
        and not z["formal"]
        and not z["synthetic"]
        and not z["failures"],
        "Invalid validation artifact",
    )
    compare("versions", acceptance.versions(z), base["versions"])
    compare("C14 features", z["feature_dependencies"], feature_versions())
    compare(
        "generator",
        z["generator"],
        {k: sha(Path(whole_window.__file__).with_name(k)) for k in z["generator"]},
    )
    compare("layout", acceptance.summary_layout(z), base["layout"])
    compare(
        "special",
        z["special"],
        dict(
            state="passed",
            validation_evidence=True,
            expected=2319,
            checked=2319,
            quantitative_versions=0,
        ),
    )
    compare(
        "C14 receipt",
        a["special"],
        dict(
            binding=s["binding"],
            sha256=s["sha256"],
            records=2319,
            quantitative_versions=0,
            validation_evidence=True,
            protocol=z["protocol"],
        ),
    )
    compare("registered inputs", acceptance.by_identity(z["inputs"]), base["inputs"])
    dependencies.check_protocol(root, base, {"C14"})
    dependencies.confirm(root, base)
    return base, z


def inspect(root, e, source, m):
    check_identity(None, e)
    x = observable(root, e, source, {"miss_id": {e["miss_id"]: m}})
    truth = truth_arrays(root, e)
    missing = truth["missing"]
    check_mask(truth["reference_observed"], missing, m)
    obs = x["observed"]
    need(
        np.array_equal(obs, truth["reference_observed"] & ~missing)
        and not truth["offset"].any(),
        "C14 observation mismatch",
    )
    t = e["trace"]
    path = root / t["detail"]
    need(
        path.parent == root / "Verify/c14/traces" and path.stem == t["sha256"],
        "Invalid C14 trace location",
    )
    f = arrays(path, t["sha256"])
    explicit = x["occupied"][None, :, None] & ~obs
    no_endpoints = np.broadcast_to(explicit.all(0), explicit.shape)
    need(
        np.array_equal(f["ofmr"][:, 1:], np.argwhere(explicit))
        and not f["ofmr"][:, 0].any()
        and np.array_equal(f["written"][explicit], f["reason"] == 0)
        and not (f["written"] & ~explicit).any(),
        "Incomplete OFMR trace",
    )
    for k, mask in dict(
        explicit=explicit,
        no_endpoints=no_endpoints,
        written=f["written"],
        remaining=explicit & ~f["written"],
    ).items():
        need(
            f[k].dtype == bool
            and np.array_equal(f[k], mask)
            and int(mask.sum()) == t[k],
            f"Invalid C14 {k}",
        )
    need(
        not (missing & ~no_endpoints).any()
        and not f["written"][no_endpoints].any()
        and all((f[k][no_endpoints] == -1).all() for k in ("left", "right")),
        "C14 endpoint or write mismatch",
    )
    if no_endpoints.any():
        need(
            t["pad_skipped"] and t["reject_reason"] == "partial_observation",
            "PAD skip missing",
        )
    dep = rmfm.dependencies(f["remaining"], x["occupied"])
    need(np.array_equal(f["rmfm"], dep[..., None]), "C14 RMFM dependency mismatch")
    compare("masked counts", dep.sum((1, 2, 3)).tolist(), t["masked"])
    return dict(
        video=e["video"],
        anchor=e["anchor"],
        draw=e["draw"],
        seed=e["seed"],
        input_id=e["input_id"],
        source_id=e["source_id"],
        miss_id=e["miss_id"],
        trace=t,
        ofmr_rows=len(f["ofmr"]),
        added=int(missing.sum()),
    )


def score(ref, output_root):
    dest = output_root.resolve() / uuid4().hex
    dest.mkdir(parents=True)
    with attempt(dest, "atsr-score") as rec:
        rec.update(
            schema="atsr.ofmr.c14.v1",
            scope="registered-Verify",
            formal=False,
            quantitative_versions=0,
            verifier=sha(__file__),
            dependency_check=sha(rmfm.__file__),
            batch_ref=str(ref),
            expected=2319,
            members=[],
        )
        a, r, root = registration(ref)
        rec.update(
            special=a["special"],
            acceptance=r["acceptance"],
            artifact=r["artifact"],
            sha256=r["sha256"],
        )
        with (root / "Verify/recovery.lock").open("rb") as lock:
            fcntl.flock(lock, fcntl.LOCK_SH)
            base, z = authorized(a, r, root)
            sources = base["sources"]
            draws: dict[int, set] = {1: set(), 2: set(), 3: set()}
            manifests = []
            for e in base["inputs"]:
                rec["current"] = e["input_id"]
                d = e["draw"]
                sample = e["video"], e["anchor"]
                s = sources[e["source_id"]]
                need(
                    e["condition"] == "C14"
                    and e["split"] == s["split"] == "validation"
                    and e["synthetic"] is False
                    and d in draws
                    and sample not in draws[d]
                    and sample == (s["video"], s["anchor"])
                    and e["seed"] == z["protocol"]["seeds"][d - 1],
                    "Invalid validation member",
                )
                draws[d].add(sample)
                m = base["sparse"]["miss_id"][e["miss_id"]]
                manifests.append(m)
                rec["members"].append(inspect(root, e, s, m))
            need(
                draws[1] == draws[2] == draws[3]
                and len(draws[1]) == len(sources) == 773
                and len({v for v, _ in draws[1]}) == 8,
                "Incomplete validation cohort",
            )
            rounds = totals(manifests)
            for row in rounds:
                row.update(
                    pad_skipped=sum(
                        i["trace"]["pad_skipped"]
                        for i in rec["members"]
                        if i["draw"] == row["draw"]
                    ),
                    complete=True,
                    failed=0,
                    failed_retries=0,
                    successful_clips=row["clips"],
                )
            compare("C14 rounds", rounds, z["totals"])
        rec.pop("current")
        rec.update(ok=True, actual=len(rec["members"]), rounds=rounds)
        save(dest / "verification.json", rec)
    return dest / "verification.json"
