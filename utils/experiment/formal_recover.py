"""P4. 共同 SCG 的坐标与端点交接，验证后可逐件重建 J/V/B/M。"""
from pathlib import Path
import numpy as np
from utils.io import need, read, bits, sha
from .formal_pairs import BATCH, SIZES, load_arrays, version_key
from .formal_recover_rules import C31, EPS, MATRIX, NAMES, TEST
from .inputs.build import fingerprint
from .predict import ofmr
from .predict.sor import full_alarm

RULE_PIN = "be6ed2cc2d79a5aabf84ce4ad61c83632525a43d861b6d088b9e0a55cd56204c"
NETWORK_KEYS = ("pre", "post", "A_post")
FIELDS = {"token","xoff","accepted","alarm","B","post_valid","remaining","write",
          "left","right","right_weight","filled","skip","feature_hashes","ball_hash",
          "changed_wide","changed_narrow","only_wide","only_narrow","counts","table57"}


def fields(c):
    return FIELDS | ({"A"} if c in C31 else set())


def render(record, obs, *, inspect=False):
    """屏蔽前后共用 Xrep、掩码与原始球。返回构建张量和可比的逐字节摘要。"""
    from .predict.rmfm import features
    need(obs["token"] == record["token"] and record["ball_hash"]==bits(obs["ball"]),
         "Wrong ball or member")
    def build(x):
        return features(x, record["post_valid"], record["remaining"], obs["occupied"], obs["ball"][10:30])
    d = build(record["B"])
    tensors = {k:d[k] for k in ("pre","post")}
    if record.get("A") is not None:
        a = build(record["A"])
        tensors["A_post"] = a["post"]
        if inspect:
            from .scoring.rmfm_counts import finite_identity
            finite_identity(a)
            need(not np.any(a["remaining"]) or np.array_equal(a["post"], d["post"]) or
                 np.any(record["A"] != record["B"]), "M-A masking drift")
    digest = np.array([[bits(v),bits(v.astype(np.float32))] for v in tensors.values()])
    if "feature_hashes" in record:
        need(np.array_equal(record["feature_hashes"], digest), "Feature fingerprint mismatch")
    return d, tensors, digest


def iter_recovered(root, condition, draw):
    """按正式配对输入顺序取单版本。仅验封后的预测可见，不含参考坐标或活动类别。"""
    root = Path(root)
    need((condition,draw) in MATRIX and (draw is None or type(draw) is int), "Wrong P4 scope")
    key = version_key(condition,draw)
    pin = root/"pins"/f"{key}.json"
    receipt = read(pin)
    need(receipt["state"] == "sealed" and receipt["rules"] == RULE_PIN and
         receipt["pairs"] == TEST and receipt["version"] == key and
         receipt["reader"] == sha(__file__), "Recovery pin mismatch")
    seen = set()
    for index, digest in enumerate(receipt["chunks"]):
        arrays = load_arrays(root/"sealed"/key/f"{index:04d}.npz",digest,fields(condition))
        n = min(BATCH, SIZES["test"]-index*BATCH)
        need(n>0 and all(len(v)==n for v in arrays.values()),f"Bad P4 size {key}")
        for j in range(n):
            row = {k: v[j].item() if v[j].ndim == 0 else v[j] for k,v in arrays.items()}
            need(row["token"] not in seen,"Duplicate P4 identity")
            seen.add(row["token"])
            row.setdefault("A",None)
            yield row
    need(len(seen)==receipt["count"]==SIZES["test"] and receipt["tokens"]==fingerprint(sorted(seen)),
         "Incomplete P4 handoff")


def verify_gap(z, outcome, xoff, source):
    """独立核对双侧线性权重、单侧复制和无端点保留。"""
    loc = tuple(outcome["idx"][:,1:].T)
    t,p,j = loc
    sides = outcome["endpoints"]
    present = sides >= 0
    take = present.any(1)
    need(np.array_equal(outcome["written"],take) and
         np.array_equal(outcome["M_remain"], z["explicit_missing"] & ~outcome["write"]) and
         np.array_equal(outcome["post_valid"],z["observed"] | outcome["write"]),
         "Recovery state mismatch")
    points = np.zeros((len(t),2,2))
    i,k = np.nonzero(present)
    points[i,k] = source[sides[i,k],p[i],j[i]]
    w = present.astype(float)
    which = present.all(1)
    left,right = sides[which].T
    w[which,1] = (t[which]-left)/(right-left)
    w[which,0] = 1.-w[which,1]
    expected = (w[...,None]*points).sum(1)
    need(np.array_equal(w,outcome["weights"]) and
         np.array_equal(outcome["coordinates"][~outcome["write"]],xoff[~outcome["write"]]) and
         np.allclose(expected[take],outcome["coordinates"][loc][take],atol=1e-10,rtol=1e-12),
         "Invalid recovery position or weight")


def predict_window(obs,z,sor,paired):
    """传入本片段完整 PAD 与 SCG。端点先验引用观测，保留无端点与未写回。"""
    from .scoring import rmfm, rmfm_counts
    token=obs["token"]
    need(token==sor["token"]==str(z["token"].item()) and str(z["scheme"].item())=="B"
         and np.array_equal(obs["frames"],z["source_frames"])
         and np.array_equal(obs["persons"],z["persons"])
         and np.array_equal(obs["xy"],z["raw"])
         and np.array_equal(obs["observed"],z["observed"])
         and np.array_equal(obs["occupied"],z["occupied"]), "Misaligned P4 member")
    xoff, accepted = sor["xoff"], sor["accepted"]
    b = ofmr.recover(z,xoff,accepted,"M-B")
    verify_gap(z,b,xoff,xoff)
    value = dict(token=token,xoff=xoff,accepted=accepted,alarm=full_alarm(z),B=b["coordinates"],
                 post_valid=b["post_valid"],remaining=b["M_remain"],write=b["write"],
                 left=z["left_frame"], right=z["right_frame"],filled=z["filled"],
                 skip=bool(z["reject"]),ball_hash=bits(obs["ball"]))
    w = value["right_weight"] = np.zeros_like(z["observed"],dtype=np.float64)
    w[tuple(b["idx"][:,1:].T)] = b["weights"][:,1]
    if paired:
        a = ofmr.recover(z,xoff,accepted,"M-A")
        verify_gap(z,a,xoff,z["raw"])
        check=ofmr.compare_recovery(a,b)
        need(not (check["changed"] & ~check["used_modified"]).any(),"Fill moved without endpoint change")
        value["A"]=a["coordinates"]
    empty=z["explicit_missing"].all(0)
    if empty.any():
        need(value["skip"] and not value["alarm"].any() and value["remaining"][:,empty].all()
             and (value["left"][:,empty]==-1).all() and (value["right"][:,empty]==-1).all(),
             "No-endpoint propagation")
    d,tensors,value["feature_hashes"]=render(value,obs,inspect=True)
    rmfm_counts.finite_identity(d)
    inspection=rmfm.audit(d["pre"],d["post"],d["remaining"],d["occupied"])
    need(inspection["ok"],"Table 57 failure")
    value["table57"]=np.array([[v[k] for k in ("total","violations","unavailable")]
                               for v in inspection["checks"].values()],dtype=np.int32)
    value["counts"]=np.stack([np.asarray(inspection[k]).reshape(-1)
                              for k in ("defined","dependent","changed")]).astype(np.int32)
    pre,post=d["pre"],d["post"]
    wide=np.abs(pre-post)>EPS
    narrow=np.abs(pre.astype(np.float32).astype(float)-post.astype(np.float32).astype(float))>EPS
    value.update(changed_wide=int(wide.sum()),changed_narrow=int(narrow.sum()),
                 only_wide=int((wide & ~narrow).sum()),only_narrow=int((~wide & narrow).sum()))
    need(value["counts"][2].sum()==value["changed_wide"] and
         value["counts"][0].sum()==int(obs["occupied"].sum())*5472,
         "Defined scalar counts")
    return value
