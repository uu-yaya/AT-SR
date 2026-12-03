"""Materialize all registered coordinate methods from common observations."""
from .context import COORD, INPUT, MATRIX, N, RAW_METHODS, RECEIPT, STATE_SHAPE, XY_SHAPE, CFG, arms, bound, need, new_array, now, np, os, raw, read, save, sha, verify_files
from pathlib import Path
from .methods import window

def version(v):
    bound("coordinates")
    dest=COORD/v
    dest.mkdir(exist_ok=True)
    ready=dest/"READY.json"
    if ready.exists():
        need(all(sha(dest/p)==h for p,h in read(ready)["files"].items()),"Restart coordinate verification")
        return v
    inp=read(RECEIPT/"inputs_frozen.json")["files"][v+".npy"]
    need(inp==sha(INPUT/(v+".npy")),"Input fingerprint")
    x=raw(v)
    repair_arms=[k for k in arms(v) if k not in RAW_METHODS]
    coords={k:new_array(dest/(k+".npy"),XY_SHAPE,np.float64) for k in repair_arms}
    masks={k:new_array(dest/(k+".npy"),STATE_SHAPE,bool) for k in ("observed","explicit","remain")}
    counts=np.zeros((N,6),np.int32)
    valid=np.ones(N,bool)
    for i,row in enumerate(x):
        if not np.isfinite(row).all():
            valid[i]=False
            for a in coords.values(): a[i]=row
            for a in masks.values(): a[i]=False
            continue
        values,full,metrics=window(row,"M0-only" in coords,i in (0,17,N-1))
        counts[i]=metrics
        for k,a in coords.items(): a[i]=values[k]
        for k,b in (("observed",full.pad.observed),("explicit",full.pad.explicit_missing),("remain",full.M_remain)):
            masks[k][i]=b
    for a in [*coords.values(),*masks.values()]: a.flush()
    np.save(dest/"valid.npy",valid); np.save(dest/"detection_counts.npy",counts)
    files={p.name:sha(p) for p in sorted(dest.glob("*.npy"))}
    save(ready,dict(version=v,at=now(),files=files,input_sha256=inp,rows=N,finite_rows=int(valid.sum()),
         methods=repair_arms,release_config=CFG["release"]["config_sha256"],code_sha256=sha(Path(__file__)),
         candidate_identity="same frozen Full candidate object for Full and without gate; independently regenerated at rows 0, 17, 1336",
         endpoint_identity_checked_all_windows=True,candidate_recheck_rows=sorted({i for i in (0,17,N-1) if i < N}),
         count_columns=["alarms","available_O_FB","accepted_Full","fallback_O0","accepted_ablated_O0","PAD_rejection_code"]))
    print(now(),v,"repaired",int(valid.sum()),"rows",flush=True)
    return v

def run():
    from concurrent.futures import ProcessPoolExecutor
    bound("coordinates")
    material = read(RECEIPT / "inputs_frozen.json")
    verify_files(INPUT, material["files"])
    workers = int(os.environ.get("ATSR_WORKERS", "2"))
    if workers == 1:
        for v in MATRIX:
            version(v)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            list(pool.map(version, MATRIX))
    save(RECEIPT / "coordinates_frozen.json", {"versions": {v: sha(COORD/v/"READY.json") for v in MATRIX}, "at": now()})
