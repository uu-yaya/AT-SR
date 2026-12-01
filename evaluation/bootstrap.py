"""Registered paired video-cluster resampling, with conditional eight-class intervals."""
from .context import CFG, MATRIX, PRED, SCORE, SCORE_RECEIPTS, bound, csv, mapped, need, now, np, save, table, video_ids
from collections import defaultdict

def draws(file):
    with file.open() as f: return list(csv.DictReader(f))

def interval(x):
    if len(x)<2: return (None,None)
    return tuple(map(float,np.quantile(x,[.025,.975])))

def run():
    bound("score")
    need((SCORE_RECEIPTS/"recognition.json").exists(),"Recognition required")
    rr=draws(SCORE/"scored_roster.csv")
    g=np.array([int(r["video"]) for r in rr]);y=np.array([int(r["label"]) for r in rr])
    ok=mapped(SCORE/"common_valid.npy"); vids=video_ids()
    nvid = len(vids)
    spec=CFG["statistics"]["bootstrap"]; n=int(spec["replicates"])
    vidx=np.searchsorted(vids,g)
    support=np.bincount(vidx[ok]*8+y[ok],minlength=nvid*8).reshape(nvid,8)
    def weights(indices): return np.sum(np.eye(nvid,dtype=np.int16)[indices],axis=1)
    idx=np.random.default_rng(spec["seed"]).integers(0,nvid,size=(n,nvid))
    main=weights(idx)
    presence=(support>0).sum(axis=0)
    rare=int(presence.argmin()); present=np.flatnonzero(support[:,rare]>0); absent=np.flatnonzero(support[:,rare]==0)
    def status(w):
        counts=w@support
        return counts,(counts>0).all(axis=1)
    denominators,valid=status(main)
    extra=None
    sensitivity_trigger=float((~valid).mean())>=.05
    if sensitivity_trigger and len(present) and len(absent) and presence.min()>0:
        rng=np.random.default_rng(270020)
        w2=weights(np.column_stack([rng.choice(arr,size=(n,len(arr)),replace=True) for arr in (present,absent)]))
        extra=(w2,*status(w2))
    hold={};ci=[]
    def correct_vc(v,a):
        key=(v,a)
        if key not in hold:
            p=mapped(PRED/v/a/"pred.npy")
            sel=ok&(p==y)
            hold[key]=np.bincount(vidx[sel]*8+y[sel],minlength=nvid*8).reshape(nvid,8)
        return hold[key]
    per_condition=defaultdict(list)
    for row in draws(SCORE/"paired_draw.csv"):
        per_condition[row["condition"],row["baseline"]].append(row)
    for (cond,base),rows in per_condition.items():
        d=np.mean([correct_vc(r["version"],"Full")-correct_vc("P0" if base=="P0_Ref" else r["version"],base) for r in rows],axis=0)
        def sample(w,den,good):
            gain=w@d
            covered = den.sum(1) > 0
            top=100*gain[covered].sum(1)/den[covered].sum(1)
            mpca=100*(gain[good]/den[good]).mean(1)
            return *interval(top),*interval(mpca)
        tl,th,ml,mh=sample(main,denominators,valid)
        out=dict(condition=cond,baseline=base,candidate="Full",draws=len(rows),
            delta_top1_pp=float(np.mean([float(r["delta_accuracy_pp"]) for r in rows])) if ok.any() else None,top1_low=tl,top1_high=th,
            delta_mpca_pp=float(np.mean([float(r["delta_mpca_pp"]) for r in rows])) if presence.min()>0 else None,
            conditional_mpca_low=ml,conditional_mpca_high=mh,n_total=n,n_valid=int(valid.sum()),n_invalid=int((~valid).sum()),
            valid_fraction=float(valid.mean()),invalid_fraction=float((~valid).mean()),sensitivity_trigger=sensitivity_trigger,
            stratified_top1_low=None,stratified_top1_high=None,stratified_mpca_low=None,stratified_mpca_high=None,
            stratified_n_valid=None,stratified_valid_fraction=None)
        if extra:
            out["stratified_top1_low"],out["stratified_top1_high"],out["stratified_mpca_low"],out["stratified_mpca_high"]=sample(*extra)
            out["stratified_n_valid"]=int(extra[2].sum());out["stratified_valid_fraction"]=float(extra[2].mean())
        ci.append(out)
    table(SCORE/"bootstrap.csv",ci)
    missing_by_version={v:[int(i) for i in np.sum(denominators==0,axis=0)] for v in MATRIX}
    arrays={"primary":main,"video_ids":np.array(vids),"class_support_by_video":support}
    if extra:arrays["stratified"]=extra[0]
    np.savez_compressed(SCORE/"bootstrap_draws.npz",**arrays)
    save(SCORE/"bootstrap_design.json",{"repeats":n,"seed":int(spec["seed"]),"n_valid":int(valid.sum()),"n_invalid":int((~valid).sum()),
        "valid_fraction":float(valid.mean()),"missing_class_by_draw_counts":missing_by_version,"all_observed_classes":presence.min()>0 if isinstance(presence.min(),int) else bool(presence.min()>0),
        "least_supported_class":rare,"class_video_support_counts":presence.tolist(),
        "strata_video_ids":[[vids[i] for i in arr] for arr in (present,absent)],"singleton_stratum":min(len(absent),len(present))==1,
        "trigger":sensitivity_trigger,"sensitivity_run":extra is not None,"sensitivity_seed":270020,
        "sensitivity_note":"Fixed-size strata of whole videos; NA when only one stratum exists or an original class is absent.",
        "interpretation":"MPCA intervals are conditional on all eight classes being represented in every draw.","at":now()})
if __name__=="__main__":run()
