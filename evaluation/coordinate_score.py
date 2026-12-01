"""Point-level coordinate scoring, using the clean HRNet trajectories only after prediction freeze."""
from .context import COORD, INPUT, MATRIX, N, PRED, RAW_METHODS, RECEIPT, SCORE, SCORE_RECEIPTS, STATE_SHAPE, TRUTH
from .context import arms, bound, mapped, need, now, np, observed, os, raw, read, save, sha, table, video_ids
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
from .metrics import reference_scale
from .recognition_score import means

def ratio(k,n):
    return 100*k/n if n else None

def distribution(values):
    x=np.asarray(values)
    finite=x[np.isfinite(x)]
    if len(finite):
        med,hi,hi2=np.percentile(finite,[50,90,95])
        return dict(n=len(x),scored=len(finite),unscored=len(x)-len(finite),mean=float(finite.mean()),median=float(med),p90=float(hi),p95=float(hi2))
    return dict(n=len(x),scored=0,unscored=len(x),mean=None,median=None,p90=None,p95=None)

def evaluate(v):
    bound("score")
    matrix=MATRIX[v]; condition=matrix["condition"]; draw=int(matrix["draw"])
    material=read(RECEIPT/"inputs_frozen.json")
    need(sha(TRUTH/"reference.npy")==material["truth"]["reference.npy"],"Scoring reference changed")
    clean=mapped(TRUTH/"reference.npy");xy=raw(v)
    orig=COORD/v; receipt=read(orig/"READY.json")
    need(sha(orig/"READY.json")==read(RECEIPT/"coordinates_frozen.json")["versions"][v] and
         all(sha(orig/p)==k for p,k in receipt["files"].items()) and sha(INPUT/(v+".npy"))==material["files"][v+".npy"],"Frozen coordinates and sources")
    npts=STATE_SHAPE
    missing=np.zeros(npts,bool);hit=np.zeros_like(missing)
    if draw:
        path=TRUTH/f"s{draw}.npz"
        need(sha(path)==material["truth"][path.name],"Injection manifest hash")
        with np.load(path,allow_pickle=False) as meta:
            if matrix["missing"]!="none":missing=meta[matrix["missing"]]
            if int(matrix["offset_L"]):hit=np.any(meta["weighted"]!=0,axis=-1)
    admitted=mapped(orig/"valid.npy")
    obs=mapped(orig/"observed.npy"); explicit=mapped(orig/"explicit.npy"); remain=mapped(orig/"remain.npy")
    domain=np.zeros((1,20,1,1),bool);domain[:,2:18]=True
    need(not (hit&missing).any() and not (hit&~obs).any() and not (missing&~explicit).any(),"Scoring truth alignment")
    baseline_valid=observed(clean)
    for start in range(0,N,64):
        sl=slice(start,start+64)
        valid=admitted[sl,None,None,None]
        observed_change=np.any(xy[sl]!=clean[sl],axis=-1)&valid
        need(np.array_equal(observed_change,(missing[sl]|hit[sl])&valid) and
             np.array_equal(obs[sl]&valid,baseline_valid[sl]&~missing[sl]&valid),"Perturbation truth vs frozen input")
    scale=reference_scale(clean)
    names=read(INPUT/"roster.json")
    vid=np.array([int(n.split("-")[0]) for n in names]); videos=video_ids()
    dirs=tuple(np.nonzero(hit))
    mc=tuple(np.nonzero(missing))
    def at(coords,index):
        x=coords[index];truth=clean[index]
        d=np.linalg.norm(x-truth,axis=1)
        ls=scale[index[0],index[2]]
        norm=np.divide(d,ls,out=np.full_like(d,np.nan),where=np.isfinite(ls)&(ls>0))
        return d,norm
    basepx,basel=at(xy,dirs)
    full=mapped(orig/"Full.npy")
    allrecovered=missing&~remain
    bg=np.asarray(obs)&~hit
    # Every artificial offset stays in the strict denominator even when no write is made.
    rows=[];comparisons=[];byvideo=[]
    for a in arms(v):
        raw_arm=a in RAW_METHODS
        final=xy if raw_arm else mapped(orig/(a+".npy"))
        rem=explicit if raw_arm else remain
        restored=missing&~rem; common=restored&allrecovered
        fp,fl=at(final,dirs)
        mask=tuple(np.nonzero(restored))
        mp,ml=at(final,mask)
        pair=tuple(np.nonzero(common))
        ap,al=at(final,pair);bp,bl=at(full,pair)
        changed=bg&np.any(final!=xy,axis=-1)
        bk=tuple(np.nonzero(changed))
        bpx=np.linalg.norm(final[bk]-xy[bk],axis=1); scales=scale[bk[0],bk[2]]
        bL=np.divide(bpx,scales,out=np.full_like(bpx,np.nan),where=np.isfinite(scales)&(scales>0))
        nbg=int(bg.sum()); nbgi=int((bg&domain).sum())
        base=dict(version=v,condition=condition,draw=draw,method=a)
        absrow=dict(**base,artificial_offsets=int(hit.sum()),changed_offsets=int(np.any(final[dirs]!=xy[dirs],axis=-1).sum()),
            missing_injected=int(missing.sum()),missing_restored=int(restored.sum()),coverage_pct=ratio(int(restored.sum()),int(missing.sum())),
            all_explicit=int(explicit.sum()),remaining_explicit=int(rem.sum()),native_background=nbg,changed_background=len(bpx),
            changed_bg_pct=ratio(len(bpx),nbg),detection_background=nbgi,changed_bg_in_domain=int((changed&domain).sum()),
            changed_bg_in_domain_pct=ratio(int((changed&domain).sum()),nbgi),impacted_windows=int(changed.any(axis=(1,2,3)).sum()))
        packs=(("before_px",basepx),("before_L",basel),("offset_px",fp),("offset_L",fl),
               ("missing_px",mp),("missing_L",ml),("changed_bg_px",bpx),("changed_bg_L",bL))
        for key,values in packs:
            for k,w in distribution(values).items():absrow[key+"_"+k]=w
        rows.append(absrow)
        commonrow=dict(**base,common_restored=len(ap))
        for key,values in (("other_px",ap),("other_L",al),("Full_px",bp),("Full_L",bl),("Full_minus_other_px",bp-ap),("Full_minus_other_L",bl-al)):
            for k,w in distribution(values).items():commonrow[key+"_"+k]=w
        comparisons.append(commonrow)
        vcounts=np.array([[hit[i].sum(),missing[i].sum(),restored[i].sum(),bg[i].sum(),changed[i].sum(),explicit[i].sum(),rem[i].sum()] for i in range(N)],np.int64)
        for vx in videos:
            cv=vcounts[vid==vx].sum(0).tolist()
            t=vid[dirs[0]]==vx; m=vid[mask[0]]==vx
            def finite_mean(arr):
                val=arr[np.isfinite(arr)];return float(val.mean()) if len(val) else None
            byvideo.append(dict(**base,video=int(vx),offsets=cv[0],injected_missing=cv[1],restored=cv[2],background=cv[3],
                changed_background=cv[4],explicit=cv[5],remain=cv[6],offset_px=finite_mean(fp[t]),offset_L=finite_mean(fl[t]),
                missing_px=finite_mean(mp[m]),missing_L=finite_mean(ml[m]),coverage_pct=ratio(cv[2],cv[1]),changed_background_pct=ratio(cv[4],cv[3])))
    print("Point scores",v,flush=True)
    return rows,comparisons,byvideo

def run():
    bound("score")
    workers = int(os.environ.get("ATSR_WORKERS", "2"))
    if workers == 1:
        all_rows = [evaluate(v) for v in MATRIX]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            all_rows = list(pool.map(evaluate, MATRIX))
    rows=[i for group in all_rows for i in group[0]]
    common=[i for group in all_rows for i in group[1]]
    video=[i for group in all_rows for i in group[2]]
    cname="coordinate_condition"; pname="missing_common_condition"
    fields=["artificial_offsets","missing_injected","missing_restored","coverage_pct","all_explicit","remaining_explicit","native_background","changed_background","changed_bg_pct","detection_background","changed_bg_in_domain_pct","changed_bg_px_mean","changed_bg_L_mean","before_px_mean","before_L_mean","offset_L_mean","offset_px_mean","missing_L_mean","missing_px_mean"]
    tables={"coordinate_draw":rows,"coordinate_video":video,"missing_common_draw":common,cname:means(rows,["condition","method"],fields),
        pname:means(common,["condition","method"],["common_restored","other_px_mean","other_L_mean","Full_px_mean","Full_L_mean","Full_minus_other_px_mean","Full_minus_other_L_mean"])}
    for n,r in tables.items():table(SCORE/(n+".csv"),r)
    need(len(rows)==len(common)==164 and len(video)==164*len(video_ids()),"Coordinate coverage")
    save(SCORE_RECEIPTS/"coordinate_scoring.json",{"at":now(),"inputs":sha(RECEIPT/"inputs_frozen.json"),"predictions":sha(PRED/"predictions_frozen.json"),
         "files":{n+".csv":sha(SCORE/(n+".csv")) for n in tables},"methods":len(rows),"all_reference":"pre-perturbation HRNet",
         "offset_denominator":"all available injected points, including undetected and unwritten","background_denominator":"originally observed, not injected with an offset; separate all 20 frames and frames 2 to 17"})
if __name__=="__main__":run()
