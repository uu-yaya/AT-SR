"""Score predictions after the complete manifest is sealed, on the common valid roster."""
from .context import CFG, COORD, INPUT, MATRIX, N, PRED, RECEIPT, RUN, SCORE, SCORE_RECEIPTS, arms, bound, csv, mapped, need, now, np, os, read, save, sha, table, verify_files, video_ids
from pathlib import Path
from collections import defaultdict

from .metrics import measures, paired

def verify_seal():
    bound("score")
    seal=read(PRED/"predictions_frozen.json")
    need(seal["inputs"]==sha(RECEIPT/"inputs_frozen.json") and seal["coordinates"]==sha(RECEIPT/"coordinates_frozen.json"),"Inputs/coordinates changed after prediction")
    provenance = RUN/"authorization.json" if (RUN/"authorization.json").exists() else RECEIPT/"inputs_frozen.json"
    need(seal["provenance"] == sha(provenance), "运行来源指纹")
    need(set(seal["versions"]) == set(MATRIX), "预测版本集合不全")
    material = read(RECEIPT/"inputs_frozen.json")
    verify_files(INPUT, {n: material["files"][n] for n in ("roster.json", "ball.npy")})
    for v,h in seal["versions"].items():
        home=PRED/v
        need(sha(home/"READY.json")==h,"Version seal")
        vr=read(home/"READY.json")
        need(vr["methods"] == arms(v) and vr["n"] == N, "冻结方法或样本数不符")
        for method in arms(v):
            logits, pred, valid = (mapped(home/method/(key+".npy")) for key in ("logits","pred","valid"))
            need(logits.shape == (N,8) and valid.shape == pred.shape == (N,) and
                 np.isfinite(logits[valid]).all() and np.array_equal(logits[valid].argmax(1), pred[valid]) and
                 (pred[~valid] == -1).all(), "预测类别与冻结 logits 不符")
        need(all(sha(home/p)==k for p,k in vr["files"].items()),"Frozen predictions changed")
    return seal

def joined():
    seal=verify_seal()
    names=read(INPUT/"roster.json")
    videos=np.asarray([int(n.split("-")[0]) for n in names])
    first_access=now()
    label_path = Path(os.environ["ATSR_SCORE_LABELS"])
    with label_path.open(encoding="utf-8-sig") as stream:
        entries = list(csv.DictReader(stream))
    need([r["sample"] for r in entries] == names, "标签行序与已冻结身份不一致")
    labels = np.asarray([int(r["label"]) for r in entries], dtype=np.int64)
    need(np.all((labels >= 0) & (labels < 8)), "类别超出冻结的八类映射")
    classes = CFG["model"]["class_order"]
    ok=np.ones(N,bool); exclusions=[]
    for v in MATRIX:
        for a in arms(v):
            valid=mapped(PRED/v/a/"valid.npy")
            ok &= valid
            for i in np.flatnonzero(~valid):
                exclusions.append(dict(version=v,method=a,row=int(i),sample=names[i],reason="nonfinite model input/window"))
    np.save(SCORE/"common_valid.npy",ok)
    save(SCORE/"label_join.json",dict(opened=first_access,predictions_frozen_at=seal["at"],
        freeze_sha256=sha(PRED/"predictions_frozen.json"),label_sha256=sha(label_path),joined_label_rows=len(names),
        official_common_valid=int(ok.sum()),excluded=exclusions,class_order=classes,roster_sha256=sha(INPUT/"roster.json")))
    table(SCORE/"scored_roster.csv",[dict(row=i,sample=n,video=int(videos[i]),label=int(labels[i]),common_valid=int(ok[i])) for i,n in enumerate(names)])
    return names,videos,labels,ok

def means(rows,fields,metrics):
    groups=defaultdict(list)
    for r in rows: groups[tuple(r[k] for k in fields)].append(r)
    output=[]
    for key,values in groups.items():
        row=dict(zip(fields,key)); row["draws"]=len(values)
        for metric in metrics:
            x=[r[metric] for r in values if r[metric] is not None]
            valid=len(x)==len(values)
            for suffix,fn in (("mean",np.mean),("min",min),("max",max)):
                row[metric+"_"+suffix]=float(fn(x)) if valid else None
        output.append(row)
    return output

def run():
    names,vid,y,ok=joined()
    videos=video_ids()
    ref=mapped(PRED/"P0/P0_Ref/pred.npy").astype(int)
    groups=[]; byvideo=[];byclass=[];cms=[];flips=[];flipvid=[];flipclass=[];summaries=[];samplepairs=[]
    for v,r in MATRIX.items():
        c=r["condition"]; d=int(r["draw"]); header=dict(condition=c,draw=d,version=v)
        methods=arms(v)
        preds={a:mapped(PRED/v/a/"pred.npy").astype(int) for a in methods}
        for a,p in preds.items():
            h={**header,"method":a}
            abs_,cm=measures(y[ok],p[ok])
            groups.append({**h,"valid_before_intersection":int(mapped(PRED/v/a/"valid.npy").sum()),**abs_})
            for g in videos:
                sel=ok&(vid==g)
                s,_=measures(y[sel],p[sel]);byvideo.append({**h,"video":g,**s})
            for cls in range(8):
                n=int(cm[cls].sum())
                byclass.append({**h,"class_id":cls,"activity":CFG["model"]["class_order"][cls],"support":n,"correct":int(cm[cls,cls]),"recall_pct":100*int(cm[cls,cls])/n if n else None})
                for out in range(8):
                    count=int(cm[cls,out])
                    cms.append({**h,"true":cls,"predicted":out,"count":count,"true_support":n,"row_pct":100*count/n if n else None})
            for i in range(N):
                summaries.append((v,a,i,names[i],int(vid[i]),int(y[i]),int(p[i]),int(ok[i])))
        for a in dict.fromkeys([*methods,"P0_Ref"]):
            if a=="Full":continue
            p=ref if a=="P0_Ref" else preds[a];q=preds["Full"]
            h={**header,"baseline":a,"candidate":"Full"}
            def one(s):
                f=paired(y[s],p[s],q[s])
                pa,_=measures(y[s],p[s]);qa,_=measures(y[s],q[s])
                return {**f,"delta_mpca_pp":qa["mpca_pct"]-pa["mpca_pct"] if qa["mpca_pct"] is not None else None}
            flips.append({**h,**one(ok)})
            for g in videos: flipvid.append({**h,"video":g,**one(ok&(vid==g))})
            for j in range(8):flipclass.append({**h,"class_id":j,**one(ok&(y==j))})
            for i in np.flatnonzero(ok&(p!=q)):
                samplepairs.append((v,a,i,names[i],int(y[i]),int(p[i]),int(q[i]),
                  "wrong_to_correct" if q[i]==y[i] else "correct_to_wrong" if p[i]==y[i] else "wrong_to_different_wrong"))
        print("Recognition",v,"complete",flush=True)
    def tuples(filename,header,rows):
        import gzip
        with gzip.open(SCORE/filename,"wt",newline="") as f:
            w=csv.writer(f);w.writerow(header.split());w.writerows(rows)
    tuples("scored_predictions.csv.gz","version method row sample video true_class prediction common_valid",summaries)
    tuples("changed_predictions.csv.gz","version baseline row sample true_class baseline_prediction Full_prediction change",samplepairs)
    for name,rows in (("recognition_draw",groups),("recognition_video",byvideo),("recognition_class",byclass),("confusion",cms),
        ("paired_draw",flips),("paired_video",flipvid),("paired_class",flipclass),
        ("recognition_condition",means(groups,["condition","method"],["accuracy_pct","mpca_pct","correct"])),
        ("class_condition",means(byclass,["condition","method","class_id","activity"],["recall_pct","correct"])),
        ("paired_condition",means(flips,["condition","baseline","candidate"],["delta_accuracy_pp","delta_mpca_pp","wrong_to_correct","correct_to_wrong","both_correct","both_wrong","wrong_to_different_wrong","prediction_changed","prediction_unchanged","net_correct"]))):
        table(SCORE/(name+".csv"),rows)
    need(len(groups)==164 and len(cms)==164*64 and len(summaries)==164*N,"Recognition matrix counts")
    save(SCORE_RECEIPTS/"recognition.json",{"at":now(),"pred_sha256":sha(PRED/"predictions_frozen.json"),
        "full_matrix":len(groups),"common_n":int(ok.sum()),"sample_predictions":len(summaries),"contrasts_with_draws":len(flips),
        "data_files":{p.name:sha(p) for p in SCORE.iterdir() if p.is_file() and p.name in
        ["scored_roster.csv","common_valid.npy","label_join.json","scored_predictions.csv.gz","changed_predictions.csv.gz","recognition_draw.csv","recognition_video.csv","recognition_class.csv","confusion.csv","paired_draw.csv","paired_video.csv","paired_class.csv","recognition_condition.csv","class_condition.csv","paired_condition.csv"]}})
if __name__=="__main__":run()
