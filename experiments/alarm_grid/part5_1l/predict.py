"""按已封存模型串行推理。公开特征最多预取三轮，33 组全部封存后另行评分。"""
import gzip
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from hashlib import sha256

from filelock import FileLock
import numpy as np
import torch
from utils.io import bits, need, read, sha, now
from utils.experiment import formal_predict as pred, grid_supplement as su
from utils.experiment.pad_contract import checked_json
from inputs import N, WORK, METHODS, CFG, CONFIG, DRAWS, PLAN, ROOT, publish, verify, fingerprint
import prepare

JOBS=[(k,d) for k in PLAN['order_bp'] for d in DRAWS]


def folder(k,d):
    return WORK/f'bp{k:03d}-{d}'


def model(x):
    device=pred.settings()
    audit=checked_json(x/'p5-audit.json',su.P5)
    net,stamp=pred.restore(x/'t4'/su.transfer.REAL/'inference',audit['identity_sha256'],audit['model_state'])
    need(audit['epoch']==41 and audit['model_sha256']==read(su.DEST/'training.json')['model'],
         'Wrong checkpoint')
    return net,stamp,device,audit['model_sha256']


def control(x,net):
    out,a,t,idx=su.base(x,50)
    su.setup(t,a)
    tokens,arrays=prepare.control_batch(x,out,idx,1,t)
    final=read(su.DEST/'final.json')
    review=checked_json(su.DEST/'bp050/review.json',final['reviews']['bp050'])
    name='network-output/final.json'
    ref=checked_json(su.DEST/'bp050'/name,review['verified_files'][name])
    pins={}
    for m,data in arrays.items():
        tag=m+':C6:1'
        pin=ref['pins'][tag]
        doc=checked_json(out/'network-output'/(fingerprint(tag)+'.json'),pin)
        with pred.only(x/'pairs/test/public.json'):
            got=pred.run(net,tokens,torch.from_numpy(data))
        need(all(got[f]==doc[f][:len(got[f])] for f in ['rows','inputs','physical_input']),
             'C6 inference replay failed: '+m)
        pins[m]=pin
    print(now(),'C6 control 112/112 exact scores and inputs',flush=True)
    return pins


def arm(x,net,k,d):
    dest=folder(k,d)
    ready=read(dest/'ready.json')
    out,_,tau,_=su.base(x,k)
    need(ready['bp']==k and ready['draw']==d and ready['tau']==tau and
         ready['code']==sha(prepare.__file__) and ready['plan']==sha(CONFIG) and
         ready['trace']==sha(dest/'trace.gz') and ready['inputs']==sha(WORK/'inputs.json'),
         'Feature origin drift')
    with gzip.open(dest/'trace.gz','rt') as log:
        tokens=[r['token'] for r in json.load(log)]
    identity=checked_json(WORK/f'input-{d}/sealed.json',read(WORK/'inputs.json')['inputs'][str(d)])
    need(tokens==[r['token'] for r in identity['records']], 'Clip order')
    path=dest/'features.bin'
    pins={}
    data=None
    for j,m in enumerate(METHODS):
        saved=dest/f'pred-{j}.json'
        if not saved.exists():
            if data is None:
                data=np.memmap(path,dtype=np.float32,mode='c',shape=prepare.SHAPE)
            arr=data[j]
            need(sha256(arr).hexdigest()==ready['features'][m],'Bad features')
            expected=[bits(v) for v in arr]
            batches=[bits(pred.pad(torch.from_numpy(arr[i:i+16])).numpy()) for i in range(0,N,16)]
            with pred.only(x/'pairs/test/public.json'):
                result=pred.run(net,tokens,torch.from_numpy(arr))
            need(result['inputs']==expected and result['physical_input']==batches and
                 sha256(arr).hexdigest()==ready['features'][m], 'Changed physical input')
            temp=dest/f'new-{j}.json'
            if temp.exists():
                temp.unlink()
            publish(temp,dict(method=m,origin=sha(dest/'ready.json'),**result))
            temp.chmod(0o400)
            temp.rename(saved)
            print(now(),k,d,m,'sealed',flush=True)
        doc=read(saved)
        scores=np.array([r['scores'] for r in doc['rows']])
        need(doc['method']==m and doc['origin']==sha(dest/'ready.json') and
             [r['member'] for r in doc['rows']]==tokens and len(doc['inputs'])==N and
             scores.shape==(N,8) and np.isfinite(scores).all() and len(doc['physical_input'])==84 and
             [r['prediction'] for r in doc['rows']]==scores.argmax(1).tolist(), 'Sealed output drift')
        pins[m]=sha(saved)
    pin=publish(dest/'seal.json',dict(pins=pins,origin=sha(dest/'ready.json'),
                run=sha(WORK/'run.json'),bp=k,draw=d))
    # 限于本次创建的可再生 FP32 特征文件。保留每片段、每批和整组摘要。
    path.unlink(missing_ok=True)
    return pin


def main(x):
    verify(x)
    net,stamp,device,model_sha=model(x)
    setup=dict(plan=sha(CONFIG),model=model_sha,epoch=41,device=device,selection=CFG['selection'],
               sources={p:sha(ROOT/p) for p in ('inputs.py','prepare.py','predict.py')},
               inputs=sha(WORK/'inputs.json'),control=control(x,net))
    run_pin=publish(WORK/'run.json',setup)
    pending={}
    sealed={}
    try:
        for i,job in enumerate(JOBS):
            for k,d in JOBS[i:i+3]:
                target=folder(k,d)
                if (target/'ready.json').exists() or (k,d) in pending:
                    continue
                target.mkdir(exist_ok=True)
                need(shutil.disk_usage(WORK).free>8*1024**3,'Insufficient scratch space')
                with (target/'log').open('a') as log:
                    pending[k,d]=subprocess.Popen([sys.executable,'-Bu',str(ROOT/'prepare.py'),
                        str(x),str(k),str(d),str(target)],stdout=log,stderr=subprocess.STDOUT)
            if job in pending:
                pending.pop(job).wait()
            target=folder(*job)
            need((target/'ready.json').exists(),f'Preparation failed, see {target}/log')
            sealed[target.name]=arm(x,net,*job)
            need(pred.snapshot(net)==stamp,'Model changed')
            print(now(),'complete',i+1,'of',len(JOBS),flush=True)
    finally:
        for proc in pending.values():
            proc.wait()
    need(len(sealed)==33 and all(sha(ROOT/p)==h for p,h in setup['sources'].items()),'Code drift')
    print('seal',publish(WORK/'sealed.json',dict(groups=sealed,run=run_pin,versions=231,n=N)))


if __name__=='__main__':
    os.umask(0o077)
    with FileLock(WORK/'prediction.lock',timeout=0):
        main(Path(sys.argv[1]).resolve())
