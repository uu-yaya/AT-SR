"""单档单轮构建入网特征。所有修复方案只读取公开观测。"""
import gzip
import json
import sys
from pathlib import Path
from hashlib import sha256
import numpy as np
from utils.io import bits, need, sha, now
from utils.experiment import grid_supplement as su
from utils.experiment.pad_contract import checked_json
from inputs import N, METHODS, WORK, CONFIG, public, publish

FV=su.features
SHAPE=(len(METHODS),N,*FV.SHAPE)


def pack(obs,tau,control=None):
    raw,valid,occ,ball=(obs['xy'],obs['observed'],obs['occupied'],obs['ball'][10:30])
    need(np.array_equal(obs['frames'],obs['ball_frames'][10:30]), 'Ball alignment')
    q=su.pipeline.repair_window(raw,observed=valid,occupied=occ)
    p=q.pad
    z=vars(p)
    alarm=su.full_alarm(z)
    need(p.parameters.threshold==tau and p.parameters.profile=='PAD-G' and
         np.array_equal(p.alarm,p.peak & (p.score>tau)), 'Threshold mismatch')
    trace=dict(token=obs['token'],alarm=np.flatnonzero(alarm).tolist(),
               can=np.packbits(p.can).tobytes().hex(),methods={})
    arrays={}

    def add(m,xoff,xy,post,remain):
        a=(FV.reference(raw,valid,ball) if m=='Unrepaired' else
           FV.build_features(xy,post,remain,occ,ball)[1])
        f=np.asarray(a,dtype=np.float32,order='C')
        need(f.shape==FV.SHAPE and np.isfinite(f).all() and
             not ((raw!=xy).any(-1)&valid&~alarm).any(), 'Invalid features or writeback')
        if control is not None:
            old=control['methods'][m]
            need([old[k] for k in ('xoff','final','fp64','features')]==
                 [bits(x) for x in (xoff,xy,a,f)],'C6 replay mismatch '+m)
        if m in (su.FULL,su.NAIVE):
            trace['methods'][m]=dict(alarm_xy=xy[alarm].tolist(),
                changed=int(((np.linalg.norm(xy-raw,axis=-1)>1e-6)&valid).sum()))
        arrays[m]=f

    def recover(m,xoff,take,mode):
        filled=su.ofmr.recover(z,xoff,take,mode)
        add(m,xoff,filled['coordinates'],filled['post_valid'],filled['M_remain'])

    add('Unrepaired',raw,raw,valid,None)
    recover('Miss-Only',raw,np.zeros_like(valid),'M-A')
    direct=su.sor_stage.compute(z,alarm,'O0')
    recover(su.NAIVE,direct['after_offsets'],direct['accepted'],'M-A')
    adj=su._adjacent_gate(z,alarm)
    need(all(np.array_equal(adj[k],direct[k],equal_nan=True) for k in
             ('idx','source','candidate_xy','available','ref_frames','ref_xy')), 'Adjacent candidates')
    recover(su.ITRC,adj['after_offsets'],adj['accepted'],'M-B')
    scg=su.sor_writeback.compute(z,alarm,'O-FB')
    need(np.array_equal(scg['after_offsets'],q.after_offsets) and
         np.array_equal(scg['accepted'],q.offset_accepted), 'SCG disagreement')
    recover(su.SCG,scg['all_after_offsets'],scg['all_accepted'],'M-B')
    recover(su.OFMR,q.after_offsets,q.offset_accepted,'M-A')
    add(su.FULL,q.after_offsets,q.coordinates,q.post_valid,q.M_remain)
    need(list(arrays)==METHODS,'Scope')
    return arrays,trace


def control_batch(x,out,idx,d,tau):
    key=f'C6-{d}'
    root=out/'network-input'/key
    ref=checked_json(root/'seal.json',idx['pins'][key])
    need(sha(root/'trace.jsonl.gz')==ref['trace'] and len(ref['tokens'])==N,'C6 archive')
    samples=[]
    tokens=[]
    stream=su.pairs.iter_public(x/'pairs','test','C6',d)
    with gzip.open(root/'trace.jsonl.gz','rt') as log:
        for i in range(16):
            obs=next(stream)
            tr=json.loads(next(log))
            need(obs['token']==tr['token']==ref['tokens'][i] and bits(obs['xy'])==tr['window']
                 and bits(obs['observed'])==tr['observed'] and bits(obs['ball'][10:30])==tr['ball'],
                 'C6 replay identity')
            arrays,_=pack(obs,tau,tr)
            tokens.append(obs['token'])
            samples.append(arrays)
    return tokens,{m:np.stack([s[m] for s in samples]) for m in METHODS}


def generate(x,k,d,scratch):
    out,alpha,tau,idx=su.base(x,k)
    su.setup(tau,alpha)
    _,sample=control_batch(x,out,idx,d,tau)
    control={m:bits(a) for m,a in sample.items()}
    print(now(),'C6',k,d,'16 x 7 feature checks passed',flush=True)
    if scratch is None:
        pack(next(public(d)),tau)
        return
    data=np.memmap(scratch/'features.bin',mode='w+',shape=SHAPE,dtype=np.float32)
    traces=[]
    hashes={m:sha256() for m in METHODS}
    for i,obs in enumerate(public(d)):
        arrays,trace=pack(obs,tau)
        traces.append(trace)
        for j,m in enumerate(METHODS):
            data[j,i]=arrays[m]
            hashes[m].update(arrays[m])
    need(len({r['token'] for r in traces})==len(traces)==N,'Bad token count')
    data.flush()
    del data
    with gzip.GzipFile(filename=str(scratch/'trace.gz'),mode='xb',compresslevel=2,mtime=0) as f:
        f.write(json.dumps(traces,separators=(',',':'),allow_nan=False).encode())
    publish(scratch/'ready.json',dict(bp=k,draw=d,tau=tau,code=sha(__file__),plan=sha(CONFIG),
            inputs=sha(WORK/'inputs.json'),control=control,trace=sha(scratch/'trace.gz'),
            features={m:h.hexdigest() for m,h in hashes.items()}))
    print(now(),'ready',k,d,flush=True)


if __name__=='__main__':
    generate(Path(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]),Path(sys.argv[4]) if len(sys.argv)>4 else None)
