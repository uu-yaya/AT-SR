"""独立补测。仅核对和组合 Formal 已验收的公开观测。"""
from pathlib import Path
import sys
import numpy as np
from utils.io import bits, need, read, sha
from utils.experiment import formal_pairs as pairs, grid_supplement as su
from utils.experiment.grid_entry import PLAN, publish
from utils.experiment.inputs.build import fingerprint
from utils.experiment.pad_contract import checked_json

ROOT = Path(__file__).resolve().parent
WORK = ROOT / 'workdir'
RESULT = ROOT / 'results'
CONFIG = ROOT / 'plan.json'
CFG = read(CONFIG)
K = CFG['condition']
LEVELS = CFG['levels_bp']
DRAWS = CFG['draws']
METHODS = CFG['methods']
N = CFG['clips']


def verify(x):
    delivery = checked_json(su.DEST / 'delivery.json', CFG['delivery'])
    need(all(sha(su.DEST / f) == h for f,h in delivery['files'].items()), 'Original delivery drift')
    choice = checked_json(su.DEST / 'selection.json', CFG['selection'])
    need(choice['selected_bp'] == 150 and PLAN['reference_bp'] == 50 and
         LEVELS == PLAN['levels_bp'] == sorted(PLAN['order_bp']) and
         CFG['split']=='test' and not CFG['rerank'] and DRAWS==[1,2,3] and
         CFG['seeds']==PLAN['fixed']['protocol_seeds'] and
         CFG['bootstrap_video_seed']==PLAN['fixed']['bootstrap_video_seed'] and
         CFG['selection']==su.CONF['selection'] and N==su.N and
         len(set(METHODS))==len(METHODS)==7, 'Study plan')
    pin = checked_json(x/'pairs/pins/test.json', su.formal_pad.PAIRS['test'])
    need(pin['state']=='accepted' and pin['public']==sha(x/'pairs/test/public.json'), 'Test pin')


def joined(rows,d):
    clean, part, one, two, both = rows
    for other in rows[1:]:
        need(all(np.array_equal(clean[k],other[k]) for k in
                 ('frames','persons','anchor','occupied','ball','ball_frames')), 'Inconsistent sources')
    ok = clean['observed']
    valid = part['observed']
    need(np.array_equal(valid,both['observed']) and not (valid & ~ok).any()
         and all(np.array_equal(ok, r['observed']) for r in [one,two]), 'Masks')
    miss = ok & ~valid
    moved = (one['xy'] != clean['xy']).any(-1)
    need(not (moved & ~valid).any() and np.array_equal(moved,(two['xy'] != clean['xy']).any(-1))
         and np.allclose(two['xy']-clean['xy'],2*(one['xy']-clean['xy']),atol=1e-9,rtol=0),
         'Offset mismatch or overlap')
    for ref,masked in [(clean,part),(two,both)]:
        expect=ref['xy'].copy()
        expect[miss]=0
        need(np.array_equal(expect,masked['xy']), 'C2/C6 mask replay')
    xy=one['xy'].copy()
    xy[miss]=0
    token=fingerprint([K,d,one['token'],part['token'],bits(xy),bits(valid)])
    obs=dict(one,token=token,xy=xy,observed=valid)
    return obs,dict(token=token,c2=part['token'],c3=one['token'],c6=both['token'],
                    xy=bits(xy),valid=bits(valid),ball=bits(one['ball']),offsets=int(moved.sum()),
                    missing=int(miss.sum()))


def build(x,d):
    folder=WORK/f'input-{d}'
    folder.mkdir(exist_ok=True,parents=True)
    versions=('C0','C2','C3','C4','C6')
    streams=[pairs.iter_public(x/'pairs','test',c,d if c!='C0' else None) for c in versions]
    records=[]
    chunk=[]
    files=[]
    for rows in zip(*streams,strict=True):
        obs,trace=joined(rows,d)
        records.append(trace)
        chunk.append(obs)
        if len(chunk)==pairs.BATCH or len(records)==N:
            path=folder/f'{len(files):04d}.npz'
            data={k:np.asarray([o[k] for o in chunk]) for k in pairs.PUBLIC}
            if not path.exists():
                with path.open('xb') as f:
                    np.savez_compressed(f,**data)
            restored=pairs.load_arrays(path,sha(path),pairs.PUBLIC)
            need(all(np.array_equal(data[k],restored[k]) for k in data), 'Public replay')
            files.append(sha(path))
            chunk=[]
    need(len(records)==len({r['token'] for r in records})==N and not chunk,'Incomplete')
    meta=dict(files=files,records=records,draw=d,source=su.formal_pad.PAIRS['test'],
              offsets=sum(r['offsets'] for r in records),missing=sum(r['missing'] for r in records))
    print('public',d,len(records),meta['offsets'],meta['missing'],flush=True)
    return publish(folder/'sealed.json',meta)


def public(d):
    index=read(WORK/'inputs.json')
    need(index['plan']==sha(CONFIG) and index['code']==sha(__file__), 'Input code drift')
    folder=WORK/f'input-{d}'
    seal=checked_json(folder/'sealed.json',index['inputs'][str(d)])
    i=0
    for b,digest in enumerate(seal['files']):
        dat=pairs.load_arrays(folder/f'{b:04d}.npz',digest,pairs.PUBLIC)
        for j in range(len(dat['xy'])):
            row={k:v[j].item() if v[j].ndim==0 else v[j] for k,v in dat.items()}
            ref=seal['records'][i]
            need(row['token']==ref['token'] and bits(row['xy'])==ref['xy'] and
                 bits(row['observed'])==ref['valid'] and bits(row['ball'])==ref['ball'], 'Public drift')
            i+=1
            yield row
    need(i==N,'Incomplete public stream')


if __name__=='__main__':
    x=Path(sys.argv[1]).resolve()
    verify(x)
    publish(WORK/'inputs.json',dict(plan=sha(CONFIG),code=sha(__file__),
                                   inputs={str(d):build(x,d) for d in DRAWS}))
