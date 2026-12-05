"""Point and body-part temporal gaps from the registered generator."""
import numpy as np


def occupied_slots(coordinates):
    assert coordinates.ndim==5 and coordinates.shape[-2:]==(17,2)
    return np.any(coordinates!=0,axis=(1,3,4))


def unit_count(percent,n_people):
    assert isinstance(percent,int) and isinstance(n_people,(int,np.integer))
    return max(1,(percent*int(n_people)*5+50)//100)


def generate_mask(coordinates,condition,seed,parts):
    n,t,m,j,c = coordinates.shape
    assert t==20 and j==17 and c==2
    assert len(parts)==5
    occupied=occupied_slots(coordinates)
    mask=np.zeros((n,t,m,j),dtype=bool)
    rng=np.random.default_rng(seed)
    per_clip_units=np.zeros(n,dtype=np.int64)
    if condition['mode']=='S':
        eligible=np.broadcast_to(occupied[:,None,:,None],mask.shape)
        # 空槽位不占用抽样序列，也不会被注入。
        mask[eligible]=rng.random(int(eligible.sum())) < condition['percent']/100
    elif condition['mode']=='P':
        length=condition['length']
        assert isinstance(length,int) and 1<=length<=15
        for i in range(n):
            people=np.flatnonzero(occupied[i])
            if not len(people):
                continue
            count=unit_count(condition['percent'],len(people))
            per_clip_units[i]=count
            selected=rng.choice(len(people)*5,size=count,replace=False)
            for unit in selected:
                person=int(people[unit//5]); part=parts[unit%5]
                start=int(rng.integers(0,t-length+1))
                mask[i,start:start+length,person,part]=True
    else:
        raise ValueError(condition['mode'])
    return mask,{'occupied_people':occupied.sum(axis=1), 'units_per_clip':per_clip_units}
