"""Unmodified R1 functions from code/recognition_features.py; see r2c4/sources.py."""
import numpy as np


def require(valid,message):
    if not valid:raise ValueError(message)


def four_streams(human,ball,remain,graph):
    """Produce official J,V,B,M; XY-absent nodes in the original empty person slots are not marked missing."""
    h=np.asarray(human,dtype=np.float64)
    ball=np.asarray(ball)
    require(h.ndim==5 and h.shape[1:]==(20,12,17,2) and ball.shape==(len(h),20,2),"人体或球的维度不正确")
    require(np.isfinite(h).all() and np.isfinite(ball).all(),"不可识别非有限骨架")
    nodes=np.empty((len(h),20,12,18,2),dtype=np.float64)
    nodes[:,:,:,:17]=h
    nodes[:,:,:,17]=ball[:,:,None,:]
    vec=nodes.reshape(len(h),20,216,2).transpose(0,3,1,2)
    centers=np.asarray(graph.center);parents=np.asarray(graph.connect_joint)
    require(centers.shape==parents.shape==(216,) and min(centers)>=0 and min(parents)>=0,"不是固定的12人含球图")
    f=np.zeros((len(h),4,4,20,216),dtype=np.float64)
    f[:,0,:2]=vec;f[:,0,2:]=vec-vec[:,:,:,centers]
    bone=f[:,2,:2]
    bone[:]=vec-vec[:,:,:,parents]
    for offset,channels in [(1,slice(0,2)),(2,slice(2,4))]:
        f[:,1,channels,:-2]=vec[:,:,offset:18+offset]-vec[:,:,:18]
        f[:,3,channels,:-2]=bone[:,:,offset:18+offset]-bone[:,:,:18]
    mag=np.sqrt(bone[:,0]**2+bone[:,1]**2)+.0001
    f[:,2,2:]=np.arccos(bone/mag[:,None])
    if remain is not None:
        m=np.asarray(remain)
        require(m.dtype==bool and m.shape==h.shape[:-1],"R0 缺失掩码不符")
        if m.any():
            expanded=np.zeros(nodes.shape[:-1],dtype=bool)
            expanded[:,:,:,:17]=m
            missing=expanded.reshape(len(h),20,216)
            fmask=missing|missing[:,:,parents]
            np.copyto(f[:,0,:2],0.,where=missing[:,None])
            np.copyto(f[:,0,2:],0.,where=(missing|missing[:,:,centers])[:,None])
            np.copyto(f[:,2,:2],0.,where=fmask[:,None])
            np.copyto(f[:,2,2:],np.arccos(0.),where=fmask[:,None])
            for offset,channels in [(1,slice(0,2)),(2,slice(2,4))]:
                np.copyto(f[:,1,channels,:18],0.,where=(missing[:,:18]|missing[:,offset:18+offset])[:,None])
                np.copyto(f[:,3,channels,:18],0.,where=(fmask[:,:18]|fmask[:,offset:18+offset])[:,None])
    return f[...,None]
