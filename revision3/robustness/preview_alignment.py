"""Align the received road vector by its acquisition timestamps.

No true road values or identified delay are consulted. Offset is the timestamp
of the first supplied elevation minus the current control time. Linear endpoint
extrapolation covers the short missing boundary of a shifted finite vector.
"""
import numpy as np
from collections import deque

def align_preview(received,offset_s=0.,dt=.01):
    received=np.asarray(received,dtype=float)
    if offset_s==0.:return received.copy()
    index=np.arange(len(received),dtype=float)-offset_s/dt
    out=np.interp(index,np.arange(len(received)),received)
    left=index<0;right=index>len(received)-1
    out[left]=received[0]+index[left]*(received[1]-received[0])
    out[right]=received[-1]+(index[right]-len(received)+1)*(received[-1]-received[-2])
    return out

class PreviewBuffer:
    """Keep two preceding frames to cover up to 20 ms of leading timestamp offset.

    Missing current-road values are recovered from already received frames,
    never extrapolated backwards from rough future elevations. Only the far
    horizon endpoint may need linear extrapolation for a delayed frame.
    """
    def __init__(self,initial_road=0.,dt=.01):
        self.frames=deque(maxlen=2);self.step=0;self.initial_road=float(initial_road);self.dt=dt
    def align(self,received,offset_s=0.):
        received=np.asarray(received,dtype=float)
        if offset_s==0.:
            out=received.copy();self.frames.append((self.step,out.copy()));self.step+=1
            return out
        out=align_preview(received,offset_s,self.dt)
        start=self.step+offset_s/self.dt;query=self.step+np.arange(len(received))
        missing=query<start-1e-10
        if np.any(missing):
            out[missing]=self.initial_road
            for previous_start,previous in self.frames:
                available=missing&(query>=previous_start-1e-10)&(query<=previous_start+len(previous)-1+1e-10)
                out[available]=np.interp(query[available]-previous_start,np.arange(len(previous)),previous)
        self.frames.append((start,received.copy()));self.step+=1
        return out
