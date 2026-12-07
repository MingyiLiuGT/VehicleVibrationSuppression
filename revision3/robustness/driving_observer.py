"""Four-state driving predictor with timestamp-consistent velocity innovation."""
from reference_observer import VelocityObserver
from collections import deque
import numpy as np

class DrivingObserver(VelocityObserver):
    def __init__(self,mass,initial,wheel_scale=.1,delay=0):
        super().__init__(mass,initial,'robust',wheel_scale=wheel_scale)
        if int(delay)!=delay or delay<0:raise ValueError('Delay must be a nonnegative integer number of samples.')
        self.delay=int(delay);self.lag=self.x.copy();self.inputs=deque();self.k=0
    def update(self,u,road,velocity):
        if not self.delay:return super().update(u,road,velocity)
        self.inputs.append((float(u),float(road)))
        if self.k>=self.delay:
            old_u,old_r=self.inputs.popleft()
            self.lag=self.a@self.lag+self.b*old_u+self.e*old_r+self.l@(velocity-self.C@self.lag)
        self.x=self.lag.copy()
        for past_u,past_r in self.inputs:self.x=self.a@self.x+self.b*past_u+self.e*past_r
        self.k+=1
