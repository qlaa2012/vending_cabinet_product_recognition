"""Variable-dt center/velocity Kalman filter, in source-video pixel coordinates."""
import math
import numpy as np


def box_center(box): return np.asarray([(box[0]+box[2])/2,(box[1]+box[3])/2],dtype=float)


class MotionFilter:
    def __init__(self,box,seconds,image_diagonal,cfg):
        self.cfg=cfg
        self.diagonal=float(image_diagonal)
        self.time=float(seconds)
        self.state=np.r_[box_center(box),[0.,0.]]
        size=max(10.,math.hypot(box[2]-box[0],box[3]-box[1]))
        self.size=np.asarray([box[2]-box[0],box[3]-box[1]],dtype=float)
        self.covariance=np.diag([(size*.25)**2]*2+[(self.diagonal*.25)**2]*2)

    def measurement_covariance(self,box,confidence=1.):
        scale=max(self.diagonal*self.cfg['measurement_noise_diagonal'],
            math.hypot(box[2]-box[0],box[3]-box[1])*.08)
        scale*=1+max(0.,1-confidence)
        return np.eye(2)*scale**2

    def predict(self,seconds):
        dt=float(seconds)-self.time
        if dt<0: raise ValueError('Motion filter cannot run backwards')
        f=np.eye(4); f[0,2]=dt; f[1,3]=dt
        g=np.asarray([[dt*dt/2,0],[0,dt*dt/2],[dt,0],[0,dt]])
        acceleration=self.diagonal*self.cfg['process_acceleration_diagonal']
        x=f@self.state
        p=f@self.covariance@f.T+(g@g.T)*acceleration**2
        return x,p

    def innovation(self,box,seconds,confidence=1.):
        x,p=self.predict(seconds)
        residual=box_center(box)-x[:2]
        s=p[:2,:2]+self.measurement_covariance(box,confidence)
        distance=float(residual@np.linalg.solve(s,residual))
        return distance,float(np.linalg.norm(residual)),x,p

    def update(self,box,seconds,confidence=1.):
        _,_,x,p=self.innovation(box,seconds,confidence)
        r=self.measurement_covariance(box,confidence)
        s=p[:2,:2]+r
        k=np.linalg.solve(s,p[:,:2].T).T
        residual=box_center(box)-x[:2]
        self.state=x+k@residual
        speed=np.linalg.norm(self.state[2:]); cap=self.diagonal*self.cfg['max_speed_diagonals_per_second']
        if speed>cap: self.state[2:]*=cap/speed
        h=np.zeros((2,4)); h[:2,:2]=np.eye(2)
        a=np.eye(4)-k@h
        self.covariance=a@p@a.T+k@r@k.T
        self.covariance=(self.covariance+self.covariance.T)/2
        self.time=float(seconds)
        self.size=.6*self.size+.4*np.asarray([box[2]-box[0],box[3]-box[1]])

    def bbox(self,seconds,width,height):
        x,p=self.predict(seconds)
        size=self.size
        box=np.r_[x[:2]-size/2,x[:2]+size/2]
        box[[0,2]]=np.clip(box[[0,2]],0,width)
        box[[1,3]]=np.clip(box[[1,3]],0,height)
        return [float(v) for v in box],float(np.sqrt(max(np.linalg.eigvalsh(p[:2,:2]).max(),0)))

