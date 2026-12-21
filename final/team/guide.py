"""Only nudge the ResNet target near a longitudinal stripe."""
import numpy as np


def pressure(frame,margin):
    import cv2
    roi=frame[int(frame.shape[0]*.80):,:,:]
    gray=cv2.resize(cv2.cvtColor(roi,cv2.COLOR_BGR2GRAY),(320,48))
    rows=gray[2:46:5].astype(np.float32)
    mask=rows>np.maximum(105,np.median(rows,axis=1,keepdims=True)+37)
    track=[]
    force={1:0.,-1:0.}
    for row in mask:
        edges=np.flatnonzero(np.diff(np.r_[False,row,False].astype(np.int8)))
        current=[]
        for a,b in edges.reshape(-1,2):
            x=(a+b)*.5
            if not 4<=b-a<=42 or abs(x-160)<4:continue
            side=1 if x<160 else -1
            count=1+max([n for px,s,n in track if s==side and abs(px-x)<=9] or [0])
            current.append((x,side,count))
            if count>=5:
                gap=max(0,160-b if side==1 else a-160)
                force[side]=max(force[side],1.-gap/(320*margin))
        track=current
    return force[1]-force[-1]


def guide_point(control, xy, stripe_pressure):
    c=control.config
    x,y=map(float,xy)
    gain=c['line_gain']
    dx=0.
    if gain>0 and abs(x)<.18 and -1.25<=y<.96:
        p=stripe_pressure
        if abs(p)>.1 and p*x<=.01:
            dx=gain*p*(1.-abs(x)/.18)
            if abs(x)>.035 and x*(x+dx)<0:dx=-x
    return x + dx, y
