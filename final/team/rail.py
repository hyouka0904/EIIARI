"""Near railway crossing sign fallback from two training set crops."""
from pathlib import Path
import numpy as np


def contrast(g):
    import cv2
    smooth=cv2.GaussianBlur(g,(3,3),.8)
    return cv2.subtract(cv2.GaussianBlur(smooth,(0,0),3),smooth)


class RailCheck:
    def __init__(self):
        self.patterns=[]
        self.last=None
        self.candidate=None
        self.hit=None
        self.score=0.

    def match(self,frame):
        import cv2
        if not self.patterns:
            with np.load(str(Path(__file__).with_name('rail_patterns.npz'))) as refs:
                for key in ('a','b'):
                    ref=refs[key]
                    for w in (20,24,29,35):
                        for img in (ref,ref[:,::-1]):
                            self.patterns.append(contrast(cv2.resize(img,(w,int(w*2.25)),interpolation=cv2.INTER_AREA)))
        gray=cv2.resize(cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY),(240,180),interpolation=cv2.INTER_AREA)
        field=contrast(gray)[24:168]
        best=0.,None
        for pattern in self.patterns:
            h,w=pattern.shape
            _,score,_,(x,y)=cv2.minMaxLoc(cv2.matchTemplate(field,pattern,cv2.TM_CCOEFF_NORMED))
            y+=24
            if score>best[0] and gray[y:y+h,x:x+w].mean()>90:
                best=score,(x/240.,y/180.,(x+w)/240.,(y+h)/180.)
        return best

    def check(self,frame,t):
        if self.last is not None and 0<=t-self.last<.12:return self.hit
        previous=self.candidate if self.last is not None and 0<t-self.last<=.45 else None
        self.last=t
        self.score,box=self.match(frame)
        self.candidate=box if self.score>=.64 else None
        self.hit=None
        if self.candidate and previous and max(abs(a-b) for a,b in zip(previous,box))<.09:
            self.hit=dict(class_id=2,confidence=self.score,box=box,template=True)
        return self.hit
