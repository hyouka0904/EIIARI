"""離線可測的控制器。預設參數未經實車調校，不代表完賽速度。"""
import math

DEFAULT_CONTROL={'kp':.18,'ki':0.0,'kd':.008,'bias':0.0,'min_speed':.10,'max_speed':.20,
                 'turn_slowdown':.65,'angle_alpha':.35,'slew_per_second':.6,'max_dt':.5}

class SteeringController:
    def __init__(self,config=None):
        self.config=dict(DEFAULT_CONTROL)
        if config:self.config.update(config)
        self.reset()
    def reset(self):
        self.last_time=None;self.angle=0.;self.integral=0.;self.left=0.;self.right=0.;self.rate=0.
    def step(self,xy,now):
        c=self.config
        if len(xy)!=2 or not all(math.isfinite(float(v)) for v in xy):
            self.reset();return 0.,0.,'invalid_prediction'
        x,y=map(float,xy)
        if not (-1.25<=x<=1.25 and -1.25<=y<=1.25):
            self.reset();return 0.,0.,'out_of_range'
        dt=.05 if self.last_time is None else now-self.last_time
        if dt<=0 or dt>c['max_dt']:
            self.reset();return 0.,0.,'stale_frame'
        # 像素目標轉成相對車身方向，避免課堂 (.5-y)/2 在低處目標時變負。
        x=max(-1.,min(1.,x));v=(max(-1.,min(1.,y))+1.)/2.
        if v>=.98:
            self.reset();return 0.,0.,'target_too_close'
        x=math.copysign(max(0.,abs(x)-.035),x)
        raw_angle=math.atan2(x,max(.32,2*(.95-v)))
        alpha=1-(1-c['angle_alpha'])**(min(dt,.1)*30)
        filtered=self.angle+alpha*(raw_angle-self.angle)
        rate=(filtered-self.angle)/dt
        self.rate+=min(1.,dt/(.07+dt))*(rate-self.rate)
        derivative=max(-3.,min(3.,self.rate))
        self.integral=max(-.3,min(.3,self.integral+filtered*dt))
        steering=c['kp']*filtered+c['ki']*self.integral+c['kd']*derivative+c['bias']
        speed=max(c['min_speed'],c['max_speed']*(1-c['turn_slowdown']*min(1.,abs(filtered)/(math.pi/2))))
        # Shift the pair together before clipping so turning still works at either limit.
        lo,hi=c['min_speed'],c['max_speed']
        # Only a sustained large ResNet heading can relax the inside wheel floor.
        sharp=max(0.,min(1.,(abs(filtered)-.42)/.55))
        lo-=sharp*max(0.,lo-c.get('sharp_inner',lo))
        half=(hi-lo)*.5
        steering=max(-half,min(half,steering))
        speed=max(lo+abs(steering),min(hi-abs(steering),speed))
        target_left=speed+steering
        target_right=speed-steering
        limit=c['slew_per_second']*dt
        self.left+=max(-limit,min(limit,target_left-self.left))
        self.right+=max(-limit,min(limit,target_right-self.right))
        self.angle=filtered;self.last_time=now
        return self.left,self.right,'ok'
