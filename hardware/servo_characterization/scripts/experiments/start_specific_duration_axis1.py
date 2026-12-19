import time, statistics, struct, queue, argparse, sys, json
import pandas as pd
from ros_robot_controller.ros_robot_controller_sdk import Board, PacketFunction
PF=PacketFunction.PACKET_FUNC_BUS_SERVO
POSE={1:0,2:589,3:868,4:999,5:520,10:524}
b=Board(); b.enable_reception(True); time.sleep(0.5)
def rc(sid,cmd,fmt,timeout=0.5,retries=3):
    for _ in range(retries):
        while not b.bus_servo_queue.empty():
            try: b.bus_servo_queue.get_nowait()
            except Exception: pass
        with b.servo_read_lock:
            b.buf_write(PF,[cmd,sid])
            try: d=b.bus_servo_queue.get(timeout=timeout)
            except queue.Empty: continue
        if len(d)!=struct.calcsize(fmt): continue
        sid_,c,s,*info=struct.unpack(fmt,d)
        if s!=0: continue
        return info
    return None
def pos(sid):
    r=rc(sid,0x05,"<BBbh"); return r[0] if r else None
def temp(sid):
    r=rc(sid,0x09,"<BBbB"); return r[0] if r else None
def med(sid,n=5):
    v=[]
    for _ in range(n):
        x=pos(sid)
        if x is not None: v.append(x)
        time.sleep(0.04)
    return statistics.median(v) if v else None
def send(ps,d=1.5): b.bus_servo_set_position(d,[(s,p) for s,p in ps])
def cooldown(axis):
    t=temp(axis)
    if t is not None and t>68:
        print('COOL',t,flush=True)
        while True:
            time.sleep(10); t=temp(axis)
            if t is None or t<=60: break
        print('COOL_DONE',t,flush=True)
def move(axis,cmd,d=1.5):
    cooldown(axis); send([(axis,cmd)],d); time.sleep(0.5); arr=[]
    for k in range(60):
        p=pos(axis)
        if p is not None: arr.append(p)
        if len(arr)>=5 and max(arr[-5:])-min(arr[-5:])<=1: break
        time.sleep(0.15)
    time.sleep(0.4); return med(axis,5)
ap=argparse.ArgumentParser()
ap.add_argument('--axis',type=int,default=1)
ap.add_argument('--data',default='start_specific_axis1.csv')
ap.add_argument('--durations',default='0.5,1.0,1.5,2.5')
ap.add_argument('--out',default='start_specific_duration_axis1.csv')
ap.add_argument('--home-table',default='axis1_target_table_raw.csv')
ap.add_argument('--warm',type=float,default=45.0)
a=ap.parse_args()
d=pd.read_csv(a.data); axis=a.axis; home=POSE[axis]
ht=pd.read_csv(a.home_table); tcmd={int(r.target):int(r.command) for r in ht.itertuples()}
move(axis,home)
if a.warm and temp(axis) is not None and temp(axis)<a.warm:
    for k in range(30):
        move(axis,900); move(axis,0)
        tp=temp(axis); print('warm',k+1,'temp',tp,flush=True)
        if tp is not None and tp>=a.warm: break
for s in POSE:
    if s!=axis: send([(s,POSE[s])],1.5)
time.sleep(1.5)
def setup_start(s):
    move(axis,home)
    if s!=home:
        c=max(0,min(1000,tcmd.get(s,s)))
        p=move(axis,c)
        for k in range(6):
            if p is None: break
            e=s-p
            if abs(e)<=1: break
            c=max(0,min(1000,c+int(round(e)))); p=move(axis,c)
    return med(axis,5)
durs=[float(x) for x in a.durations.split(',')]
rows=[]
print('START axis',axis,'temp',temp(axis),'rows',len(d),'durs',durs,flush=True)
for r in d.itertuples():
    s=int(r.start); t=int(r.target); c=int(r.calib_command)
    for dur in durs:
        setup_start(s); p=move(axis,c,dur)
        rows.append(dict(axis=axis,start=s,target=t,calib_command=c,duration=dur,position=p,error=(p-t) if p is not None else None,temp=temp(axis)))
        pd.DataFrame(rows).to_csv(a.out,index=False)
        print('s',s,'t',t,'c',c,'d',dur,'p',p,'e',(p-t) if p is not None else None,flush=True)
df=pd.DataFrame(rows); df.to_csv(a.out,index=False)
# summary: per target union exact over durations vs 1.5
n15=0; nu=0
for t_,g in df.groupby(['start','target']):
    if ((g[g.duration==1.5].error==0).any() if len(g[g.duration==1.5]) else False): n15+=1
    if ((g.error==0).any()): nu+=1
print('ROWS',len(df),'1.5_exact_targets',n15,'union_exact_targets',nu,'of',len(df.groupby(['start','target'])),flush=True)
print('DONE',a.out,flush=True)
