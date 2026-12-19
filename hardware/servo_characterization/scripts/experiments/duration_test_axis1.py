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
def move(axis,cmd,dur=1.5):
    cooldown(axis)
    send([(axis,cmd)],dur); time.sleep(0.5); arr=[]
    for k in range(60):
        p=pos(axis)
        if p is not None: arr.append(p)
        if len(arr)>=5 and max(arr[-5:])-min(arr[-5:])<=1: break
        time.sleep(0.15)
    time.sleep(0.4); return med(axis,5)
ap=argparse.ArgumentParser()
ap.add_argument('--axis',type=int,default=1)
ap.add_argument('--table',default='axis1_target_table_raw.csv')
ap.add_argument('--targets',default='50,100,150,200,250,300,350,400,450,500,550,600,650,700,750,800,850,900,950')
ap.add_argument('--durations',default='0.5,1.0,1.5,2.5,3.0')
ap.add_argument('--out',default='duration_test_axis1.csv')
a=ap.parse_args()
tab=pd.read_csv(a.table); tcmd={int(r.target):int(r.command) for r in tab.itertuples()}
axis=a.axis; home=POSE[axis]
for s in POSE:
    if s!=axis: send([(s,POSE[s])],1.5)
time.sleep(1.5)
move(axis,home)
targets=[int(x) for x in a.targets.split(',')]; durs=[float(x) for x in a.durations.split(',')]
rows=[]
print('START axis',axis,'temp',temp(axis),'home',home,'targets',len(targets),'durs',durs,flush=True)
for t in targets:
    c=tcmd.get(t,t)
    for dur in durs:
        move(axis,home)
        p=move(axis,c,dur)
        rows.append(dict(axis=axis,target=t,command=c,duration=dur,position=p,error=(p-t) if p is not None else None,temp=temp(axis)))
        pd.DataFrame(rows).to_csv(a.out,index=False)
        print('t',t,'c',c,'d',dur,'p',p,'e',(p-t) if p is not None else None,'temp',temp(axis),flush=True)
df=pd.DataFrame(rows); df.to_csv(a.out,index=False)
# summary: per duration exact, and per target whether durations differ
for dur,g in df.groupby('duration'):
    e=g.error.abs(); print('DUR',dur,'n',len(g),'exact0',int((e==0).sum()),'<=1',int((e<=1).sum()),'max',e.max(),'mae',round(e.mean(),3),flush=True)
# per target variance across durations
var=df.groupby('target').position.agg(lambda x: x.max()-x.min())
print('targets with position range>0 across durations',int((var>0).sum()),'of',len(var),'max_range',var.max(),flush=True)
print('DONE',a.out,flush=True)
