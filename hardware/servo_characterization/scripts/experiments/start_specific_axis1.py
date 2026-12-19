import time, statistics, struct, queue, argparse, sys, os, json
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
        print('COOLDOWN start temp',t,flush=True)
        while True:
            time.sleep(10)
            t=temp(axis)
            if t is None or t<=60: break
        print('COOLDOWN done temp',t,flush=True)
def move(axis,cmd):
    cooldown(axis)
    send([(axis,cmd)],1.5); time.sleep(0.5); arr=[]
    for k in range(60):
        p=pos(axis)
        if p is not None: arr.append(p)
        if len(arr)>=5 and max(arr[-5:])-min(arr[-5:])<=1: break
        time.sleep(0.15)
    time.sleep(0.4); return med(axis,5)
ap=argparse.ArgumentParser()
ap.add_argument('--axis',type=int,default=1)
ap.add_argument('--table',default='axis1_target_table_raw.csv')
ap.add_argument('--starts',default='250,500')
ap.add_argument('--targets',default='50,150,250,350,450,550,650,750,850,950')
ap.add_argument('--out',default='start_specific_axis1.csv')
a=ap.parse_args()
tab=pd.read_csv(a.table)
tcmd={int(r.target):int(r.command) for r in tab.itertuples()}
tstatus={int(r.target):str(r.status) for r in tab.itertuples()}
axis=a.axis; home=POSE[axis]
for s in POSE:
    if s!=axis: send([(s,POSE[s])],1.5)
time.sleep(1.5)
move(axis,home)
def setup_start(s):
    move(axis,home)
    if s!=home:
        c=max(0,min(1000,tcmd.get(s,s)))
        p=move(axis,c)
        for k in range(6):
            if p is None: break
            e=s-p
            if abs(e)<=1: break
            c=max(0,min(1000,c+int(round(e))))
            p=move(axis,c)
    return med(axis,5)
def calibrate(s,t,c0):
    best=(999,None,None); c=max(0,min(1000,c0)); prev=None
    for k in range(8):
        setup_start(s)
        p=move(axis,c)
        if p is None: break
        e=t-p; ae=abs(e)
        if ae<best[0]: best=(ae,p,c)
        if e==0: break
        if prev is not None and p==prev and e!=0:
            c=max(0,min(1000,c+(6 if e>0 else -6)))
        else:
            c=max(0,min(1000,c+int(round(e))))
        prev=p
    return best
starts=[int(x) for x in a.starts.split(',')]
targets=[int(x) for x in a.targets.split(',')]
rows=[]
print('START axis',axis,'temp',temp(axis),'home',home,'starts',starts,'targets',targets,flush=True)
for s in starts:
    for t in targets:
        if t==s: continue
        # direct one-shot
        sb=setup_start(s); pb=move(axis,t); eb=pb-t if pb is not None else None; tb=temp(axis)
        # home-table one-shot
        sh=setup_start(s); ch=tcmd.get(t,t); ph=move(axis,ch); eh=ph-t if ph is not None else None; th=temp(axis)
        # calibrate a start-specific table entry for (s,t), then verify one-shot
        (best_ae,best_p,best_c)=calibrate(s,t,ch)
        if best_c is None: best_c=ch
        sc=setup_start(s); pc=move(axis,best_c); ec=pc-t if pc is not None else None; tc=temp(axis)
        rows.append(dict(axis=axis,start=s,target=t,start_actual=sb,
            cmd_direct=t,pos_direct=pb,err_direct=eb,temp_direct=tb,
            cmd_home_table=ch,pos_home_table=ph,err_home_table=eh,temp_home_table=th,
            calib_command=best_c,calib_best_abs=best_ae,pos_start_specific=pc,err_start_specific=ec,temp_start_specific=tc))
        pd.DataFrame(rows).to_csv(a.out,index=False)
        print('s',s,'t',t,'direct',pb,eb,'home',ph,eh,'cal',best_c,'start_specific',pc,ec,'temp',tb,th,tc,flush=True)
df=pd.DataFrame(rows); df.to_csv(a.out,index=False)
def met(col):
    e=df[col].abs(); return dict(n=int(len(e)),exact0=int((e==0).sum()),eq1=int((e==1).sum()),le1=int((e<=1).sum()),gt1=int((e>1).sum()),max=float(e.max()),mae=float(e.mean()),pct_lt1=float(100*(e<1).mean()),pct_le1=float(100*(e<=1).mean()))
summary={'direct':met('err_direct'),'home_table':met('err_home_table'),'start_specific':met('err_start_specific'),'rows':len(df),'starts':starts,'targets':targets}
with open(a.out.replace('.csv','_summary.json'),'w') as f: json.dump(summary,f,indent=2)
print('DIRECT',summary['direct'],flush=True)
print('HOMETABLE',summary['home_table'],flush=True)
print('STARTSPEC',summary['start_specific'],flush=True)
print('DONE',a.out,flush=True)
