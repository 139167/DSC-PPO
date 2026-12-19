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
def move(axis,cmd):
    send([(axis,cmd)],1.5); time.sleep(0.5); arr=[]
    for k in range(60):
        p=pos(axis)
        if p is not None: arr.append(p)
        if len(arr)>=5 and max(arr[-5:])-min(arr[-5:])<=1: break
        time.sleep(0.15)
    time.sleep(0.4); return med(axis,5)
ap=argparse.ArgumentParser()
ap.add_argument('--axis',type=int,default=1)
ap.add_argument('--table',default='axis1_target_table.csv')
ap.add_argument('--starts',default='0,250,500,750')
ap.add_argument('--targets',default='50,150,250,350,450,550,650,750,850,950')
ap.add_argument('--warm',type=float,default=45.0)
ap.add_argument('--out',default='table_gain_axis1.csv')
a=ap.parse_args()
tab=pd.read_csv(a.table)
tcmd={int(r.target):int(r.command) for r in tab.itertuples()}
tstatus={int(r.target):str(r.status) for r in tab.itertuples()}
axis=a.axis; home=POSE[axis]
# hold all other joints at the fixed standard pose
for s in POSE:
    if s!=axis: send([(s,POSE[s])],1.5)
time.sleep(1.5)
move(axis,home)
print('START axis',axis,'home',home,'temp',temp(axis),flush=True)
# warm the target axis toward the table temperature band
if a.warm and temp(axis) is not None and temp(axis)<a.warm:
    for k in range(40):
        move(axis,900); move(axis,0)
        tp=temp(axis)
        print('warm',k+1,'temp',tp,flush=True)
        if tp is not None and tp>=a.warm: break
# functions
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
    p=med(axis,5)
    return p
starts=[int(x) for x in a.starts.split(',')]
targets=[int(x) for x in a.targets.split(',')]
rows=[]
for si,s in enumerate(starts):
    for t in targets:
        if t==s: continue
        sb=setup_start(s)
        cb=t
        pb=move(axis,cb); eb=(pb-t) if pb is not None else None; tb=temp(axis)
        sa=setup_start(s)
        ca=tcmd.get(t,t); pa=move(axis,ca); ea=(pa-t) if pa is not None else None; ta=temp(axis)
        rows.append(dict(axis=axis,start=s,target=t,start_actual_before=sb,start_actual_after=sa,
                         command_before=cb,position_before=pb,error_before=eb,temp_before=tb,
                         command_after=ca,position_after=pa,error_after=ea,temp_after=ta,
                         start_minus_target=s-t,status_table=tstatus.get(t,''),table_command=ca))
        print('pair s',s,'t',t,'sb',sb,'sa',sa,'before',pb,eb,'after',pa,ea,'temp',tb,ta,flush=True)
        pd.DataFrame(rows).to_csv(a.out,index=False)
df=pd.DataFrame(rows); df.to_csv(a.out,index=False)
def met(col):
    e=df[col].abs(); return dict(n=int(len(e)),exact0=int((e==0).sum()),eq1=int((e==1).sum()),le1=int((e<=1).sum()),
        gt1=int((e>1).sum()),max=float(e.max()),mae=float(e.mean()),pct_lt1=float(100*(e<1).mean()),pct_le1=float(100*(e<=1).mean()))
with open(a.out.replace('.csv','_summary.json'),'w') as f:
    json.dump({'before':met('error_before'),'after':met('error_after'),'rows':len(df),
               'starts':starts,'targets':targets,'warm_target':a.warm},f,indent=2)
print('BEFORE',met('error_before'),flush=True)
print('AFTER ',met('error_after'),flush=True)
print('DONE',a.out,flush=True)
