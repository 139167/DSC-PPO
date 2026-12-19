"""Coordinated multi-servo pose move (prototype).

All six bus servos are commanded in one packet, then their positions are read
jointly and corrected together.  The per-axis target tables provide the initial
commands; the simultaneous feedback loop compensates for pose/load coupling.
This is the component intended for pre-grasp/approach/retreat pose moves.  It
has not yet been used for an object grasp test.
"""
import time, statistics, struct, queue, argparse, sys, os
import pandas as pd
from ros_robot_controller.ros_robot_controller_sdk import Board, PacketFunction
PF=PacketFunction.PACKET_FUNC_BUS_SERVO
IDS=[1,2,3,4,5,10]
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
def read_all():
    return {s:med(s,5) for s in IDS}
def settle_all(timeout=6.0):
    time.sleep(0.5); arr={s:[] for s in IDS}; t0=time.time()
    while time.time()-t0<timeout:
        for s in IDS:
            p=pos(s)
            if p is not None: arr[s].append(p)
        if all(len(arr[s])>=5 and max(arr[s][-5:])-min(arr[s][-5:])<=1 for s in IDS):
            break
        time.sleep(0.15)
    time.sleep(0.4)
    return read_all()
ap=argparse.ArgumentParser()
ap.add_argument('--targets',required=True,help='e.g. 1:500,2:650,3:800,4:900,5:500,10:500')
ap.add_argument('--table-dir',default=os.path.expanduser('~/servo_lab'))
ap.add_argument('--max-iter',type=int,default=20)
ap.add_argument('--home-first',action='store_true')
ap.add_argument('--speed',type=float,default=1.5)
a=ap.parse_args()
targets={int(x.split(':')[0]):int(x.split(':')[1]) for x in a.targets.split(',')}
if set(targets)!=set(IDS):
    print('targets must include all of',IDS); sys.exit(2)
# initial commands from per-axis target tables (fallback: target itself)
cmds={}
for s in IDS:
    cmd=targets[s]
    for suffix in ['_target_table_final.csv','_target_table_v2.csv','_target_table.csv']:
        f=os.path.join(a.table_dir,f'axis{s}{suffix}')
        if os.path.exists(f):
            t=pd.read_csv(f); r=t[t.target==targets[s]]
            if len(r): cmd=int(r.iloc[0].command); break
    cmds[s]=max(0,min(1000,cmd))
# hold current pose, then optional standard home
send({s:max(0,min(1000,(read_all()[s] or 0))) for s in IDS},a.speed); settle_all()
if a.home_first:
    send({s:POSE[s] for s in IDS},a.speed); settle_all()
print('START targets',targets,'cmds',cmds,'home_first',a.home_first,flush=True)
prev=None; status='max_iter'; seq=[]
for it in range(1,a.max_iter+1):
    seq.append(dict(cmds)); send({s:cmds[s] for s in IDS},a.speed); cur=settle_all()
    errs={s:(targets[s]-cur[s]) for s in IDS}
    print('iter',it,'cur',cur,'errs',errs,'temp',{s:temp(s) for s in IDS},flush=True)
    if all(abs(errs[s])<=1 for s in IDS):
        status='ok'; break
    nxt={}
    for s in IDS:
        e=errs[s]
        if prev is not None and cur[s]==prev[s] and abs(e)>0:
            nxt[s]=cmds[s]+(6 if e>0 else -6)
        else:
            nxt[s]=cmds[s]+e
        nxt[s]=max(0,min(1000,nxt[s]))
    prev=cur; cmds=nxt
final=settle_all()
if status!='ok' and all(abs(targets[s]-final[s])<=1 for s in IDS): status='ok'
print('RESULT status',status,'final',final,'errors',{s:final[s]-targets[s] for s in IDS},'temp',{s:temp(s) for s in IDS},flush=True)
# leave at final state; caller may send a home pose afterwards
sys.exit(0 if status=='ok' else 1)
