"""One-shot (single target command) controller.

This intentionally does NOT do closed-loop adjustment. It:
  1) sets the other joints to the fixed standard hold pose;
  2) optionally moves the target axis to its fixed home (setup);
  3) sends exactly one target command from the one-shot raw table;
  4) waits for settle and reports the error.

The per-axis table must be a RAW single-command table (one command measured
from the fixed home).  Closed-loop/corrected tables are not valid here.
"""
import time, statistics, struct, queue, argparse, sys, os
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
ap.add_argument('--axis',type=int,required=True)
ap.add_argument('--target',type=int,required=True)
ap.add_argument('--table',required=True,help='RAW single-command target table')
ap.add_argument('--no-home',action='store_true',help='do not pre-position the target axis; assume it is already at home')
a=ap.parse_args()
tab=pd.read_csv(a.table); rows=tab[tab.target==a.target]
if len(rows)==0:
    print('target missing'); sys.exit(2)
row=rows.iloc[0]; cmd=int(row.command)
if a.axis not in POSE or not (0<=a.target<=1000):
    print('bad axis/target'); sys.exit(2)
# fixed hold for other joints
for s in POSE:
    if s!=a.axis: send([(s,POSE[s])],1.5)
time.sleep(1.5)
if not a.no_home:
    move(a.axis,POSE[a.axis])
# exactly one target command, no correction
move(a.axis,cmd)
p=med(a.axis,5); err=(p-a.target) if p is not None else None
print('ONESHOT axis',a.axis,'target',a.target,'table_status',row.status,'cmd',cmd,
      'final',p,'error',err,'temp',temp(a.axis),flush=True)
sys.exit(0 if err is not None and abs(err)<=1 else 1)
