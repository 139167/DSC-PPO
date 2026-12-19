import time, statistics, struct, queue, argparse, pandas as pd
from ros_robot_controller.ros_robot_controller_sdk import Board, PacketFunction
PF=PacketFunction.PACKET_FUNC_BUS_SERVO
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
ap=argparse.ArgumentParser(); ap.add_argument('--axis',type=int,required=True); ap.add_argument('--home',type=int,required=True); ap.add_argument('--table',required=True); ap.add_argument('--targets',required=True); ap.add_argument('--reps',type=int,default=3)
a=ap.parse_args()
t=pd.read_csv(a.table); cmds={int(r.target):int(r.command) for r in t.itertuples()}
targets=[int(x) for x in a.targets.split(',')]
others={s:max(0,min(1000,med(s,5))) for s in [1,2,3,4,5,10] if s!=a.axis}
send([(s,p) for s,p in others.items()],1.5); time.sleep(2)
print('START axis',a.axis,'temp',temp(a.axis),'others',others,flush=True)
for rep in range(a.reps):
    for target in targets:
        move(a.axis,a.home); p=move(a.axis,cmds.get(target,target))
        print('rep',rep,'target',target,'cmd',cmds.get(target,target),'final',p,'err',(p-target if p is not None else None),'temp',temp(a.axis),flush=True)
move(a.axis,a.home)
print('END',pos(a.axis),temp(a.axis),flush=True)
