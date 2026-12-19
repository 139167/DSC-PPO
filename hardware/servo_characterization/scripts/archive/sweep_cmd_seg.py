import time, statistics, struct, queue, csv, argparse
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
        sid_,c,success,*info=struct.unpack(fmt,d)
        if success!=0: continue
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
ap=argparse.ArgumentParser()
ap.add_argument('--axis',type=int,default=1)
ap.add_argument('--home',type=int,default=0)
ap.add_argument('--start',type=int,default=111)
ap.add_argument('--end',type=int,default=1000)
ap.add_argument('--out',default='/home/ubuntu/servo_lab/axis1_cmd_111_1000.csv')
ap.add_argument('--temp-limit',type=float,default=72)
ap.add_argument('--temp-resume',type=float,default=62)
a=ap.parse_args()
others={s:med(s,5) for s in [1,2,3,4,5,10] if s!=a.axis}
send([(s,p) for s,p in others.items()],1.5); time.sleep(2)
rows=[]
print('START axis',a.axis,'home',a.home,'cmd',a.start,a.end,'others',others,'temp',temp(a.axis),flush=True)
for c in range(a.start,a.end+1):
    tt=temp(a.axis)
    if tt is not None and tt>=a.temp_limit:
        print('COOL start cmd',c,'temp',tt,flush=True)
        t0=time.time()
        while True:
            time.sleep(30); tt=temp(a.axis)
            print('COOL wait',round(time.time()-t0),'temp',tt,flush=True)
            if tt is None or tt<a.temp_resume: break
    send([(a.axis,a.home)],1.5); time.sleep(1.2)
    send([(a.axis,c)],1.5); time.sleep(1.4); p=med(a.axis,5)
    row=dict(axis=a.axis,command=c,home=a.home,position=p,temp=temp(a.axis),time=time.time())
    rows.append(row)
    with open(a.out,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(row.keys())); w.writeheader(); w.writerows(rows)
    if c%10==0:
        print('cmd',c,'pos',p,'temp',row['temp'],flush=True)
print('DONE',len(rows),'temp',temp(a.axis),flush=True)
