import time, statistics, struct, queue, csv
from ros_robot_controller.ros_robot_controller_sdk import Board, PacketFunction
PF=PacketFunction.PACKET_FUNC_BUS_SERVO
b=Board(); b.enable_reception(True); time.sleep(0.5)
BAD=[7,36,50,54,55,68,75,83,89]
OTHERS={2:588,3:868,4:999,5:520,10:524}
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
def temp():
    r=rc(1,0x09,"<BBbB"); return r[0] if r else None
def med(sid,n=5):
    v=[]
    for _ in range(n):
        x=pos(sid)
        if x is not None: v.append(x)
        time.sleep(0.04)
    return statistics.median(v) if v else None
def send(ps,d=1.5): b.bus_servo_set_position(d,[(s,p) for s,p in ps])
rows=[]
send([(s,p) for s,p in OTHERS.items()],1.5); time.sleep(2)
for t in BAD:
    send([(1,0)],1.5); time.sleep(1.2)
    cmd=t; prev=None
    for step in range(1,31):
        send([(1,cmd)],1.5); time.sleep(1.4); p=med(1,5)
        if p is None: break
        e=t-p; rows.append(dict(target=t,step=step,command=cmd,position=p,error=e,temp=temp()))
        with open('/home/ubuntu/servo_lab/tune_bad.csv','w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
        if e==0: break
        if prev is not None and p==prev and abs(e)>0:
            cmd += 6 if e>0 else -6
        else:
            cmd += int(round(1.0*e))
        cmd=max(0,min(1000,cmd)); prev=p
    print('target',t,'final',p,'err',(p-t if p is not None else None),'steps',step,flush=True)
print('DONE',temp(),flush=True)
