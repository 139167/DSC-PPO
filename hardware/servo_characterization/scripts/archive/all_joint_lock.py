import time, statistics, struct, queue, csv
from ros_robot_controller.ros_robot_controller_sdk import Board, PacketFunction

IDS=[1,2,3,4,5,10]
# one small joint-space target: base 30 deg (125 tick), others +/-20 tick from current
TARGETS={1:125, 2:588, 3:868, 4:1000, 5:519, 10:524}
BASE_TABLE={125:130}   # validated 30 deg one-step from below
PF=PacketFunction.PACKET_FUNC_BUS_SERVO
b=Board(); b.enable_reception(True); time.sleep(0.5)

def read_cmd(sid, cmd, fmt, timeout=0.5, retries=2):
    for _ in range(retries):
        while not b.bus_servo_queue.empty():
            try: b.bus_servo_queue.get_nowait()
            except Exception: pass
        with b.servo_read_lock:
            b.buf_write(PF,[cmd,sid])
            try: data=b.bus_servo_queue.get(timeout=timeout)
            except queue.Empty: continue
        sid_,c,success,*info=struct.unpack(fmt,data)
        if success != 0: continue
        return info
    return None

def read_pos(sid):
    r=read_cmd(sid,0x05,"<BBbh"); return r[0] if r else None
def read_temp(sid):
    r=read_cmd(sid,0x09,"<BBbB"); return r[0] if r else None
def med(sid,n=5):
    vals=[]
    for _ in range(n):
        v=read_pos(sid)
        if v is not None: vals.append(v)
        time.sleep(0.04)
    return statistics.median(vals) if vals else None
def send(poses,duration=1.5):
    b.bus_servo_set_position(duration,[(sid,pos) for sid,pos in poses])
def send_all_hold():
    send([(sid,read_pos(sid)) for sid in IDS],1.5)
    time.sleep(2.5)
def lock_joint(sid, target, max_steps=5):
    cmd=BASE_TABLE.get(target,target)
    prev=None
    for i in range(1,max_steps+1):
        send([(sid,cmd)],1.5); time.sleep(2.2)
        p=med(sid,5)
        if p is None: return None,i,"read_fail"
        e=target-p
        if abs(e)<=1:
            return p,i,"ok"
        if prev is not None and p==prev and abs(e)>1:
            cmd += 6 if e>0 else -6
        else:
            cmd += e
        cmd=max(0,min(1000,cmd))
        prev=p
    p=med(sid,5)
    return (p,max_steps,"stuck") if p is not None else (None,max_steps,"read_fail")

print("START",{sid:read_pos(sid) for sid in IDS}, flush=True)
# enable torque and hold the current pose for all joints
send_all_hold()
init={sid:med(sid,5) for sid in IDS}
print("HOLD",init, flush=True)
rows=[]; t0=time.time()
for pass_no in range(1,4):
    for sid in IDS:
        target=TARGETS[sid]
        p,n,status=lock_joint(sid,target)
        print("pass",pass_no,"id",sid,"target",target,"final",p,"steps",n,status, flush=True)
        if p is not None:
            rows.append(dict(pass_no=pass_no,id=sid,target=target,start=init.get(sid),final=p,
                             error=p-target,status=status,steps=n,temp=read_temp(sid),t=round(time.time()-t0,1)))
        with open("/home/ubuntu/servo_lab/all_joint_lock.csv","w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    finals={sid:med(sid,5) for sid in IDS}
    errs={sid:finals[sid]-TARGETS[sid] for sid in IDS}
    print("PASS",pass_no,"FINALS",finals,"ERRS",errs, flush=True)
    if all(abs(v)<=1 for v in errs.values()):
        print("ALL WITHIN 1 TICK", flush=True)
        break
# leave at the target pose (targets already set); restore? Keep target for inspection.
print("END",{sid:med(sid,5) for sid in IDS}, flush=True)
print("minutes",round((time.time()-t0)/60,1), flush=True)
