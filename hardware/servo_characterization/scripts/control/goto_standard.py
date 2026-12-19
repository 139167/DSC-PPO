import time, statistics, struct, queue
from ros_robot_controller.ros_robot_controller_sdk import Board, PacketFunction
PF=PacketFunction.PACKET_FUNC_BUS_SERVO
b=Board(); b.enable_reception(True); time.sleep(0.5)
POSE={1:0,2:589,3:868,4:999,5:520,10:524}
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
print('START',{s:med(s,5) for s in POSE},flush=True)
# hold all current positions first
hold={s:max(0,min(1000,med(s,5))) for s in POSE}
send([(s,p) for s,p in hold.items()],1.5); time.sleep(1.5)
# base first, then the rest
for axis in [1,2,3,4,5,10]:
    tgt=POSE[axis]; p=med(axis,5)
    if p is None or abs(p-tgt)>2:
        p=move(axis,tgt)
    print('axis',axis,'target',tgt,'now',p,'temp',temp(axis),flush=True)
print('END',{s:med(s,5) for s in POSE},flush=True)
