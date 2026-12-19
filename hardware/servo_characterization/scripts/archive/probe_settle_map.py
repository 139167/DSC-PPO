import time, statistics, struct, queue
from ros_robot_controller.ros_robot_controller_sdk import Board, PacketFunction
PF=PacketFunction.PACKET_FUNC_BUS_SERVO
b=Board(); b.enable_reception(True); time.sleep(0.5)
def rc(sid,cmd,fmt):
    for _ in range(3):
        while not b.bus_servo_queue.empty():
            try: b.bus_servo_queue.get_nowait()
            except Exception: pass
        with b.servo_read_lock:
            b.buf_write(PF,[cmd,sid])
            try: d=b.bus_servo_queue.get(timeout=0.5)
            except queue.Empty: continue
        if len(d)!=struct.calcsize(fmt): continue
        sid_,c,s,*info=struct.unpack(fmt,d)
        if s!=0: continue
        return info
def pos(sid=1):
    r=rc(sid,0x05,"<BBbh"); return r[0] if r else None
def temp(sid=1):
    r=rc(sid,0x09,"<BBbB"); return r[0] if r else None
def med(sid=1,n=5):
    v=[]
    for _ in range(n):
        x=pos(sid)
        if x is not None: v.append(x)
        time.sleep(0.04)
    return statistics.median(v) if v else None
def send(poses,d=1.5): b.bus_servo_set_position(d,[(s,p) for s,p in poses])
def move(cmd):
    t0=time.time(); send([(1,cmd)],1.5); time.sleep(0.5); arr=[]
    for k in range(50):
        p=pos(1)
        if p is not None: arr.append(p)
        if len(arr)>=5 and max(arr[-5:])-min(arr[-5:])<=1:
            break
        time.sleep(0.15)
    # settle an extra 0.4s, then median of 5
    time.sleep(0.4); p=med(1,5)
    return p, round(time.time()-t0,2)
for cmd in [0,1,2,3,4,5,10,20,50,100,200,500,900,990,995,1000]:
    move(0)
    p,dt=move(cmd)
    print('cmd',cmd,'pos',p,'settle_s',dt,'temp',temp(1),flush=True)
move(0)
print('end',pos(1),temp(1),flush=True)
