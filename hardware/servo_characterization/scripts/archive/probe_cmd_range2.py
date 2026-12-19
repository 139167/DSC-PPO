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
print('start',pos(1),temp(1),flush=True)
for cmd in [-5,-3,0,1000,1005,1010]:
    send([(1,0)],1.5); time.sleep(1.2)
    send([(1,cmd)],1.5); time.sleep(1.8)
    print('cmd',cmd,'pos',med(1,5),'temp',temp(1),flush=True)
send([(1,0)],1.5); time.sleep(1.5)
print('end',pos(1),temp(1),flush=True)
