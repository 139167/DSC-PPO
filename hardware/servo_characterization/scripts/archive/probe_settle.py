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
def send(poses,d=1.5): b.bus_servo_set_position(d,[(s,p) for s,p in poses])
print('start',pos(1),temp(1),flush=True)
send([(1,0)],2.0)
t0=time.time()
for k in range(11):
    time.sleep(0.5); print('home t',round(time.time()-t0,1),'pos',pos(1),flush=True)
send([(1,1000)],2.0)
t0=time.time()
for k in range(11):
    time.sleep(0.5); print('high t',round(time.time()-t0,1),'pos',pos(1),'temp',temp(1),flush=True)
send([(1,0)],2.0); time.sleep(3)
print('end',pos(1),temp(1),flush=True)
