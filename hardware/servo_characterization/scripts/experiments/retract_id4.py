import time,statistics,struct,queue
from ros_robot_controller.ros_robot_controller_sdk import Board,PacketFunction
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
        a,c,s,*info=struct.unpack(fmt,d)
        if s!=0: continue
        return info
    return None
def pos(sid):
    r=rc(sid,0x05,"<BBbh"); return r[0] if r else None
def med(sid,n=5):
    v=[]
    for _ in range(n):
        x=pos(sid)
        if x is not None: v.append(x)
        time.sleep(0.04)
    return statistics.median(v) if v else None
print('BEFORE',{s:med(s,5) for s in [1,2,3,4,5,10]},flush=True)
# retract the wrist pitch slowly to the known standard home 999
b.bus_servo_set_position(3.0,[(4,999)])
time.sleep(4.5)
print('AFTER',{s:med(s,5) for s in [1,2,3,4,5,10]},flush=True)
