import time, statistics, struct, queue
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
def move(axis,cmd,dur=1.5):
    send([(axis,cmd)],dur); time.sleep(0.5); arr=[]
    for k in range(60):
        p=pos(axis)
        if p is not None: arr.append(p)
        if len(arr)>=5 and max(arr[-5:])-min(arr[-5:])<=1: break
        time.sleep(0.15)
    time.sleep(0.4); return med(axis,5)
others={s:med(s,5) for s in [1,2,3,4,5,10] if s!=1}
send([(s,p) for s,p in others.items()],1.5); time.sleep(2)
print('START temp',temp(1),'base',pos(1),'others',others,flush=True)
def seq(name,cmds):
    move(1,0)
    vals=[]
    for item in cmds:
        if isinstance(item,tuple): c,d=item
        else: c,d=item,1.5
        p=move(1,c,dur=d); vals.append((c,d,p))
    print(name,vals,'temp',temp(1),flush=True)
seq('A',[669,668,667,670,669])
seq('B',[900,669])
seq('C',[700,669])
seq('D',[669,900,669])
seq('E',[(669,2.5)])
seq('F',[669,669,668,669])
move(1,0)
print('END',pos(1),temp(1),flush=True)
