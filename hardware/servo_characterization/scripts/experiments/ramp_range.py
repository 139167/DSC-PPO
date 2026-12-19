import time, statistics, struct, queue, argparse, sys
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
def move(axis,cmd,dur=2.0):
    send([(axis,cmd)],dur); time.sleep(0.5); arr=[]
    for k in range(60):
        p=pos(axis)
        if p is not None: arr.append(p)
        if len(arr)>=5 and max(arr[-5:])-min(arr[-5:])<=1: break
        time.sleep(0.15)
    time.sleep(0.4); return med(axis,5)
ap=argparse.ArgumentParser(); ap.add_argument('--axis',type=int,required=True); ap.add_argument('--home',type=int,required=True); ap.add_argument('--lo',type=int,required=True); ap.add_argument('--hi',type=int,required=True); ap.add_argument('--step',type=int,default=50)
a=ap.parse_args()
others={s:max(0,min(1000,med(s,5))) for s in [1,2,3,4,5,10] if s!=a.axis}
send([(s,p) for s,p in others.items()],1.5); time.sleep(2)
print('START axis',a.axis,'home',a.home,'lo',a.lo,'hi',a.hi,'others',others,'temp',temp(a.axis),flush=True)
def run(seq,name):
    prevp=move(a.axis,a.home); ok=True
    for c in seq:
        p=move(a.axis,c)
        print(name,'cmd',c,'pos',p,'temp',temp(a.axis),flush=True)
        if p is None: print('ABORT readfail',flush=True); return False
        if abs(p-c)>60 or (prevp is not None and abs(c-prevp)>=20 and abs(p-prevp)<5):
            print('ABORT movement/limit at',c,'prev',prevp,'p',p,flush=True); return False
        if temp(a.axis) is not None and temp(a.axis)>72:
            print('ABORT temp',temp(a.axis),flush=True); return False
        prevp=p
    return True
seq_down=list(range(a.home,a.lo-1,-a.step))
if seq_down[-1]!=a.lo: seq_down.append(a.lo)
seq_up=list(range(a.home,a.hi+1,a.step))
if seq_up[-1]!=a.hi: seq_up.append(a.hi)
ok=run(seq_down,'down')
if ok: ok=run(seq_up,'up')
move(a.axis,a.home)
print('END',pos(a.axis),temp(a.axis),'ok',ok,flush=True)
sys.exit(0 if ok else 3)
