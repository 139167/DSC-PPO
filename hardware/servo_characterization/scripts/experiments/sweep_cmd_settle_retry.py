import time, statistics, struct, queue, csv, argparse, sys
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
def move(axis,cmd):
    t0=time.time(); send([(axis,cmd)],1.5); time.sleep(0.5); arr=[]
    for k in range(60):
        p=pos(axis)
        if p is not None: arr.append(p)
        if len(arr)>=5 and max(arr[-5:])-min(arr[-5:])<=1: break
        time.sleep(0.15)
    time.sleep(0.4); p=med(axis,5)
    return p, round(time.time()-t0,2)
ap=argparse.ArgumentParser()
ap.add_argument('--axis',type=int,default=1)
ap.add_argument('--home',type=int,default=0)
ap.add_argument('--start',type=int,default=0)
ap.add_argument('--end',type=int,default=110)
ap.add_argument('--out',default='/home/ubuntu/servo_lab/cmd_settle.csv')
ap.add_argument('--temp-limit',type=float,default=70)
ap.add_argument('--temp-resume',type=float,default=60)
a=ap.parse_args()
others={s:max(0,min(1000,med(s,5))) for s in [1,2,3,4,5,10] if s!=a.axis}
send([(s,p) for s,p in others.items()],1.5); time.sleep(2)
rows=[]; abort_reason=None
print('START axis',a.axis,'home',a.home,'cmd',a.start,a.end,'others',others,'temp',temp(a.axis),flush=True)
for c in range(a.start,a.end+1):
    tt=temp(a.axis)
    if tt is not None and tt>=a.temp_limit:
        print('COOL start cmd',c,'temp',tt,flush=True); t0=time.time()
        while True:
            time.sleep(30); tt=temp(a.axis); print('COOL wait',round(time.time()-t0),'temp',tt,flush=True)
            if tt is None or tt<a.temp_resume: break
    ph,dh=move(a.axis,a.home)
    p,dt=move(a.axis,c)
    # transient bus/target miss: if the target command left the servo at home
    # while the requested target is far away, retry that one target move once.
    if p is not None and abs(p-c)>80 and ph is not None and abs(p-ph)<=10:
        print('RETRY target command',c,'p',p,'home',ph,flush=True)
        p,dt=move(a.axis,c)
    row=dict(axis=a.axis,command=c,home=a.home,home_pos=ph,settle_home=dh,position=p,settle=dt,temp=temp(a.axis),time=time.time())
    rows.append(row)
    with open(a.out,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(row.keys())); w.writeheader(); w.writerows(rows)
    if c%10==0:
        print('cmd',c,'pos',p,'settle',dt,'home',ph,'temp',row['temp'],flush=True)
    # immediate large-deviation guard (collision/limit detection)
    if p is not None and abs(p-c)>80:
        abort_reason=f'position deviates >80 from command at c={c} (p={p})'; break
    # stall guard: 8 consecutive commands with essentially no position change
    if len(rows)>=8:
        ps=[r['position'] for r in rows[-8:]]
        if max(ps)-min(ps)<=1:
            abort_reason=f'position stalled over 8 commands at c={c} (p={p})'; break
    # home guard: cannot return near the commanded home for 3 consecutive points
    if len(rows)>=3:
        hs=[abs(r['home_pos']-a.home) for r in rows[-3:]]
        if all(h is not None and h>20 for h in hs):
            abort_reason=f'home not reached over 3 commands at c={c} (home_pos={ph})'; break
print('ABORT',abort_reason,flush=True) if abort_reason else None
move(a.axis,a.home)
print('DONE',len(rows),'temp',temp(a.axis),flush=True)
sys.exit(2 if abort_reason else 0)
