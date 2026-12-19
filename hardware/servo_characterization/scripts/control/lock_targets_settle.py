import time, statistics, struct, queue, csv, argparse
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
    send([(axis,cmd)],1.5); time.sleep(0.5); arr=[]
    for k in range(60):
        p=pos(axis)
        if p is not None: arr.append(p)
        if len(arr)>=5 and max(arr[-5:])-min(arr[-5:])<=1: break
        time.sleep(0.15)
    time.sleep(0.4); return med(axis,5)
ap=argparse.ArgumentParser()
ap.add_argument('--axis',type=int,required=True)
ap.add_argument('--home',type=int,required=True)
ap.add_argument('--table',required=True)
ap.add_argument('--targets-file',required=True)
ap.add_argument('--out',required=True)
ap.add_argument('--max-steps',type=int,default=5)
ap.add_argument('--local-range',type=int,default=10)
ap.add_argument('--stop-after-zeros',type=int,default=0)
ap.add_argument('--temp-limit',type=float,default=70)
ap.add_argument('--temp-resume',type=float,default=60)
a=ap.parse_args()
import pandas as pd
tab=pd.read_csv(a.table)
tmap={int(r.target):(int(r.command),int(r.error)) for r in tab.itertuples()}
targets=[int(x.strip()) for x in open(a.targets_file) if x.strip()!='']
others={s:max(0,min(1000,med(s,5))) for s in [1,2,3,4,5,10] if s!=a.axis}
send([(s,p) for s,p in others.items()],1.5); time.sleep(2)
rows=[]; zeros=0
print('START axis',a.axis,'home',a.home,'targets',len(targets),'others',others,'temp',temp(a.axis),flush=True)
for t in targets:
    tt=temp(a.axis)
    if tt is not None and tt>=a.temp_limit:
        print('COOL start target',t,'temp',tt,flush=True)
        while True:
            time.sleep(30); tt=temp(a.axis)
            if tt is None or tt<a.temp_resume: break
    start_cmd,init_err=tmap.get(t,(t,0))
    move(a.axis,a.home)
    cmd=start_cmd; prev=None; seq=[]; status='fail'; final=None; final_cmd=None; steps=0
    # A: short closed-loop search for 0 tick from home
    for step in range(1,a.max_steps+1):
        steps+=1; seq.append(cmd)
        p=move(a.axis,cmd)
        if p is None: break
        e=t-p
        if e==0:
            status='0tick'; final=p; final_cmd=cmd; break
        if prev is not None and p==prev and abs(e)>0:
            cmd += 6 if e>0 else -6
        else:
            cmd += int(round(1.0*e))
        cmd=max(0,min(1000,cmd)); prev=p
    if status!='0tick':
        # B: fall back to home + one-shot initial command (guaranteed <=1 for non-gap targets)
        move(a.axis,a.home); p0=move(a.axis,start_cmd); steps+=1
        if p0 is not None and abs(p0-t)<=1:
            final=p0; final_cmd=start_cmd
            status='0tick' if p0==t else '1tick'
        else:
            # C: home local sweep for internal gaps
            best=(999,None,None)
            offsets=[0]+[d for k in range(1,a.local_range+1) for d in (k,-k)]
            for d in offsets:
                c=start_cmd+d
                if c<0 or c>1000: continue
                move(a.axis,a.home); p=move(a.axis,c); steps+=1
                if p is None: continue
                ae=abs(t-p)
                if ae<best[0]: best=(ae,p,c)
                if best[0]==0: break
            above_used=False
            if best[0]>1:
                # above-approach fallback for deadband-skipped internal gaps
                for off in (50,100,200,300,500):
                    c_high=min(1000,t+off)
                    for ftry in (t,t+1,t-1):
                        if ftry<0 or ftry>1000: continue
                        move(a.axis,a.home); move(a.axis,c_high); p=move(a.axis,ftry); steps+=3
                        seq.append(f'A{c_high}'); seq.append(f'A{ftry}')
                        if p is None: continue
                        ae=abs(t-p)
                        if ae<best[0]: best=(ae,p,ftry)
                        if best[0]==0: break
                    if best[0]==0: break
                above_used=best[0]<=1
            if best[0]<=1:
                final=best[1]; final_cmd=best[2]
                status='0tick' if best[0]==0 else '1tick'
            else:
                final=best[1]; final_cmd=best[2]; status='fail'
            # leave at best home-referenced command only if it was a single home command
            if final_cmd is not None and not above_used:
                move(a.axis,a.home); p=move(a.axis,final_cmd); final=p; steps+=1
    if final is not None:
        e=final-t
        status='0tick' if e==0 else ('1tick' if abs(e)==1 else 'fail')
    row=dict(axis=a.axis,target=t,home=a.home,start_cmd=start_cmd,initial_error=init_err,
             final_cmd=final_cmd,final=final,error=(final-t if final is not None else None),
             status=status,steps=steps,temp=temp(a.axis),seq=';'.join(str(x) for x in seq),method='lock')
    rows.append(row)
    if status=='0tick': zeros+=1
    with open(a.out,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(row.keys())); w.writeheader(); w.writerows(rows)
    if status!='0tick':
        print('target',t,'status',status,'final',final,'err',row['error'],'steps',steps,flush=True)
    if a.stop_after_zeros and zeros>=a.stop_after_zeros:
        print('STOP after zeros',zeros,flush=True); break
print('DONE',len(rows),'zeros',zeros,'temp',temp(a.axis),flush=True)
