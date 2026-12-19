import time, statistics, struct, queue, argparse, sys
import pandas as pd
from ros_robot_controller.ros_robot_controller_sdk import Board, PacketFunction
PF=PacketFunction.PACKET_FUNC_BUS_SERVO
POSE={1:0,2:589,3:868,4:999,5:520,10:524}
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
ap.add_argument('--target',type=int,required=True)
ap.add_argument('--table',required=True)
ap.add_argument('--max-steps',type=int,default=8)
ap.add_argument('--local-range',type=int,default=10)
a=ap.parse_args()
if a.axis not in POSE or not (0<=a.target<=1000):
    print('bad axis/target'); sys.exit(2)
tab=pd.read_csv(a.table)
rows=tab[tab.target==a.target]
if len(rows)==0:
    print('target not in table'); sys.exit(2)
row=rows.iloc[0]; initial=int(row.command); tstatus=str(row.status)
# set the fixed standard hold pose for every other joint
for s in POSE:
    if s!=a.axis: send([(s,POSE[s])],1.5)
time.sleep(1.5)
move(a.axis,POSE[a.axis])
print('START axis',a.axis,'target',a.target,'table_status',tstatus,'initial',initial,'home',POSE[a.axis],'temp',temp(a.axis),flush=True)
if tstatus=='unreachable':
    print('UNREACHABLE at maximum output; best measured position',row.position,'error',row.error,flush=True); sys.exit(2)
# main closed-loop search for 0 from the table command
cmd=initial; prev=None; seq=[]; best=(999,None,None); status='fail'
for step in range(1,a.max_steps+1):
    seq.append(cmd); p=move(a.axis,cmd)
    if p is None: break
    e=a.target-p; ae=abs(e)
    if ae<best[0]: best=(ae,p,cmd)
    if e==0:
        status='0tick'; final=p; final_cmd=cmd; break
    if prev is not None and p==prev and abs(e)>0:
        cmd += 6 if e>0 else -6
    else:
        cmd += int(round(1.0*e))
    cmd=max(0,min(1000,cmd)); prev=p
if status!='0tick':
    # B: home + table one-shot command (guaranteed <=1 for a good table row)
    move(a.axis,POSE[a.axis]); p0=move(a.axis,initial)
    if p0 is not None and abs(p0-a.target)<=1:
        final=p0; final_cmd=initial; status='0tick' if p0==a.target else '1tick'
    else:
        # C: home local sweep; search for exact 0, track a <=1 fallback
        best2=(999,None,None)
        for d in [0]+[x for k in range(1,a.local_range+1) for x in (k,-k)]:
            c=initial+d
            if c<0 or c>1000: continue
            move(a.axis,POSE[a.axis]); p=move(a.axis,c)
            if p is None: continue
            ae=abs(a.target-p)
            if ae<best2[0]: best2=(ae,p,c)
            if ae==0: break
        if best2[0]==1:
            # re-leave at the best home-referenced command
            move(a.axis,POSE[a.axis]); p=move(a.axis,best2[2]); final=p; final_cmd=best2[2]
            status='0tick' if final==a.target else ('1tick' if abs(final-a.target)==1 else 'fail')
        elif best2[0]==0:
            final=best2[1]; final_cmd=best2[2]; status='0tick'
        else:
            # D: above-approach for deadband-skipped internal gaps
            best3=(999,None,None,None)  # err, pos, high, ftry
            for off in (50,100,200,300,500):
                c_high=min(1000,a.target+off)
                for ftry in (a.target,a.target+1,a.target-1):
                    if ftry<0 or ftry>1000: continue
                    move(a.axis,POSE[a.axis]); move(a.axis,c_high); p=move(a.axis,ftry)
                    if p is None: continue
                    ae=abs(a.target-p)
                    if ae<best3[0]: best3=(ae,p,c_high,ftry)
                    if ae==0: break
                if best3[0]==0: break
            if best3[0]==0:
                final=best3[1]; final_cmd=best3[3]; status='0tick'
            elif best3[0]<=1:
                # replay the best above-approach sequence to leave at the measured state
                move(a.axis,POSE[a.axis]); move(a.axis,best3[2]); p=move(a.axis,best3[3])
                final=p; final_cmd=best3[3]
                status='0tick' if final==a.target else ('1tick' if abs(final-a.target)==1 else 'fail')
            else:
                final=best3[1]; final_cmd=best3[3] if best3[3] is not None else best2[2]
                status='fail'
                move(a.axis,POSE[a.axis])
err=final-a.target if final is not None else None
print('RESULT axis',a.axis,'target',a.target,'final',final,'error',err,'status',status,'temp',temp(a.axis),flush=True)
sys.exit(0 if status in ('0tick','1tick') else 1)
