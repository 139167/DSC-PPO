import time, csv, statistics, struct, queue
from ros_robot_controller.ros_robot_controller_sdk import Board, PacketFunction

SID=1; TARGET=125
STARTS=[0,20,40,60,80,100,110,115,118,121]
PF=PacketFunction.PACKET_FUNC_BUS_SERVO
b=Board(); b.enable_reception(True); time.sleep(0.5)

def read_cmd(cmd, fmt, timeout=0.8, retries=2):
    for _ in range(retries):
        while not b.bus_servo_queue.empty():
            try: b.bus_servo_queue.get_nowait()
            except Exception: pass
        with b.servo_read_lock:
            b.buf_write(PF, [cmd, SID])
            try: data=b.bus_servo_queue.get(timeout=timeout)
            except queue.Empty: continue
        sid_, c, success, *info = struct.unpack(fmt, data)
        if success != 0: continue
        return info
    return None

def read1():
    r=read_cmd(0x05,"<BBbh"); return r[0] if r else None
def temp():
    r=read_cmd(0x09,"<BBbB"); return r[0] if r else None
def med(n=7):
    vals=[]
    for _ in range(n):
        v=read1()
        if v is not None: vals.append(v)
        time.sleep(0.04)
    return statistics.median(vals) if vals else None
def move(t,d): b.bus_servo_set_position(d,[(SID,t)])

rows=[]; t0all=time.time()
print("START pos", read1(), "temp", temp(), flush=True)
for i,start_cmd in enumerate(STARTS,1):
    t0=time.time()
    move(start_cmd,2.0); time.sleep(4.0)
    start=med(7)
    move(TARGET,1.5); time.sleep(4.0)
    actual=med(7)
    e0=TARGET-actual
    cmds=[TARGET]; acts=[actual]; errs=[e0]
    cmd=TARGET; prev=actual
    for k in range(1,6):
        e=TARGET-actual
        if e==0: break
        new_cmd=cmd+e
        if new_cmd==cmd: new_cmd += 1 if e>0 else -1
        if abs(actual-prev)<=1 and abs(e)>1:
            new_cmd = cmd + (6 if e>0 else -6)
        new_cmd=max(0,min(1000,int(round(new_cmd))))
        cmd=new_cmd
        move(cmd,1.5); time.sleep(4.0)
        prev=actual; actual=med(7)
        cmds.append(cmd); acts.append(actual); errs.append(TARGET-actual)
    ef=TARGET-actual
    row=dict(trial=i,start_cmd=start_cmd,start_actual=start,gap=TARGET-start,
             initial_error=e0,final_error=ef,abs_initial=abs(e0),abs_final=abs(ef),
             corrections=len(cmds)-1,commands=";".join(map(str,cmds)),
             actuals=";".join(map(str,acts)),errors=";".join(map(str,errs)),
             temp=temp(),trial_s=round(time.time()-t0,1))
    rows.append(row)
    with open("/home/ubuntu/servo_lab/base_trim_more.csv","w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(row.keys())); w.writeheader(); w.writerows(rows)
    print("T%02d start_cmd=%d start_actual=%s gap=%d init_err=%+d final_err=%+d corr=%d cmds=%s errs=%s temp=%s" % (
        i,start_cmd,start,row["gap"],e0,ef,row["corrections"],row["commands"],row["errors"],row["temp"]), flush=True)

move(0,2.0); time.sleep(4.0)
print("RESTORED pos", med(7), "temp", temp(), flush=True)
print("SUMMARY n=%d mean_abs_initial=%.2f mean_abs_final=%.2f success_le1=%d/%d mean_corrections=%.1f total_min=%.1f" % (
    len(rows), statistics.mean(r["abs_initial"] for r in rows), statistics.mean(r["abs_final"] for r in rows),
    sum(1 for r in rows if r["abs_final"]<=1), len(rows), statistics.mean(r["corrections"] for r in rows),
    (time.time()-t0all)/60), flush=True)
