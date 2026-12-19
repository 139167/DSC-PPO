"""Base ID1: first vs second command, near vs far start, overshoot sweep.
Designed 2026-12-15; run when robot is reachable.
"""
import time, csv, statistics, struct, queue
from ros_robot_controller.ros_robot_controller_sdk import Board, PacketFunction

SID=1; TARGET=125; TRIALS=3
CONDS=[("A",[0,125]),("B",[0,131]),("C",[0,118,125]),
       ("D",[0,125,125]),("E",[0,125,131]),("F",[0,131,131]),
       ("G",[0,118,131])]
SWEEP=[126,127,128,129,130,132,133,134,135]
PF=PacketFunction.PACKET_FUNC_BUS_SERVO
b=Board(); b.enable_reception(True); time.sleep(0.5)

def read_cmd(cmd, fmt, timeout=0.8, retries=2):
    for _ in range(retries):
        while not b.bus_servo_queue.empty():
            try: b.bus_servo_queue.get_nowait()
            except Exception: pass
        with b.servo_read_lock:
            b.buf_write(PF,[cmd,SID])
            try: data=b.bus_servo_queue.get(timeout=timeout)
            except queue.Empty: continue
        sid_,c,success,*info=struct.unpack(fmt,data)
        if success != 0: continue
        return info
    return None

def read1():
    r=read_cmd(0x05,"<BBbh"); return r[0] if r else None
def temp():
    r=read_cmd(0x09,"<BBbB"); return r[0] if r else None
def med(n=5):
    vals=[]
    for _ in range(n):
        v=read1()
        if v is not None: vals.append(v)
        time.sleep(0.04)
    return statistics.median(vals) if vals else None
def move(t,d): b.bus_servo_set_position(d,[(SID,t)])

rows=[]; t0all=time.time()
def run_trial(kind, cond, trial, cmds):
    move(0,2.0); time.sleep(2.5); reset_actual=med(5)
    actuals=[reset_actual]
    for c in cmds[1:]:
        move(c,2.0); time.sleep(2.5); actuals.append(med(5))
    temp_now=temp()
    test_cmd=cmds[-1]
    start_actual=actuals[-2] if len(actuals)>=2 else None
    final=actuals[-1]
    first_cmd = cmds[1] if len(cmds)>=2 else None
    first_actual = actuals[1] if len(actuals)>=2 else None
    row=dict(kind=kind,condition=cond,trial=trial,commands=";".join(map(str,cmds)),
             actuals=";".join(str(x) for x in actuals),test_cmd=test_cmd,
             start_actual=start_actual,final=final,error=TARGET-final,
             first_target_cmd=first_cmd,first_target_actual=first_actual,
             first_error=None if first_actual is None else TARGET-first_actual,
             temp=temp_now,trial_s=round(time.time()-t0all,1))
    rows.append(row)
    with open("/home/ubuntu/servo_lab/base_sequence_test.csv","w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(row.keys())); w.writeheader(); w.writerows(rows)
    print("%s %s T%d cmds=%s acts=%s final_err=%+d temp=%s" % (
        kind,cond,trial,row["commands"],row["actuals"],
        row["error"],row["temp"]), flush=True)
    if temp_now is not None and temp_now > 65:
        print("COOLDOWN", temp_now, flush=True)
        move(0,2.0); time.sleep(2.5)
        tc=time.time()
        while time.time()-tc < 600:
            time.sleep(30)
            t2=temp()
            if t2 is not None and t2 <= 55: print("RESUME", t2, flush=True); break
        else: print("ABORT cooldown", flush=True)

print("START pos", read1(), "temp", temp(), flush=True)
for cond,cmds in CONDS:
    for tr in range(1,TRIALS+1):
        run_trial("cond",cond,tr,cmds)
for c in SWEEP:
    run_trial("sweep",str(c),1,[0,c])
move(0,2.0); time.sleep(2.5)
print("RESTORED", med(7), "temp", temp(), flush=True)
print("DONE rows", len(rows), "minutes", round((time.time()-t0all)/60,1), flush=True)
