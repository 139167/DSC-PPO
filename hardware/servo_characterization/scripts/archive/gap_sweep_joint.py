#!/usr/bin/env python3
"""Gap sweep on an arbitrary bus servo. Default: ID5 wrist roll, target 500."""
import time, json, csv, random, statistics, struct, queue, argparse, sys
from ros_robot_controller.ros_robot_controller_sdk import Board, PacketFunction

PF = PacketFunction.PACKET_FUNC_BUS_SERVO
DUR = 1.5; SETTLE_DOWN = 1.0; SAMPLE = 2.0; DT = 0.1
TEMP_COOL = 60.0; TEMP_RESUME = 52.0; TEMP_ABORT = 75.0; MAX_HOURS = 4.0
SPEC = [(1,4,100),(2,8,100),(3,12,100),(4,17,100),(5,21,100),(6,25,100),
        (8,33,60),(10,42,60),(12,50,60),(15,62,60),(20,83,50),(25,104,50),(30,125,60)]

ap = argparse.ArgumentParser()
ap.add_argument("--sid", type=int, default=5)
ap.add_argument("--target", type=int, default=500)
ap.add_argument("--pilot", action="store_true")
ap.add_argument("--max-trials", type=int, default=0)
args = ap.parse_args()
SID, TARGET = args.sid, args.target

b = Board(); b.enable_reception(True); time.sleep(0.5)

def read_cmd(cmd, fmt, timeout=0.7, retries=2):
    for _ in range(retries):
        while not b.bus_servo_queue.empty():
            try: b.bus_servo_queue.get_nowait()
            except Exception: pass
        with b.servo_read_lock:
            b.buf_write(PF, [cmd, SID])
            try: data = b.bus_servo_queue.get(timeout=timeout)
            except queue.Empty: continue
        sid_, c, success, *info = struct.unpack(fmt, data)
        if success != 0: continue
        return info
    return None

def read1():
    r = read_cmd(0x05, "<BBbh"); return r[0] if r else None
def temp():
    r = read_cmd(0x09, "<BBbB"); return r[0] if r else None
def med(n=5):
    vals=[]
    for _ in range(n):
        v=read1()
        if v is not None: vals.append(v)
        time.sleep(0.04)
    return statistics.median(vals) if vals else None
def move(tgt, dur): b.bus_servo_set_position(dur, [(SID, tgt)])

if args.pilot:
    schedule = [(d,t) for d,t,_ in SPEC]
    csv_path = "/home/ubuntu/servo_lab/gap_j%d_pilot.csv" % SID
    jsonl_path = "/home/ubuntu/servo_lab/gap_j%d_pilot.jsonl" % SID
else:
    schedule=[]
    for d,t,n in SPEC: schedule += [(d,t)]*n
    random.Random(20261213).shuffle(schedule)
    if args.max_trials: schedule=schedule[:args.max_trials]
    csv_path = "/home/ubuntu/servo_lab/gap_j%d_t%d.csv" % (SID, TARGET)
    jsonl_path = "/home/ubuntu/servo_lab/gap_j%d_t%d.jsonl" % (SID, TARGET)

print("sid",SID,"target",TARGET,"schedule",len(schedule),"pilot",args.pilot,"temp",temp(),"pos",read1(), flush=True)
move(TARGET, 2.0); time.sleep(2.5)
print("init pos", med(7), "temp", temp(), flush=True)

rows=[]; t_start=time.time(); fails=0
open(jsonl_path,"w").close()
for i,(deg,ticks) in enumerate(schedule,1):
    if time.time()-t_start > MAX_HOURS*3600:
        print("ABORT max hours", flush=True); break
    t0=time.time(); t=temp()
    if t is not None and t > TEMP_ABORT:
        print("ABORT overtemp", t, flush=True); break
    if t is not None and t > TEMP_COOL:
        p=med(5)
        if p is not None:
            move(p, 1.0); time.sleep(1.2)
        print("COOLDOWN temp", t, "hold", p, flush=True)
        tc=time.time()
        while time.time()-tc < 1200:
            time.sleep(30)
            t2=temp()
            if t2 is not None and t2 <= TEMP_RESUME:
                print("RESUME temp", t2, flush=True); t=t2; break
        else:
            print("ABORT cooldown timeout", flush=True); break
    start_cmd = TARGET - ticks
    move(start_cmd, DUR); time.sleep(DUR+SETTLE_DOWN)
    start = med(5)
    if start is None:
        fails+=1; print("READ FAIL start", i, flush=True)
        if fails>=5: print("ABORT read failures", flush=True); break
        continue
    move(TARGET, DUR)
    ts=time.time(); samples=[]
    while time.time()-ts < SAMPLE:
        samples.append([round(time.time()-ts,2), read1()]); time.sleep(DT)
    valid=[p for _,p in samples if p is not None]
    if len(valid)<3:
        fails+=1; print("READ FAIL final", i, flush=True)
        if fails>=5: print("ABORT read failures", flush=True); break
        continue
    fails=0; tail=valid[-5:]; final=statistics.median(tail)
    p_end=None
    for tt,pp in samples:
        if pp is not None and abs(tt-DUR)<=0.06: p_end=pp; break
    row=dict(trial=i, sid=SID, gap_deg=deg, gap_ticks=ticks, start_cmd=start_cmd, start=start,
             start_err=start-start_cmd, target=TARGET, final=final, final_min=min(tail), final_max=max(tail),
             p_at_end=p_end, step_actual=final-start, step_cmd=ticks, step_err=(final-start)-ticks,
             eff=round((final-start)/ticks,4), err_ticks=final-TARGET, err_deg=round((final-TARGET)*0.24,3),
             temp=t, trial_s=round(time.time()-t0,2), elapsed_s=round(time.time()-t_start,1))
    rows.append(row)
    with open(csv_path,"w",newline="") as f:
        w=csv.DictWriter(f, fieldnames=list(row.keys())); w.writeheader(); w.writerows(rows)
    with open(jsonl_path,"a") as f:
        f.write(json.dumps({"trial":i,"gap_deg":deg,"gap_ticks":ticks,"traj":samples})+"\n")
    print("T%04d gap=%dt(%.2fdeg) start=%s(cmd%d) final=%s step=%s/%d err=%s temp=%s %.1fs" % (
        i,ticks,deg,start,start_cmd,final,final-start,ticks,final-TARGET,t,time.time()-t0), flush=True)

print("DONE n=%d temp=%s" % (len(rows), temp()), flush=True)
try:
    move(TARGET,2.0); time.sleep(2.5)
    print("RESTORED pos", med(7), "temp", temp(), flush=True)
except Exception as e:
    print("restore err", e, flush=True)
