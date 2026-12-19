import time, json, csv, statistics, struct, queue
from ros_robot_controller.ros_robot_controller_sdk import Board, PacketFunction

SID = 1; TARGET = 125; N = 10
PF = PacketFunction.PACKET_FUNC_BUS_SERVO
b = Board(); b.enable_reception(True); time.sleep(0.5)

def read_cmd(cmd, fmt, timeout=0.8, retries=2):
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
def med(n=7):
    vals=[]
    for _ in range(n):
        v=read1()
        if v is not None: vals.append(v)
        time.sleep(0.04)
    return statistics.median(vals) if vals else None
def move(tgt, dur): b.bus_servo_set_position(dur, [(SID, tgt)])

rows=[]; t0all=time.time()
print("START pos", read1(), "temp", temp(), flush=True)
for i in range(1, N+1):
    t0=time.time()
    move(0, 2.0); time.sleep(4.5)
    start = med(7)
    move(TARGET, 1.5); time.sleep(4.0)
    actual = med(7)
    e0 = TARGET - actual
    cmds=[TARGET]; acts=[actual]; errs=[e0]
    cmd=TARGET; prev_actual=actual
    for k in range(1, 4):
        e = TARGET - actual
        if abs(e) <= 1: break
        new_cmd = TARGET + e
        if abs(new_cmd - cmd) <= 1 and abs(actual - prev_actual) <= 1:
            new_cmd += 6 if e > 0 else -6
        new_cmd = max(0, min(1000, int(round(new_cmd))))
        if new_cmd == cmd:
            new_cmd = max(0, min(1000, cmd + (2 if e > 0 else -2)))
        cmd = new_cmd
        move(cmd, 1.5); time.sleep(4.0)
        prev_actual = actual
        actual = med(7)
        cmds.append(cmd); acts.append(actual); errs.append(TARGET - actual)
    final = actual; ef = TARGET - final
    row = dict(trial=i, start=start, target=TARGET, initial_cmd=TARGET, initial_actual=acts[0],
               initial_error=e0, corrected_cmd=cmds[-1], final_actual=final, final_error=ef,
               abs_initial=abs(e0), abs_final=abs(ef), corrections=len(cmds)-1,
               commands=";".join(map(str,cmds)), actuals=";".join(map(str,acts)),
               errors=";".join(map(str,errs)), temp=temp(), trial_s=round(time.time()-t0,1))
    rows.append(row)
    with open("/home/ubuntu/servo_lab/base_trim_test.csv","w",newline="") as f:
        w=csv.DictWriter(f, fieldnames=list(row.keys())); w.writeheader(); w.writerows(rows)
    print("T%02d start=%s init_err=%+d (%d) -> final_err=%+d (%d) in %d corr, cmd=%s temp=%s" % (
        i, start, e0, acts[0], ef, final, len(cmds)-1, commanded_str if False else cmds[-1], row["temp"]), flush=True)

move(0, 2.0); time.sleep(4.5)
print("RESTORED pos", med(7), "temp", temp(), flush=True)
print("SUMMARY n=%d mean_abs_initial=%.2f mean_abs_final=%.2f success(|e|<=1)=%d/%d total_min=%.1f" % (
    len(rows), statistics.mean(r["abs_initial"] for r in rows), statistics.mean(r["abs_final"] for r in rows),
    sum(1 for r in rows if r["abs_final"]<=1), len(rows), (time.time()-t0all)/60), flush=True)
