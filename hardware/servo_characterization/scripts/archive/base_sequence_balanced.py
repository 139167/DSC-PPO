import time, random, csv, statistics, struct, queue
from ros_robot_controller.ros_robot_controller_sdk import Board, PacketFunction

SID=1; TARGET=125; BLOCKS=3
CONDS=[("A",[0,125]),("B",[0,131]),("C",[0,118,125]),("G",[0,118,131])]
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
order=[]
for blk in range(1,BLOCKS+1):
    block=[c for c in CONDS]
    random.Random(20261215+blk).shuffle(block)
    for cond,cmds in block:
        t0=time.time()
        move(0,2.0); time.sleep(2.5); reset=med(5)
        acts=[reset]
        for c in cmds[1:]:
            move(c,2.0); time.sleep(2.5); acts.append(med(5))
        row=dict(block=blk,condition=cond,commands=";".join(map(str,cmds)),
                 actuals=";".join(str(x) for x in acts),start_actual=acts[-2],
                 final=acts[-1],error=TARGET-acts[-1],temp=temp(),
                 trial_s=round(time.time()-t0,1))
        rows.append(row)
        with open("/home/ubuntu/servo_lab/base_sequence_balanced.csv","w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(row.keys())); w.writeheader(); w.writerows(rows)
        print("B%d %s cmds=%s acts=%s err=%+d temp=%s" % (
            blk,cond,row["commands"],row["actuals"],row["error"],row["temp"]), flush=True)
        if row["temp"] is not None and row["temp"] > 65:
            print("COOLDOWN", row["temp"], flush=True)
            move(0,2.0); time.sleep(2.5)
            tc=time.time()
            while time.time()-tc<600:
                time.sleep(30); t2=temp()
                if t2 is not None and t2<=55: print("RESUME", t2, flush=True); break
move(0,2.0); time.sleep(2.5)
print("RESTORED", med(7), "temp", temp(), flush=True)
print("DONE", len(rows), "minutes", round((time.time()-t0all)/60,1), flush=True)
