import time, statistics, struct, queue, csv, argparse, os
from ros_robot_controller.ros_robot_controller_sdk import Board, PacketFunction

IDS=[1,2,3,4,5,10]
BASE_TABLE={125:130}
BASE_CMD={3: 3, 4: 6, 5: 7, 6: 8, 7: 9, 8: 10, 9: 11, 10: 12, 11: 14, 12: 15, 13: 16, 14: 17, 15: 18, 16: 19, 17: 20, 18: 21, 19: 23, 20: 23, 21: 24, 22: 26, 23: 26, 24: 27, 25: 28, 26: 29, 27: 31, 28: 32, 29: 33, 30: 33, 31: 35, 32: 36, 33: 37, 34: 37, 35: 38, 36: 39, 37: 41, 38: 42, 39: 43, 40: 44, 41: 44, 42: 45, 43: 46, 44: 48, 45: 49, 46: 50, 47: 51, 48: 52, 49: 54, 50: 53, 51: 55, 52: 56, 53: 57, 54: 58, 55: 60, 56: 61, 57: 62, 58: 63, 59: 63, 60: 64, 61: 65, 62: 66, 63: 67, 64: 68, 65: 69, 66: 71, 67: 72, 68: 73, 69: 73, 70: 75, 71: 75, 72: 77, 73: 78, 74: 78, 75: 79, 76: 81, 77: 82, 78: 84, 79: 84, 80: 85, 81: 86, 82: 87, 83: 88, 84: 88, 85: 90, 86: 91, 87: 92, 88: 93, 89: 94, 90: 95, 91: 96, 92: 98, 93: 99, 94: 101, 95: 101, 96: 102, 97: 104, 98: 106, 99: 107, 100: 108}
PF=PacketFunction.PACKET_FUNC_BUS_SERVO
b=Board(); b.enable_reception(True); time.sleep(0.5)

def read_cmd(sid,cmd,fmt,timeout=0.5,retries=3):
    for _ in range(retries):
        while not b.bus_servo_queue.empty():
            try: b.bus_servo_queue.get_nowait()
            except Exception: pass
        with b.servo_read_lock:
            b.buf_write(PF,[cmd,sid])
            try: data=b.bus_servo_queue.get(timeout=timeout)
            except queue.Empty: continue
        if len(data)!=struct.calcsize(fmt):
            continue
        sid_,c,success,*info=struct.unpack(fmt,data)
        if success!=0: continue
        return info
    return None
def pos(sid):
    r=read_cmd(sid,0x05,"<BBbh"); return r[0] if r else None
def temp(sid=1):
    r=read_cmd(sid,0x09,"<BBbB"); return r[0] if r else None
def med(sid,n=5):
    vals=[]
    for _ in range(n):
        v=pos(sid)
        if v is not None: vals.append(v)
        time.sleep(0.04)
    return statistics.median(vals) if vals else None
def send(poses,d=1.5):
    b.bus_servo_set_position(d,[(s,p) for s,p in poses])
def lock(axis,target,max_steps=30,home=0):
    cmd=(BASE_CMD.get(target,BASE_TABLE.get(target,target))) if axis==1 else target
    start_cmd=cmd
    prev=None
    for step in range(1,max_steps+1):
        send([(axis,cmd)],1.5); time.sleep(1.4)
        p=med(axis,5)
        if p is None: return None,step,'read_fail',cmd
        e=target-p
        if e==0 or (abs(e)==1 and (step>=30 or target in (29,38,53,64,83,91))): return p,step,('0tick' if e==0 else '1tick'),cmd
        if prev is not None and p==prev and abs(e)>0:
            cmd += 6 if e>0 else -6
        else:
            cmd += int(round(1.0*e))
        cmd=max(0,min(1000,cmd)); prev=p
    p=med(axis,5)
    if p is not None and abs(p-target)==1:
        return p,max_steps,'1tick',cmd
    # fallback: home-referenced local sweep near the initial one-shot command
    best=(abs(p-target) if p is not None else 999),p,cmd
    offsets=[0]+[d for k in range(1,11) for d in (k,-k)]
    for d in offsets:
        c=start_cmd+d
        if c<0 or c>1000: continue
        send([(axis,home)],1.5); time.sleep(1.2)
        send([(axis,c)],1.5); time.sleep(1.4); m=med(axis,5)
        if m is None: continue
        err=abs(m-target)
        if err<best[0]: best=(err,m,c)
        if best[0]==0: break
    b_err,b_p,b_c=best
    status='0tick' if b_err==0 else ('1tick' if b_err==1 else 'fail')
    return b_p,max_steps+1,status,b_c

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--axis',type=int,default=1)
    ap.add_argument('--home',type=int,default=0)
    ap.add_argument('--start',type=int,default=0)
    ap.add_argument('--end',type=int,default=100)
    ap.add_argument('--out',default='/home/ubuntu/servo_lab/full_table_pilot.csv')
    a=ap.parse_args()
    # hold other joints at their current positions; only axis moves
    others={sid:med(sid,5) for sid in IDS if sid!=a.axis}
    send([(sid,others[sid]) for sid in others],1.5); time.sleep(2.0)
    rows=[]
    print('START axis',a.axis,'home',a.home,'targets',a.start,a.end,'others',others,'temp',temp(),flush=True)
    for t in range(a.start,a.end+1):
        # return to home, then go to target from below (fixed direction/home)
        send([(a.axis,a.home)],1.5); time.sleep(1.2)
        p,n,status,usedcmd=lock(a.axis,t,home=a.home)
        row=dict(axis=a.axis,target=t,home=a.home,start=a.home,final=p,error=(p-t if p is not None else None),
                 status=status,steps=n,command=usedcmd,temp=temp(),time=time.time())
        rows.append(row)
        with open(a.out,'w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(row.keys())); w.writeheader(); w.writerows(rows)
        if (t-a.start)%10==0:
            print('target',t,'final',p,'err',row['error'],status,'steps',n,'temp',row['temp'],flush=True)
    # stats
    vals=[r['error'] for r in rows if r['error'] is not None]
    n0=sum(1 for e in vals if e==0); n1=sum(1 for e in vals if abs(e)==1); bad=sum(1 for e in vals if abs(e)>1)
    print('DONE',len(rows),'n0',n0,'n1',n1,'bad',bad,'1tick_pct',round(100*n1/len(vals),2),'max',max(abs(e) for e in vals),'temp',temp(),flush=True)
    # leave at last target
    print('END', {sid:med(sid,5) for sid in IDS}, flush=True)
if __name__=='__main__': main()
