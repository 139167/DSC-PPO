import subprocess, sys, os, time
import pandas as pd
BASE='/home/ubuntu/servo_lab'
def run(args):
    print('RUN',' '.join(map(str,args)),flush=True)
    r=subprocess.run(args,cwd=BASE)
    if r.returncode!=0:
        print('FAILED returncode',r.returncode,'args',args,flush=True)
        raise SystemExit(1)
print('START raw pipeline',time.strftime('%Y-%m-%d %H:%M:%S'),flush=True)
run([sys.executable,'goto_standard.py'])
for axis,home in [(4,999),(5,520),(10,524)]:
    print('=== RAW AXIS',axis,'home',home,'===',flush=True)
    run([sys.executable,'ramp_probe.py','--axis',str(axis),'--home',str(home),'--step','50'])
    sweep=f'{BASE}/cmd_settle_axis{axis}_0_1000.csv'
    run([sys.executable,'sweep_cmd_settle.py','--axis',str(axis),'--home',str(home),'--start','0','--end','1000','--out',sweep,'--temp-limit','70','--temp-resume','60'])
    table=f'{BASE}/axis{axis}_target_table.csv'
    run([sys.executable,'build_target_table.py','--axis',str(axis),'--files',sweep,'--out',table])
    t=pd.read_csv(table)
    n0=(t.status=='0tick').sum(); n1=(t.status=='1tick').sum(); ng=(t.status=='gap').sum(); nu=(t.status=='unreachable').sum()
    reach=int(n0+n1+ng)
    print(f'RAW STATS axis {axis}: n0={n0} n1={n1} gaps={ng} unreach={nu} pct0={100*n0/max(reach,1):.2f}',flush=True)
    run([sys.executable,'goto_standard.py'])
print('RAW PIPELINE DONE',time.strftime('%Y-%m-%d %H:%M:%S'),flush=True)
