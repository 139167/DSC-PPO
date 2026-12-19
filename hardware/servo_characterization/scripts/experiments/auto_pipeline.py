import subprocess, sys, os, math, time
import pandas as pd, numpy as np
BASE='/home/ubuntu/servo_lab'
def run(args, check=True):
    print('RUN', ' '.join(map(str,args)), flush=True)
    r=subprocess.run(args,cwd=BASE)
    if check and r.returncode!=0:
        print('FAILED returncode',r.returncode,'args',args,flush=True)
        raise SystemExit(1)
    return r
def build_plan(axis, sweep_file, home):
    table=f'{BASE}/axis{axis}_target_table.csv'
    targets=f'{BASE}/axis{axis}_correction_targets.txt'
    corr=f'{BASE}/axis{axis}_corrections.csv'
    merged=f'{BASE}/axis{axis}_target_table_v2.csv'
    run([sys.executable,'build_target_table.py','--axis',str(axis),'--files',sweep_file,'--out',table])
    t=pd.read_csv(table)
    n0=(t.status=='0tick').sum(); n1=(t.status=='1tick').sum(); ng=(t.status=='gap').sum(); nu=(t.status=='unreachable').sum()
    reachable=int(n0+n1+ng); allowed=math.floor(0.20*reachable)
    gaps=t[t.status=='gap'].target.tolist(); ones=t[t.status=='1tick'].target.tolist()
    if n1+ng<=allowed:
        targets_list=gaps; stop=0; note='gaps only (1-tick already <=20% worst-case)'
    else:
        need=int((n1+ng)-allowed); stop=min(len(gaps)+len(ones), need+10)
        targets_list=gaps+ones; note=f'need_zeros={need}; stop_after_zeros={stop}'
    open(targets,'w').write('\n'.join(map(str,targets_list))+('\n' if targets_list else ''))
    print(f'PLAN axis {axis}: reachable={reachable} n0={n0} n1={n1} gaps={ng} unreachable={nu} allowed1={allowed} targets={len(targets_list)} stop={stop} ({note})',flush=True)
    if targets_list:
        run([sys.executable,'lock_targets_settle.py','--axis',str(axis),'--home',str(home),'--table',table,'--targets-file',targets,'--out',corr,'--max-steps','5','--local-range','10','--stop-after-zeros',str(stop),'--temp-limit','70','--temp-resume','60'])
        run([sys.executable,'merge_corrections.py','--table',table,'--corrections',corr,'--out',merged])
    else:
        print('No correction targets; raw table used.',flush=True)
def goto_standard():
    run([sys.executable,'goto_standard.py'])
# check shoulder sweep completeness
sw2=f'{BASE}/cmd_settle_axis2_0_1000.csv'
if not os.path.exists(sw2) or sum(1 for _ in open(sw2))<1002:
    print('ABORT: shoulder sweep incomplete',flush=True); sys.exit(2)
print('START pipeline',time.strftime('%Y-%m-%d %H:%M:%S'),flush=True)
goto_standard()
build_plan(2,sw2,589)
goto_standard()
axes=[(3,868),(4,999),(5,520),(10,524)]
for axis,home in axes:
    print('=== AXIS',axis,'home',home,'===',flush=True)
    run([sys.executable,'ramp_probe.py','--axis',str(axis),'--home',str(home),'--step','50'])
    sweep=f'{BASE}/cmd_settle_axis{axis}_0_1000.csv'
    run([sys.executable,'sweep_cmd_settle.py','--axis',str(axis),'--home',str(home),'--start','0','--end','1000','--out',sweep,'--temp-limit','70','--temp-resume','60'])
    build_plan(axis,sweep,home)
    goto_standard()
print('PIPELINE DONE',time.strftime('%Y-%m-%d %H:%M:%S'),flush=True)
