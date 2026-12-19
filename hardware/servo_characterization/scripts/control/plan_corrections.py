import argparse, pandas as pd, math
ap=argparse.ArgumentParser()
ap.add_argument('--table',required=True)
ap.add_argument('--out-targets',required=True)
ap.add_argument('--margin',type=int,default=20)
arg=ap.parse_args()
t=pd.read_csv(arg.table)
n0=(t.status=='0tick').sum(); n1=(t.status=='1tick').sum(); ng=(t.status=='gap').sum(); nu=(t.status=='unreachable').sum()
reachable=n0+n1+ng; allowed=math.floor(0.20*reachable)
gaps=t[t.status=='gap'].target.tolist(); ones=t[t.status=='1tick'].target.tolist()
# If accepting gaps as 1 tick still leaves n1+gaps <= allowed, only fix gaps, don't process ones
if n1+ng<=allowed:
    targets=gaps; stop=0; note='process gaps only (n1+gaps already <=20%)'
else:
    need=(n1+ng)-allowed
    stop=min(len(gaps)+len(ones), need+arg.margin)
    targets=gaps+ones; note=f'need at least {need} zeros; run stop={stop}'
open(arg.out_targets,'w').write('\n'.join(map(str,targets))+('\n' if targets else ''))
print('reachable',reachable,'n0',n0,'n1',n1,'gap',ng,'unreachable',nu,'allowed1',allowed,'need_zeros',max(0,n1+ng-allowed),'targets',len(targets),'stop',stop,note)
