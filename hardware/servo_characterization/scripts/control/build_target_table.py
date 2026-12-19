import argparse, pandas as pd, numpy as np, glob, os

ap=argparse.ArgumentParser()
ap.add_argument('--axis',type=int,required=True)
ap.add_argument('--files',nargs='+',required=True)
ap.add_argument('--out',required=True)
a=ap.parse_args()

dfs=[]
for f in a.files:
    d=pd.read_csv(f)
    dfs.append(d)
d=pd.concat(dfs,ignore_index=True)
# one settled position per command; average duplicate command positions if any
d['position']=pd.to_numeric(d['position'],errors='coerce')
d=d.dropna(subset=['position']).sort_values('command')
d=d.drop_duplicates('command',keep='last')
pos=d.set_index('command')['position'].to_dict()
cmds=sorted(pos)
temp_map=d.set_index('command')['temp'].to_dict()
s_home=d.set_index('command')['settle_home'].to_dict() if 'settle_home' in d else {}
s_tar=d.set_index('command')['settle'].to_dict() if 'settle' in d else {}
home_map=d.set_index('command')['home_pos'].to_dict() if 'home_pos' in d else {}

rows=[]
minp=min(pos.values()); maxp=max(pos.values())
for t in range(0,1001):
    best=min(cmds, key=lambda c:(abs(pos[c]-t), c))
    err=pos[best]-t
    ae=abs(err)
    if ae==0:
        cand=[c for c in cmds if pos[c]==t]
        best=float(np.median(cand)); best=int(round(best)); # median command on plateau
        # ensure the chosen int is a real command; if rounded not exact, choose closest candidate
        if best not in pos or pos[best]!=t:
            best=min(cand,key=lambda c:abs(c-np.median(cand)))
        err=0; status='0tick'
    elif ae==1:
        cand=[c for c in cmds if abs(pos[c]-t)==1]
        best=min(cand,key=lambda c:abs(c-np.median(cand)))
        err=pos[best]-t; status='1tick'
    else:
        if t<minp or t>maxp:
            status='unreachable'
        else:
            status='gap'
    rows.append(dict(axis=a.axis,target=t,command=int(best),position=int(pos[best]),error=int(err),
                     status=status,temp=(temp_map.get(int(best)) if temp_map else None),
                     home_pos=(home_map.get(int(best)) if home_map else None),
                     settle_home=(s_home.get(int(best)) if s_home else None),
                     settle=(s_tar.get(int(best)) if s_tar else None)))
out=pd.DataFrame(rows)
out.to_csv(a.out,index=False)
n0=(out.status=='0tick').sum(); n1=(out.status=='1tick').sum(); nu=(out.status=='unreachable').sum(); ng=(out.status=='gap').sum()
print('axis',a.axis,'targets',len(out),'0tick',n0,'1tick',n1,'unreachable',nu,
      '1tick_pct_reachable',round(100*n1/(n0+n1),2) if (n0+n1) else None,
      '1tick_pct_all',round(100*n1/len(out),2),
      'max_reachable_err',int(out[out.status!='unreachable'].error.abs().max()) if (n0+n1) else None)
print('unreachable targets:',out[out.status=='unreachable'].target.tolist())
