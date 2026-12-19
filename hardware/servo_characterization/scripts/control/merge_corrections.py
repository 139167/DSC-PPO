import argparse, pandas as pd
ap=argparse.ArgumentParser()
ap.add_argument('--table',required=True)
ap.add_argument('--corrections',required=True)
ap.add_argument('--out',required=True)
arg=ap.parse_args()
t=pd.read_csv(arg.table)
try:
    c=pd.read_csv(arg.corrections)
except Exception:
    c=pd.DataFrame()
if len(c):
    cmap={int(r.target):r for r in c.itertuples()}
    for i,row in t.iterrows():
        r=cmap.get(int(row.target))
        if r is None: continue
        final=r.final
        err=(final-row.target) if pd.notna(final) else None
        if err==0: status='0tick'
        elif err is not None and abs(err)==1: status='1tick'
        elif err is not None and abs(err)>1: status='gap' if (row.target>t.command.min() and row.target<t.command.max()) else 'unreachable'
        else: status='fail'
        t.at[i,'status']=status
        if pd.notna(final):
            t.at[i,'position']=int(final); t.at[i,'error']=int(err)
            t.at[i,'final_cmd']=int(r.final_cmd) if pd.notna(r.final_cmd) else None
            t.at[i,'method']='lock'
            t.at[i,'seq']=r.seq
            t.at[i,'correction_steps']=r.steps
            t.at[i,'temp']=r.temp
        else:
            t.at[i,'method']='lock_fail'
    # columns defaults
    for col in ['final_cmd','method','seq','correction_steps']:
        if col not in t: t[col]=None
    t['method']=t['method'].fillna('sweep')
else:
    t['method']='sweep'
t.to_csv(arg.out,index=False)
n0=(t.status=='0tick').sum(); n1=(t.status=='1tick').sum(); ng=(t.status=='gap').sum(); nu=(t.status=='unreachable').sum()
print('rows',len(t),'0',n0,'1',n1,'gap',ng,'unreachable',nu,'1pct(reachable)',round(100*n1/(n0+n1),2) if (n0+n1) else None,'maxreachable',int(t[t.status.isin(['0tick','1tick','gap'])].error.abs().max()) if (n0+n1+ng) else None)
print('unreachable',t[t.status=='unreachable'].target.tolist())
print('gap',t[t.status=='gap'].target.tolist())
