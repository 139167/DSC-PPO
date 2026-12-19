import pandas as pd, os, json, math
BASE='report_20261215/data'
HOME={1:0,2:589,3:868,4:999,5:520,10:524}
files={1:'axis1_target_table_final.csv',2:'axis2_target_table_v2.csv',3:'axis3_target_table_v2.csv',4:'axis4_target_table_v2.csv',5:'axis5_target_table_v2.csv',10:'axis10_target_table_v2.csv'}
fallback={a:f'axis{a}_target_table.csv' for a in [2,3,4,5,10]}
cols=['axis','target','home','command','final_cmd','position','error','status','method','seq','temp','home_pos','settle_home','settle','correction_steps','note']
out=[]; summary=[]
for axis in [1,2,3,4,5,10]:
    f=os.path.join(BASE, files[axis])
    if not os.path.exists(f):
        f=os.path.join(BASE, fallback.get(axis,''))
    if not os.path.exists(f):
        print('MISSING axis',axis,f); continue
    d=pd.read_csv(f)
    d['axis']=axis
    d['home']=HOME[axis]
    if 'method' not in d: d['method']='sweep'
    d['method']=d['method'].fillna('sweep')
    if 'note' not in d: d['note']=''
    d['note']=d['note'].fillna('')
    for c in cols:
        if c not in d: d[c]=''
    d=d[cols]
    n0=(d.status=='0tick').sum(); n1=(d.status=='1tick').sum(); ng=(d.status=='gap').sum(); nu=(d.status=='unreachable').sum()
    reach=n0+n1+ng
    mx=d[d.status.isin(['0tick','1tick','gap'])].error.abs().max()
    gaps=d[d.status=='gap'].target.tolist()
    unreach=d[d.status=='unreachable'].target.tolist()
    summary.append(dict(axis=axis,rows=len(d),n0=int(n0),n1=int(n1),gaps=int(ng),unreachable=int(nu),
                        one_tick_pct=round(100*n1/reach,2) if reach else None,max_reachable_error=float(mx) if reach else None,
                        gap_targets=gaps,unreachable_targets=unreach))
    out.append(d)
    print('axis',axis,'rows',len(d),'0',n0,'1',n1,'gap',ng,'unreach',nu,'1tick%',round(100*n1/reach,2) if reach else None,'max',mx,'gaps',gaps)
full=pd.concat(out,ignore_index=True)
full.to_csv(os.path.join(BASE,'all_axes_target_table.csv'),index=False)
with open(os.path.join(BASE,'all_axes_summary.json'),'w') as f: json.dump(summary,f,indent=2,default=str)
print('wrote all_axes_target_table.csv rows',len(full))
