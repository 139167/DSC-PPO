import pandas as pd, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
h=pd.read_csv("/home/ubuntu/servo_lab/base_sequence_highn.csv")
means=[]; sds=[]; names=[]
# 125 from A/C
means.append(np.mean([h[h.condition=='A'].final.mean(), h[h.condition=='C'].final.mean()]))
sds.append(np.std(pd.concat([h[h.condition=='A'].final, h[h.condition=='C'].final]),ddof=1))
names.append(125)
# 129 H, 130 I, 132 J, 131 B/G/E second/F
for c in ['H','I','J']:
    means.append(h[h.condition==c].final.mean()); sds.append(h[h.condition==c].final.std(ddof=1)); names.append({'H':129,'I':130,'J':132}[c])
v131=pd.concat([h[h.condition=='B'].final, h[h.condition=='G'].final, h[h.condition=='E'].final, h[h.condition=='F'].final])
# For 131, B/G/F first and E second; use B/G/F first plus E second and F second? Keep simple: B/G/F first
v131=pd.concat([h[h.condition=='B'].final, h[h.condition=='G'].final, h[h.condition=='F'].first_actual])
means.append(v131.mean()); sds.append(v131.std(ddof=1)); names.append(131)
order=np.argsort(names); xs=np.array(names)[order]; ys=np.array(means)[order]; es=np.array(sds)[order]
fig,ax=plt.subplots(figsize=(7,4.5))
ax.errorbar(xs,ys,yerr=es,fmt="o",capsize=3,color="black",label="high-n mean ± sd")
xx=np.linspace(xs.min(),xs.max(),100)
for deg,style in [(1,"--"),(2,":")]:
    p=np.polyfit(xs,ys,deg); ax.plot(xx,np.polyval(p,xx),style,label="poly deg %d"%deg)
ax.axhline(125,color="#d62728",ls="--",lw=1,label="target 125 tick (30°)")
ax.axvline(129,color="#ff7f0e",ls=":",lw=1); ax.axvline(130,color="#2ca02c",ls=":",lw=1)
ax.annotate("31.0° = 129 → 123.8\n(29.7°)",xy=(129,123.8),xytext=(125.2,124.5),fontsize=8,color="#ff7f0e")
ax.annotate("31.2° = 130 → 125.0\n(30.0°)",xy=(130,125),xytext=(130.3,122.8),fontsize=8,color="#2ca02c")
ax.set_xlabel("commanded position (tick, 1 tick = 0.24°)"); ax.set_ylabel("actual position (tick)")
ax.set_title("High-n base ID1: command vs actual (38–58 °C, n=4–5)")
ax.legend(fontsize=8); ax.grid(alpha=0.3); fig.tight_layout()
fig.savefig("/home/ubuntu/servo_lab/base_sequence_highn_fit.png")
print("saved", list(zip(xs.tolist(),ys.round(2).tolist())))
