import pandas as pd, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

main=pd.read_csv("/home/ubuntu/servo_lab/base_sequence_test.csv")
bal=pd.read_csv("/home/ubuntu/servo_lab/base_sequence_balanced.csv")
sw=main[main.kind=="sweep"]
means={125: bal[bal.condition.isin(["A","C"])].final.mean(),
       131: bal[bal.condition.isin(["B","G"])].final.mean()}
for _,r in sw.iterrows(): means[int(r.test_cmd)]=r.final
xs=np.array(sorted(means)); ys=np.array([means[x] for x in xs],dtype=float)

fig,ax=plt.subplots(figsize=(7.2,4.6))
ax.step(xs,ys,where="mid",color="black",lw=1.5,label="lookup / staircase")
ax.scatter(xs,ys,s=30,color="black",zorder=3)
for deg,style in [(1,"--"),(3,":"),(5,"-.")]:
    p=np.polyfit(xs,ys,deg)
    xx=np.linspace(xs.min(),xs.max(),200)
    ax.plot(xx,np.polyval(p,xx),style,lw=1.2,label="poly deg %d"%deg)
ax.axhline(125,color="#d62728",ls="--",lw=1,label="target 125 tick (30°)")
ax.axvline(129,color="#ff7f0e",ls=":",lw=1)
ax.axvline(131,color="#2ca02c",ls=":",lw=1)
ax.annotate("31° = 129 → 120\n(28.8°)",xy=(129,120),xytext=(125.3,121.5),fontsize=8,color="#ff7f0e")
ax.annotate("31.44° = 131 → 126\n(30.24°)",xy=(131,126),xytext=(131.3,122.5),fontsize=8,color="#2ca02c")
ax.set_xlabel("commanded position (tick, 1 tick = 0.24°)"); ax.set_ylabel("actual position (tick)")
ax.set_title("Base ID1: command vs actual (from 0, 51–54 °C)")
ax.legend(fontsize=8); ax.grid(alpha=0.3); fig.tight_layout()
fig.savefig("/home/ubuntu/servo_lab/base_sequence_fit.png")
print("saved")
