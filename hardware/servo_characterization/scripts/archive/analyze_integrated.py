import pandas as pd, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

base = pd.read_csv("/home/ubuntu/servo_lab/gap_sweep.csv")
id2  = pd.read_csv("/home/ubuntu/servo_lab/multi_sweep.csv")
id5  = pd.read_csv("/home/ubuntu/servo_lab/gap_j5_pilot.csv")

def agg(d):
    return d.groupby("gap_ticks").agg(n=("trial","count"), step=("step_actual","mean"),
        step_sd=("step_actual","std"), eff=("eff","mean"), err=("err_ticks","mean")).reset_index()

base_clean = base[base.temp <= 62]
gb, g2, g5 = agg(base_clean), agg(id2), agg(id5)
def fit(g, min_gap=20):
    d = g[g.gap_ticks >= min_gap]
    a, b = np.polyfit(d.gap_ticks, d.step, 1)
    return a, b, -b/a
fb = fit(gb); f2 = fit(g2); f5 = fit(g5)
print("base deadband %.2f, id2 %.2f, id5 %.2f" % (fb[2], f2[2], f5[2]))

rows = [
 dict(joint="base_id1", label="Base ID1", n=len(base), deadband_tick=round(fb[2],2), deadband_deg=round(fb[2]*0.24,2),
      err_mean=round(base[base.temp<=56].err_ticks.mean(),2), err_deg=round(base[base.temp<=56].err_ticks.mean()*0.24,2),
      temp_min=int(base.temp.min()), temp_max=85, note="早期 −5.78；后期漂到 −14.6；停止时 85°C"),
 dict(joint="id2", label="肩 ID2（带载）", n=len(id2), deadband_tick=round(f2[2],2), deadband_deg=round(f2[2]*0.24,2),
      err_mean=round(id2.err_ticks.mean(),2), err_deg=round(id2.err_ticks.mean()*0.24,2),
      temp_min=int(id2.temp.min()), temp_max=int(id2.temp.max()), note="剔除 1 个 −24 异常点后 −1.88±0.36"),
 dict(joint="id5", label="腕 ID5（空载）", n=len(id5), deadband_tick=round(f5[2],2), deadband_deg=round(f5[2]*0.24,2),
      err_mean=round(id5.err_ticks.mean(),2), err_deg=round(id5.err_ticks.mean()*0.24,2),
      temp_min=int(id5.temp.min()), temp_max=int(id5.temp.max()), note="仅 13 次试点"),
]
pd.DataFrame(rows).to_csv("/home/ubuntu/servo_lab/integrated_summary.csv", index=False)
print(pd.DataFrame(rows).to_string(index=False))

C = {"base":"#1f77b4","id2":"#2ca02c","id5":"#ff7f0e"}
plt.rcParams.update({"figure.dpi":160})

# 1 deadband comparison
fig, ax = plt.subplots(figsize=(7.2,4.6))
for g, f, c, lab in [(gb,fb,C["base"],"Base ID1 (n=%d)"%len(base_clean)),
                     (g2,f2,C["id2"],"Shoulder ID2 (n=%d)"%len(id2)),
                     (g5,f5,C["id5"],"Wrist ID5 (n=%d)"%len(id5))]:
    ax.errorbar(g.gap_ticks, g.step, yerr=g.step_sd, fmt="o", ms=3, capsize=2, color=c, label=lab)
    xx=np.linspace(0,125,50); ax.plot(xx, f[0]*xx+f[1], ":", color=c, lw=1)
ax.plot([0,125],[0,125],"--",color="gray",label="ideal")
ax.set_xlabel("commanded gap (tick, 1 tick = 0.24°)"); ax.set_ylabel("actual step (tick)")
ax.set_title("Same HTD-25H, three axes: deadband comparison")
ax.legend(fontsize=8); ax.grid(alpha=0.3); fig.tight_layout()
fig.savefig("/home/ubuntu/servo_lab/integ_step.png")

# 2 error drift
fig, ax = plt.subplots(figsize=(7.4,4.4))
ax.scatter(base.trial, base.err_ticks, s=4, color=C["base"], alpha=0.25)
ax.plot(base.trial, base.err_ticks.rolling(40,center=True).mean(), color=C["base"], lw=2, label="Base ID1")
ax.scatter(id2.trial, id2.err_ticks, s=4, color=C["id2"], alpha=0.18)
ax.plot(id2.trial, id2.err_ticks.rolling(60,center=True).mean(), color=C["id2"], lw=2, label="Shoulder ID2")
ax.axhline(0,color="gray",ls="--")
ax.set_xlabel("trial"); ax.set_ylabel("final error (tick)")
ax.set_title("Position error over repeated cycles: base axis vs shoulder")
ax.legend(fontsize=9); ax.grid(alpha=0.3); fig.tight_layout()
fig.savefig("/home/ubuntu/servo_lab/integ_err.png")

# 3 temperature
fig, ax = plt.subplots(figsize=(7.4,4.2))
ax.plot(base.trial, base.temp, color=C["base"], lw=1.2, label="Base ID1")
ax.plot(id2.trial, id2.temp, color=C["id2"], lw=1.0, label="Shoulder ID2")
ax.axhline(85,color="#d62728",ls=":",lw=1); ax.text(10,85.5,"servo limit 85°C",color="#d62728",fontsize=8)
ax.set_xlabel("trial"); ax.set_ylabel("temperature (°C)")
ax.set_title("Temperature over the runs")
ax.legend(fontsize=9); ax.grid(alpha=0.3); fig.tight_layout()
fig.savefig("/home/ubuntu/servo_lab/integ_temp.png")

# 4 bars
fig, (ax1,ax2) = plt.subplots(1,2,figsize=(8.4,3.9))
labels=["Base ID1","Shoulder ID2","Wrist ID5"]
ax1.bar(labels,[rows[0]["deadband_tick"],rows[1]["deadband_tick"],rows[2]["deadband_tick"]],color=[C["base"],C["id2"],C["id5"]])
ax1.set_ylabel("deadband (tick)"); ax1.set_title("Deadband"); ax1.grid(axis="y",alpha=0.3)
for i,v in enumerate([rows[0]["deadband_tick"],rows[1]["deadband_tick"],rows[2]["deadband_tick"]]):
    ax1.text(i,v+0.2,"%.2f"%v,ha="center",fontsize=9)
ax2.bar(labels,[-5.78,-1.90,-2.00],color=[C["base"],C["id2"],C["id5"]])
ax2.axhline(0,color="gray",ls="--"); ax2.set_ylabel("30° error (tick)"); ax2.set_title("Final error (early/cool)")
for i,v in enumerate([-5.78,-1.90,-2.00]): ax2.text(i,v-0.6,"%.2f"%v,ha="center",va="top",fontsize=9)
ax2.grid(axis="y",alpha=0.3); fig.tight_layout()
fig.savefig("/home/ubuntu/servo_lab/integ_bar.png")
print("figures saved")
