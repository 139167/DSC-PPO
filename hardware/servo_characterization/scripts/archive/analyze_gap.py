import pandas as pd, numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

df = pd.read_csv("/home/ubuntu/servo_lab/gap_sweep.csv")
df = df.dropna(subset=["final"]).copy()
df["gap_ticks"] = df["gap_ticks"].astype(int)
g = df.groupby("gap_ticks").agg(
    n=("trial", "count"), step_mean=("step_actual", "mean"), step_sd=("step_actual", "std"),
    step_err=("step_err", "mean"), eff_mean=("eff", "mean"),
    final_mean=("final", "mean"), err_mean=("err_ticks", "mean"), err_sd=("err_ticks", "std"),
    start_mean=("start", "mean"), start_err=("start_err", "mean"), temp_mean=("temp", "mean")).reset_index()
g["gap_deg"] = g.gap_ticks * 0.24
g.to_csv("/home/ubuntu/servo_lab/gap_summary.csv", index=False)
print(g.to_string(index=False))
print("\nrows", len(df), "temp", df.temp.min(), "-", df.temp.max(), "elapsed_min", round(df.elapsed_s.max()/60, 1))

fit = df[df.gap_ticks >= 20]
slope, intercept, r, p, se = stats.linregress(fit.gap_ticks, fit.step_actual)
print("fit (gap>=20 ticks): step = %.4f*gap + %.2f, r=%.4f, x-intercept=%.2f ticks" % (slope, intercept, r, -intercept/slope))

plt.rcParams.update({"figure.dpi": 150})
fig, ax = plt.subplots(figsize=(6.5, 4.4))
ax.errorbar(g.gap_ticks, g.step_mean, yerr=g.step_sd, fmt="o", capsize=2, color="#1f77b4", label="actual step (mean±sd)")
xx = np.linspace(0, g.gap_ticks.max(), 100)
ax.plot(xx, xx, "--", color="gray", label="ideal: actual = command")
ax.plot(xx, slope*xx+intercept, ":", color="#d62728", label=f"fit: {slope:.2f}·gap {intercept:+.2f}")
ax.set_xlabel("commanded gap (tick, 1 tick = 0.24°)"); ax.set_ylabel("actual step (tick)")
ax.set_title("Actual step vs commanded gap"); ax.legend(fontsize=8); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig("/home/ubuntu/servo_lab/gap_fig_step.png")

fig, ax = plt.subplots(figsize=(6.5, 4.2))
ax.errorbar(g.gap_ticks, g.eff_mean, fmt="o-", color="#2ca02c")
ax.axhline(1.0, color="gray", ls="--")
ax.set_xlabel("commanded gap (tick)"); ax.set_ylabel("step efficiency (actual/command)")
ax.set_title("Step efficiency vs gap"); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig("/home/ubuntu/servo_lab/gap_fig_eff.png")

fig, ax = plt.subplots(figsize=(6.5, 4.2))
ax.errorbar(g.gap_ticks, g.err_mean, yerr=g.err_sd, fmt="o", capsize=2, color="#d62728")
ax.axhline(0, color="gray", ls="--")
ax.set_xlabel("commanded gap (tick)"); ax.set_ylabel("final error (tick)")
ax.set_title("Final error at 30° target vs gap"); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig("/home/ubuntu/servo_lab/gap_fig_err.png")

fig, ax = plt.subplots(figsize=(6.5, 4.2))
ax.scatter(df.trial, df.temp, s=6, alpha=0.5, color="#ff7f0e")
ax.set_xlabel("trial"); ax.set_ylabel("servo temperature (°C)")
ax.set_title("Temperature over the run"); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig("/home/ubuntu/servo_lab/gap_fig_temp.png")
print("figures saved")
