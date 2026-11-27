import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import sim

plt.rcParams.update({"font.family": "serif", "font.serif": ["Liberation Serif", "Times New Roman"], "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.edgecolor": "#888",
                     "axes.titlesize": 9.5, "legend.frameon": False, "legend.fontsize": 8})
COL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
MK = ["o", "s", "^", "D", "v", "P"]
LS = ["-", "--", "-.", ":", (0, (5, 1)), (0, (3, 1, 1, 1))]
A = json.load(open("res_a.json")); B = json.load(open("res_b.json"))
SH = sim.SHORT

# ---- Fig 1: framework
fig, ax = plt.subplots(figsize=(7.0, 3.2)); ax.axis("off"); ax.set_xlim(0, 100); ax.set_ylim(0, 46)
def box(x, y, w, h, t, fc):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=fc, ec="#555", lw=0.8))
    ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=8)
def arr(x1, y1, x2, y2):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", color="#444", lw=0.9))
box(1, 31, 20, 11, "Primitive costs\n(measured anchors +\ndocumented assumptions)", "#eef4fc")
box(1, 16, 20, 11, "Protocol flights\nTLS/DTLS 1.3, EDHOC,\nKEM-based auth", "#eef4fc")
box(1, 1, 20, 11, "Link model\nMTU, rate, LL retries,\nloss, RTT, RTO", "#eef4fc")
box(29, 16, 18, 11, "HyPACE\ncompositional\nMonte Carlo model", "#fdf0e8")
box(55, 27, 19, 14, "Method A\nGBQR + HyPACE features\n+ split-conformal\ncalibration (CQR)", "#e6f7f2")
box(55, 4, 19, 14, "Method B\nShielded LinUCB\ncontroller\n(sim-to-real warm start)", "#e6f7f2")
box(81, 27, 18, 14, "Calibrated bound\nU₀.₉₅(x) on\nhandshake latency", "#f4f4f4")
box(81, 4, 18, 14, "Selected family\n(policy floor +\nU₀.₉₅ ≤ deadline)", "#f4f4f4")
for y in (36.5, 21.5, 6.5): arr(21.5, y, 28.5, 21.5)
arr(47.5, 23, 54.5, 33); arr(47.5, 20, 54.5, 11); arr(74.5, 34, 80.5, 34); arr(74.5, 11, 80.5, 11)
arr(89, 26.5, 75, 17.5)
ax.text(85, 21.6, "shield", fontsize=7.5, color="#444")
fig.savefig("fig1.png", dpi=300, bbox_inches="tight"); plt.close(fig)

# ---- Fig 2: CCDF
fig, ax = plt.subplots(figsize=(6.2, 3.3))
for i, fam in enumerate(sim.FAM_NAMES):
    x = np.array(A["ccdf"][fam]) / 1000; y = 1 - np.arange(len(x)) / len(x)
    ax.plot(x, y, color=COL[i], lw=1.6, ls=LS[i], label=fam)
ax.set_yscale("log"); ax.set_xlim(0.5, 12); ax.set_ylim(1e-3, 1.05)
ax.set_xlabel("Handshake latency (s)"); ax.set_ylabel("P(latency > x)")
ax.axhline(0.01, color="#999", lw=0.7); ax.text(11.8, 0.0115, "p99", ha="right", fontsize=7.5, color="#666")
ax.legend(loc="upper right")
fig.savefig("fig2.png", dpi=300, bbox_inches="tight"); plt.close(fig)

# ---- Fig 3: p99 vs loss emulator vs HyPACE (RP2040)
losses = [0.0, 0.025, 0.05, 0.075, 0.10, 0.125, 0.15]
fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.0), sharey=True)
for i, fam in enumerate(sim.FAM_NAMES):
    em = [A["char"][f"RP2040 (M0+)|{fam}|{l}"]["p99"] / 1000 for l in losses]
    hp = [A["char"][f"RP2040 (M0+)|{fam}|{l}"]["hp99"] / 1000 for l in losses]
    axs[0].plot(np.array(losses) * 100, em, color=COL[i], marker=MK[i], ms=4, lw=1.4, label=SH[i])
    axs[1].plot(np.array(losses) * 100, hp, color=COL[i], marker=MK[i], ms=4, lw=1.4, label=SH[i])
axs[0].set_title("(a) Reference emulator"); axs[1].set_title("(b) HyPACE analytical model")
for a in axs: a.set_xlabel("Per-attempt frame loss (%)")
axs[0].set_ylabel("p99 handshake latency (s)"); axs[1].legend(ncol=2, loc="upper left")
fig.savefig("fig3.png", dpi=300, bbox_inches="tight"); plt.close(fig)

# ---- Fig 4: LODO MAPE
devs = list(A["lodo"]); x = np.arange(len(devs)); w = 0.26
fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.0))
names = [("hypace", "HyPACE only"), ("ml", "ML only"), ("hybrid", "Hybrid (ours)")]
for j, (k, lab) in enumerate(names):
    axs[0].bar(x + (j - 1) * w, [A["lodo"][d][k]["ape99"] * 100 for d in devs], w * 0.92, color=COL[j], label=lab)
for j, (k, lab) in enumerate(names[1:]):
    axs[1].bar(x + (j - 0.5) * w, [A["lodo"][d][k]["cov_cqr"] * 100 for d in devs], w * 0.92, color=COL[j + 1], label=lab + " + CQR")
axs[1].axhline(95, color="#444", lw=0.8, ls="--"); axs[1].set_ylim(60, 100)
short = [d.split(" (")[0].replace("RPi Zero 2 W", "Pi Zero 2W").replace("RPi 4", "Pi 4") for d in devs]
for a in axs: a.set_xticks(x); a.set_xticklabels(short, rotation=30, ha="right", fontsize=7.5)
axs[0].set_ylabel("p99 MAPE (%)"); axs[1].set_ylabel("Empirical coverage of U₀.₉₅ (%)")
axs[0].set_title("(a) p99 error on held-out device"); axs[1].set_title("(b) Coverage (target 95%)")
axs[0].legend(); axs[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=2)
axs[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=3)
fig.savefig("fig4.png", dpi=300, bbox_inches="tight"); plt.close(fig)

# ---- Fig 5: scatter
sc = np.array(A["scatter"]) / 1000
fig, ax = plt.subplots(figsize=(3.6, 3.4))
ax.scatter(sc[:, 0], sc[:, 2], s=9, color=COL[1], alpha=0.6, marker="s", label="HyPACE only", edgecolor="white", lw=0.3)
ax.scatter(sc[:, 0], sc[:, 1], s=9, color=COL[2], alpha=0.7, label="Hybrid (ours)", edgecolor="white", lw=0.3)
lim = [0.05, 70]; ax.plot(lim, lim, color="#444", lw=0.8)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lim); ax.set_ylim(lim)
ax.set_xlabel("Empirical p99 (s)"); ax.set_ylabel("Predicted p99 (s)"); ax.legend(loc="upper left")
fig.savefig("fig5.png", dpi=300, bbox_inches="tight"); plt.close(fig)

# ---- Fig 6: cumulative regret
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.8), sharey=False)
pols = [p for p in B["summary"]["RP2040 (M0+)"] if p != "wilcoxon_regret" and p != "Unshielded LinUCB"]
for k, dev in enumerate(B["summary"]):
    for i, p in enumerate(pols):
        cr = B["summary"][dev][p]["cum_regret"]; t = np.arange(len(cr)) * 40
        axs[k].plot(t, cr, color=COL[i], lw=1.4, ls=LS[i], label=p)
    axs[k].axvspan(B["T"] // 2, B["T"] // 2 + 500, color="#f0f0f0", zorder=0)
    axs[k].set_title(dev); axs[k].set_xlabel("Session")
axs[0].set_ylabel("Cumulative pseudo-regret")
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.22))
fig.savefig("fig6.png", dpi=300, bbox_inches="tight"); plt.close(fig)
print("figs ok")
