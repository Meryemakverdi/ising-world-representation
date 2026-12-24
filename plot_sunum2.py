"""Figures for the Presentation II analyses.
Usage: python plot_sunum2.py <main_dir> <cold_dir> <two_layer_dir> <out_dir>"""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

main_d, cold_d, l2_d, out = sys.argv[1:5]
os.makedirs(out, exist_ok=True)
L = lambda d: json.load(open(os.path.join(d, "sunum2.json")))
Mn, Cd, L2 = L(main_d), L(cold_d), L(l2_d)
INK, MUTED, A, B, C = "#1f2430", "#8a8f9c", "#2f6fdf", "#e07b39", "#3aa17e"
plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False})
ms = lambda v: (np.mean(v, 0), np.std(v, 0))
S = lambda D: sorted(D)

# 1. circuit-size sweep
fig, ax = plt.subplots(figsize=(6.8, 4.2))
ns = list(Mn[S(Mn)[0]]["circuit"]["sweep"].keys())
x = [int(n) for n in ns]
for key, col, lab in [("guided", A, "heads chosen by patching"), ("random_mean", B, "random heads")]:
    mu, sd = ms([[Mn[s]["circuit"]["sweep"][n][key] for n in ns] for s in S(Mn)])
    ax.errorbar(x, mu, yerr=sd, color=col, marker="o", capsize=3, lw=2, label=lab)
ax.axhline(np.mean([Mn[s]["circuit"]["KL_uniform"] for s in S(Mn)]), color=MUTED, ls=":", label="uniform guess")
ax.set_xlabel("heads kept in layers 2–4 (layer-1 heads always kept)"); ax.set_ylabel("KL [nats] ↓")
ax.set_title("Moving the information is spread over many heads", fontsize=12); ax.legend(frameon=False, fontsize=10)
fig.tight_layout(); fig.savefig(os.path.join(out, "fig_circuit_sweep.png"), dpi=200); plt.close(fig)

# 2. dose response
fig, ax = plt.subplots(figsize=(6.8, 4.2))
for D, name, ls in [(Mn, "β = 0.35", "-"), (Cd, "β = 0.60 (cold)", "--")]:
    doses = list(D[S(D)[0]]["strong_intervention"]["dose_response_PresI_plan"].keys())
    xs = [float(t) for t in doses]
    for kind, col in [("probe", A), ("random", B)]:
        mu, sd = ms([[D[s]["strong_intervention"]["dose_response_PresI_plan"][t][kind] for t in doses] for s in S(D)])
        ax.errorbar(xs, mu, yerr=sd, color=col, ls=ls, marker="o", capsize=3, label=f"{name}, {'probe direction' if kind == 'probe' else 'random direction'}")
ax.set_xscale("log", base=2); ax.set_xticks([2, 4, 8, 16]); ax.set_xticklabels(["2", "4", "8", "16"])
ax.set_xlabel("edit strength (target probe logit)"); ax.set_ylabel("predictions closer to counterfactual")
ax.set_ylim(0, 1); ax.set_title("Dose–response: stronger edits, larger effect", fontsize=12); ax.legend(frameon=False, fontsize=9)
fig.tight_layout(); fig.savefig(os.path.join(out, "fig_dose_response.png"), dpi=200); plt.close(fig)

# 3. nonlinear probes (last layer)
names = list(Mn[S(Mn)[0]]["nonlinear_probes"].keys())
labels = ["absolute spin", "flip parity", "bond sᵢsⱼ"]
fig, ax = plt.subplots(figsize=(7.2, 4.2))
w = 0.2; xx = np.arange(3)
for j, (key, col, lab) in enumerate([("trained_linear", A, "linear probe"), ("trained_mlp", C, "MLP probe"), ("untrained_mlp", MUTED, "MLP probe, untrained model")]):
    mu, sd = ms([[Mn[s]["nonlinear_probes"][n][key][-1] for n in names] for s in S(Mn)])
    ax.bar(xx + (j - 1) * w, mu, w, yerr=sd, color=col, capsize=3, label=lab)
base = [np.mean([Mn[s]["nonlinear_probes"][names[0]]["copy_initial_state"] for s in S(Mn)])] + \
       [np.mean([Mn[s]["nonlinear_probes"][n]["majority"] for s in S(Mn)]) for n in names[1:]]
for i, b in enumerate(base):
    ax.plot([i - 1.6 * w, i + 1.6 * w], [b, b], color=INK, lw=1.5, ls="--")
ax.set_xticks(xx); ax.set_xticklabels(labels); ax.set_ylim(0.5, 1.0); ax.set_ylabel("held-out accuracy, last layer")
ax.set_title("Nonlinear probes: still no absolute map; bonds even clearer\n(dashed: copy-initial-state / majority baseline)", fontsize=11)
ax.legend(frameon=False, fontsize=9, loc="upper left")
fig.tight_layout(); fig.savefig(os.path.join(out, "fig_nonlinear_probes.png"), dpi=200); plt.close(fig)

# 4. tracking
fig, ax = plt.subplots(figsize=(6.8, 4.2))
bins = list(Mn[S(Mn)[0]]["tracking"].keys())
mu, sd = ms([[Mn[s]["tracking"][b]["KL"] for b in bins] for s in S(Mn)])
ax.bar(bins, mu, yerr=sd, color=A, capsize=3, width=0.6)
ax.set_xlabel("flips so far of the most-flipped site"); ax.set_ylabel("KL of the prediction [nats] ↓")
ax2 = ax.twinx(); mb, sb = ms([[Mn[s]["tracking"][b]["bond_acc"] for b in bins] for s in S(Mn)])
ax2.plot(bins, mb, color=B, marker="o", lw=2); ax2.set_ylabel("bond-probe accuracy", color=B); ax2.set_ylim(0.75, 1.0)
ax2.spines["top"].set_visible(False)
ax.set_title("Tracking breaks when the same site flips many times", fontsize=12)
fig.tight_layout(); fig.savefig(os.path.join(out, "fig_tracking.png"), dpi=200); plt.close(fig)

# 5. mechanism across models (patching at final position)
fig, ax = plt.subplots(figsize=(6.8, 4.2))
for D, name, col in [(Mn, "4 layers, β = 0.35", A), (Cd, "4 layers, β = 0.60", C), (L2, "2 layers, β = 0.35", B)]:
    mu = np.mean([D[s]["patching"]["resid_recovery"]["final position"] for s in S(D)], 0)
    ax.plot(range(len(mu)), mu, marker="o", lw=2, color=col, label=name)
ax.set_xticks(range(5)); ax.set_xticklabels(["embed", "after L1", "after L2", "after L3", "after L4"])
ax.set_ylabel("information at the prediction position"); ax.set_ylim(-0.3, 1.05)
ax.set_title("Count-then-move appears in every model tested", fontsize=12); ax.legend(frameon=False, fontsize=10)
fig.tight_layout(); fig.savefig(os.path.join(out, "fig_mechanism_models.png"), dpi=200); plt.close(fig)
print("figures written to", out)
