"""Make figures from results/results.json.  Usage: python plot_results.py results"""
import json, sys, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

d = sys.argv[1] if len(sys.argv) > 1 else "results"
R = json.load(open(os.path.join(d, "results.json")))
seeds = [k for k in R if k != "config"]
INK, MUTED, A, B, C = "#1f2430", "#8a8f9c", "#2f6fdf", "#e07b39", "#3aa17e"
plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK})

def ms(vals):
    v = np.array(vals, dtype=float); return v.mean(0), v.std(0)

# 1. KL bars
fig, ax = plt.subplots(figsize=(6.4, 4))
names = ["Uniform", "Stale\n(initial state only)", "Transformer"]
keys = ["KL_uniform", "KL_stale_init_state", "KL_model"]
m = [ms([R[s]["eval"][k] for s in seeds]) for k in keys]
ax.bar(names, [x[0] for x in m], yerr=[x[1] for x in m], color=[MUTED, MUTED, A], capsize=4, width=0.6)
for i, (mu, sd) in enumerate(m):
    ax.text(i, mu + 0.015, f"{mu:.3f}", ha="center", color=INK)
ax.set_ylabel("KL(true ‖ predicted)  [nats]  ↓")
ax.set_title(f"Next-flip prediction vs analytic Metropolis distribution\n(mean ± sd, {len(seeds)} seeds)", fontsize=12)
fig.tight_layout(); fig.savefig(os.path.join(d, "fig_kl.png"), dpi=200); plt.close(fig)

# 2. probes
P0 = R[seeds[0]]["probes"]
fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
for ax, (name, col) in zip(axes, zip(P0.keys(), [A, B, C])):
    tr = ms([R[s]["probes"][name]["trained"] for s in seeds])
    un = ms([R[s]["probes"][name]["untrained"] for s in seeds])
    x = np.arange(len(tr[0]))
    ax.errorbar(x, tr[0], yerr=tr[1], color=col, marker="o", lw=2, capsize=3, label="trained model")
    ax.errorbar(x, un[0], yerr=un[1], color=MUTED, marker="s", lw=1.5, ls="--", capsize=3, label="untrained model")
    maj = np.mean([R[s]["probes"][name]["majority"] for s in seeds])
    ax.axhline(maj, color=INK, lw=1, ls=":", label=f"majority baseline ({maj:.2f})")
    if "copy_initial_state" in P0[name]:
        ci = np.mean([R[s]["probes"][name]["copy_initial_state"] for s in seeds])
        ax.axhline(ci, color="#c0392b", lw=1, ls="-.", label=f"copy initial state ({ci:.2f})")
    ax.set_title(name, fontsize=12); ax.set_xlabel("layer (0 = embedding)"); ax.set_xticks(x)
    ax.legend(fontsize=9, loc="lower right", frameon=False)
axes[0].set_ylabel("linear probe accuracy (held-out)")
fig.suptitle(f"What is linearly readable from the residual stream? (mean ± sd, {len(seeds)} seeds)", fontsize=13)
fig.tight_layout(); fig.savefig(os.path.join(d, "fig_probes.png"), dpi=200); plt.close(fig)

# 3. intervention
I0 = R[seeds[0]]["intervention"]
layers = sorted(I0.keys(), key=int)
fig, ax = plt.subplots(figsize=(6.8, 4))
w = 0.26
for j, (kind, col, lab) in enumerate([("none", MUTED, "no edit"), ("probe", A, "edit along parity-probe direction"),
                                      ("random", B, "random direction, same norm")]):
    mu, sd = ms([[R[s]["intervention"][l][kind]["frac_closer_to_counterfactual"] for l in layers] for s in seeds])
    ax.bar(np.arange(len(layers)) + (j - 1) * w, mu, w, yerr=sd, color=col, capsize=3, label=lab)
ax.set_xticks(range(len(layers))); ax.set_xticklabels([f"layers {l}–{len(layers)}" if int(l) < len(layers) else f"layer {l} only" for l in layers])
ax.set_ylabel("fraction of predictions closer to\ncounterfactual than to original")
ax.set_title("Causal test: does editing site k's internal state\nshift predictions like flipping s_k would?", fontsize=12)
ax.legend(fontsize=9, frameon=False); ax.set_ylim(0, 1)
fig.tight_layout(); fig.savefig(os.path.join(d, "fig_intervention.png"), dpi=200); plt.close(fig)

# 4. KL by number of flips seen
fig, ax = plt.subplots(figsize=(6.4, 3.6))
mu, sd = ms([R[s]["eval"]["KL_model_by_t"] for s in seeds])
t = np.arange(len(mu))
ax.plot(t, mu, color=A, lw=2); ax.fill_between(t, mu - sd, mu + sd, color=A, alpha=0.2)
ax.axhline(np.mean([R[s]["eval"]["KL_uniform"] for s in seeds]), color=MUTED, ls="--", label="uniform")
ax.set_xlabel("number of flips already in context"); ax.set_ylabel("KL [nats]"); ax.legend(frameon=False)
ax.set_title("Error grows as the model must track more flips", fontsize=12)
fig.tight_layout(); fig.savefig(os.path.join(d, "fig_kl_by_t.png"), dpi=200); plt.close(fig)

# summary table
print("seeds", seeds)
for k in keys: print(k, "%.4f ± %.4f" % ms([R[s]["eval"][k] for s in seeds]))
for name in P0:
    tr = ms([R[s]["probes"][name]["trained"] for s in seeds]); un = ms([R[s]["probes"][name]["untrained"] for s in seeds])
    print(name, "trained", np.round(tr[0], 3), "untrained", np.round(un[0], 3),
          "maj", round(np.mean([R[s]["probes"][name]["majority"] for s in seeds]), 3),
          "shuf", round(np.mean([R[s]["probes"][name]["shuffled_label_control_at_best_layer"] for s in seeds]), 3),
          "copy", round(np.mean([R[s]["probes"][name].get("copy_initial_state", np.nan) for s in seeds]), 3))
for l in layers:
    print("intervene from", l, {k: round(np.mean([R[s]["intervention"][l][k]["frac_closer_to_counterfactual"] for s in seeds]), 3) for k in ["none", "probe", "random"]},
          {k: round(np.mean([R[s]["intervention"][l][k]["KL_to_counterfactual"] for s in seeds]), 3) for k in ["none", "probe", "random"]})
print("params", R[seeds[0]]["params"], "train_s", [round(R[s]["train_seconds"]) for s in seeds])
