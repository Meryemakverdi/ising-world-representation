"""Figures for the Presentation II analyses.  Usage: python plot_mechanism.py results"""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

d = sys.argv[1] if len(sys.argv) > 1 else "results"
Mj = json.load(open(os.path.join(d, "mechanism.json")))
seeds = sorted(Mj)
INK, MUTED, A, B, C = "#1f2430", "#8a8f9c", "#2f6fdf", "#e07b39", "#3aa17e"
plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False})
ms = lambda v: (np.mean(v, 0), np.std(v, 0))

# 1. activation patching
fig, ax = plt.subplots(figsize=(7, 4.2))
for name, col in [("flipped position p", B), ("positions after p", MUTED), ("final position", A)]:
    mu, sd = ms([Mj[s]["patching"]["resid_recovery"][name] for s in seeds])
    x = np.arange(len(mu))
    ax.errorbar(x, mu, yerr=sd, marker="o", lw=2, capsize=3, color=col, label=f"patch at {name}")
ax.set_xticks(x); ax.set_xticklabels(["embed"] + [f"after L{i}" for i in range(1, len(x))])
ax.set_ylabel("recovered fraction of clean prediction"); ax.set_ylim(-0.05, 1.05)
ax.set_title(f"Where does information about one flip live? ({len(seeds)} seeds)", fontsize=12)
ax.legend(frameon=False, fontsize=10)
fig.tight_layout(); fig.savefig(os.path.join(d, "fig_patching.png"), dpi=200); plt.close(fig)

# 2. heads: same-site attention and ablation damage (seed 0) + mean over seeds of per-layer max
s0 = seeds[0]
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, (title, mat, cmap) in zip(axes, [
        ("Same-site attention (× uniform)", np.array(Mj[s0]["attention"]["same"]), "Blues"),
        ("KL increase when head is removed", np.array(Mj[s0]["ablation"]["head_dKL"]), "Oranges")]):
    im = ax.imshow(mat, cmap=cmap)
    for (i, j), v in np.ndenumerate(mat):
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=10,
                color="white" if v > mat.max() * 0.6 else INK)
    ax.set_xticks(range(4)); ax.set_xticklabels([f"H{h}" for h in range(4)])
    ax.set_yticks(range(4)); ax.set_yticklabels([f"L{l+1}" for l in range(4)])
    ax.set_title(title, fontsize=12)
fig.suptitle(f"Attention heads (seed {s0}): layer-1 heads count a site's own flips and matter most", fontsize=12)
fig.tight_layout(); fig.savefig(os.path.join(d, "fig_heads.png"), dpi=200); plt.close(fig)

# 3. internal errors vs output errors
fig, ax = plt.subplots(figsize=(6.4, 4))
keys = ["0", "1", "2", "3+"]
mu, sd = ms([[Mj[s]["internal_vs_output"]["mean_KL_by_bond_errors"][k] for k in keys] for s in seeds])
ax.bar(keys, mu, yerr=sd, color=[C, A, A, B], capsize=4, width=0.6)
rho = np.mean([Mj[s]["internal_vs_output"]["spearman_rho"] for s in seeds])
ax.set_xlabel("wrong bonds decoded from the last layer (out of 32)")
ax.set_ylabel("KL of that prediction [nats]")
ax.set_title(f"Internal errors predict output errors (Spearman ρ = {rho:.2f})", fontsize=12)
fig.tight_layout(); fig.savefig(os.path.join(d, "fig_internal_errors.png"), dpi=200); plt.close(fig)

# 4. pruning + fine-tuning
pf = os.path.join(d, "prune.json")
if os.path.exists(pf):
    P = json.load(open(pf)); ps = sorted(P)
    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    ks = [0, 4, 8, 12]
    for when, ls in [("KL_before_finetune", "--"), ("KL_after_finetune", "-")]:
        mu, sd = ms([[P[s][f"guided_{k}"][when] for k in ks] for s in ps])
        ax.errorbar(ks, mu, yerr=sd, color=A, ls=ls, marker="o", capsize=3,
                    label=f"importance-guided, {'before' if 'before' in when else 'after'} fine-tune")
    mu, sd = ms([[P[s][f"random_{k}"]["KL_after_finetune"] for k in (8, 12)] for s in ps])
    ax.errorbar([8, 12], mu, yerr=sd, color=B, marker="s", capsize=3, label="random heads, after fine-tune")
    ax.axhline(0.359, color=MUTED, ls=":", label="uniform guess")
    ax.set_xlabel("attention heads removed (of 16)"); ax.set_ylabel("KL [nats]  ↓")
    ax.set_title("How small can the model get?", fontsize=12); ax.legend(frameon=False, fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(d, "fig_prune.png"), dpi=200); plt.close(fig)

# summary
print("seeds", seeds)
for name in ["flipped position p", "positions after p", "final position"]:
    print(name, np.round(ms([Mj[s]["patching"]["resid_recovery"][name] for s in seeds])[0], 3))
for s in seeds:
    same = np.array(Mj[s]["attention"]["same"]); dk = np.array(Mj[s]["ablation"]["head_dKL"])
    print("seed", s, "max same-site", same.max().round(2), "at", np.unravel_index(same.argmax(), same.shape),
          "| layer1 heads dKL", dk[0].round(3), "others mean", dk[1:].mean().round(3), "| mlp", np.round(Mj[s]["ablation"]["mlp_dKL"], 3),
          "| base", round(Mj[s]["ablation"]["base_KL"], 4))
print("internal", {k: round(float(np.mean([Mj[s]["internal_vs_output"]["mean_KL_by_bond_errors"][k] for s in seeds])), 4) for k in keys},
      "rho", round(float(rho), 3))
if os.path.exists(pf):
    for key in P[ps[0]]:
        print(key, "before", round(float(np.mean([P[s][key]["KL_before_finetune"] for s in ps])), 4),
              "after", round(float(np.mean([P[s][key]["KL_after_finetune"] for s in ps])), 4))
