"""Summarise the lattice-size, temperature and model-size sweeps.
Usage: python sweep_summary.py <main_results_dir> <sweeps_dir>
Writes <sweeps_dir>/summary.json and figures fig_lattice.png, fig_temperature.png, fig_model_size.png"""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

main_dir, sw = sys.argv[1], sys.argv[2]
INK, MUTED, A, B, C = "#1f2430", "#8a8f9c", "#2f6fdf", "#e07b39", "#3aa17e"
plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False})


def summarise(d):
    R = json.load(open(os.path.join(d, "results.json")))
    seeds = [k for k in R if k != "config"]
    g = lambda f: [f(R[s]) for s in seeds]
    P = lambda name, key: g(lambda r: r["probes"][name][key])
    spin, par, bond = "spin s_i (absolute)", "flip parity (s_i != s_i(0))", "bond s_i s_j (Z2-invariant)"
    out = {"config": R["config"], "n_seeds": len(seeds), "params": R[seeds[0]]["params"],
           "train_min": float(np.mean(g(lambda r: r["train_seconds"]))) / 60,
           "KL_model": g(lambda r: r["eval"]["KL_model"]), "KL_uniform": g(lambda r: r["eval"]["KL_uniform"]),
           "KL_stale": g(lambda r: r["eval"]["KL_stale_init_state"])}
    out["KL_reduction"] = [1 - m / u for m, u in zip(out["KL_model"], out["KL_uniform"])]
    for nm, key in [(spin, "spin"), (par, "parity"), (bond, "bond")]:
        out[f"{key}_last"] = [t[-1] for t in P(nm, "trained")]
        out[f"{key}_best"] = [max(t) for t in P(nm, "trained")]
        out[f"{key}_untrained_last"] = [t[-1] for t in P(nm, "untrained")]
        out[f"{key}_majority"] = P(nm, "majority")
    out["spin_copy"] = P(spin, "copy_initial_state")
    out["intervene_probe"] = g(lambda r: r["intervention"]["3"]["probe"]["frac_closer_to_counterfactual"]) if "3" in R[seeds[0]]["intervention"] else None
    out["intervene_random"] = g(lambda r: r["intervention"]["3"]["random"]["frac_closer_to_counterfactual"]) if "3" in R[seeds[0]]["intervention"] else None
    return out


runs = {"L4 (main)": main_dir}
for name in ["L3", "L5", "beta020", "beta060", "layers2", "layers1", "d32", "d32_layers2"]:
    if os.path.exists(os.path.join(sw, name, "results.json")):
        runs[name] = os.path.join(sw, name)
S = {k: summarise(v) for k, v in runs.items()}
json.dump(S, open(os.path.join(sw, "summary.json"), "w"), indent=1)
m = lambda x: float(np.mean(x))
sd = lambda x: float(np.std(x))
for k, v in S.items():
    c = v["config"]
    print(f"{k:12s} L={c.get('L',4)} beta={c['beta']} layers={c['layers']} d={c['d']} T={c['T']} seeds={v['n_seeds']} params={v['params']} "
          f"| KL {m(v['KL_model']):.4f}±{sd(v['KL_model']):.4f} unif {m(v['KL_uniform']):.3f} red {m(v['KL_reduction'])*100:.1f}% "
          f"| bond {m(v['bond_majority']):.3f}->{m(v['bond_last']):.3f} parity {m(v['parity_majority']):.3f}->{m(v['parity_last']):.3f} "
          f"spin last {m(v['spin_last']):.3f} copy {m(v['spin_copy']):.3f} | int {v['intervene_probe'] and round(m(v['intervene_probe']),2)} vs {v['intervene_random'] and round(m(v['intervene_random']),2)} | {v['train_min']:.1f} min")

def bar_pair(keys, labels, fname, title, xlabel):
    keys = [k for k in keys if k in S]
    if len(keys) < 2:
        return
    labels = [labels[k] for k in keys]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    x = np.arange(len(keys))
    red = [m(S[k]["KL_reduction"]) * 100 for k in keys]
    axes[0].bar(x, red, yerr=[sd(S[k]["KL_reduction"]) * 100 for k in keys], color=A, capsize=4, width=0.6)
    for i, v in enumerate(red):
        axes[0].text(i, v + 2, f"{v:.0f}%", ha="center")
    axes[0].set_xticks(x); axes[0].set_xticklabels(labels); axes[0].set_ylim(0, 110)
    axes[0].set_ylabel("error reduction vs uniform guess (%)"); axes[0].set_title("Does the model solve the task?", fontsize=12)
    w = 0.38
    gain_b = [m(S[k]["bond_last"]) - m(S[k]["bond_majority"]) for k in keys]
    gain_s = [m(S[k]["spin_last"]) - m(S[k]["spin_copy"]) for k in keys]
    axes[1].bar(x - w / 2, gain_b, w, color=C, label="bond sᵢsⱼ vs majority")
    axes[1].bar(x + w / 2, gain_s, w, color=B, label="absolute spin vs copy-initial-state")
    axes[1].axhline(0, color=INK, lw=0.8)
    axes[1].set_xticks(x); axes[1].set_xticklabels(labels)
    axes[1].set_ylabel("last-layer probe accuracy above baseline"); axes[1].set_title("What is stored inside?", fontsize=12)
    axes[1].legend(frameon=False, fontsize=9)
    for ax in axes: ax.set_xlabel(xlabel)
    fig.suptitle(title, fontsize=13); fig.tight_layout(); fig.savefig(os.path.join(sw, fname), dpi=200); plt.close(fig)

bar_pair(["L3", "L4 (main)", "L5"], {"L3": "3×3", "L4 (main)": "4×4", "L5": "5×5"}, "fig_lattice.png",
         "Lattice size (1.5 flips per site in every case)", "lattice")
bar_pair(["beta020", "L4 (main)", "beta060"], {"beta020": "β=0.20 (hot)", "L4 (main)": "β=0.35", "beta060": "β=0.60 (cold)"},
         "fig_temperature.png", "Temperature (4×4)", "temperature")
size_keys = [k for k in ["d32_layers2", "layers1", "d32", "layers2", "L4 (main)"] if k in S]
if len(size_keys) >= 2:
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for k in size_keys:
        c = S[k]["config"]; p = S[k]["params"] / 1000
        ax.errorbar(p, m(S[k]["KL_model"]), yerr=sd(S[k]["KL_model"]), marker="o", color=A if c["d"] == 64 else B, capsize=3)
        ax.annotate(f"{c['layers']} layer{'s' if c['layers'] > 1 else ''}, d={c['d']}", (p, m(S[k]["KL_model"])), textcoords="offset points", xytext=(6, 6), fontsize=9)
    ax.axhline(m(S["L4 (main)"]["KL_uniform"]), color=MUTED, ls=":", label="uniform guess")
    ax.set_xscale("log"); ax.set_xticks([25, 50, 100, 200]); ax.set_xticklabels(["25K", "50K", "100K", "200K"]); ax.minorticks_off()
    ax.set_xlabel("parameters (log scale)"); ax.set_ylabel("KL [nats] ↓")
    ax.set_title("Cost vs accuracy: how big must the model be?", fontsize=12); ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(sw, "fig_model_size.png"), dpi=200); plt.close(fig)
