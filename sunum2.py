"""
Presentation II experiments.

For each trained model directory (results.json + model_seed{S}.pt):
  A  carrier heads + minimal circuit : which heads in layers 2..L move the flip information to the
     prediction position (head-output patching at the final position), and does a circuit made of
     the layer-1 heads + the top carrier heads + all MLPs keep the model working, compared with a
     random circuit of the same size?
  B  stronger intervention           : edit the decoded parity of site k at every position after its
     last flip and in every layer 1..L (Presentation I edited only the last position, layers 3..4)
  C  nonlinear probes                : 1-hidden-layer MLP probes vs linear probes, with the same controls
  D  mechanism in other models        : attention taxonomy + patching for any model (used for the
     2-layer and the cold-system models)
  E  when tracking breaks            : KL and bond-probe accuracy vs how many times the most-flipped
     site has flipped so far

Usage: python sunum2.py --dir results --seeds 0 1 2 --tag main
Writes <dir>/sunum2.json
"""
import argparse, json, os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import ising_world_rep as W
import mechanism as M


def load(d, seed):
    cfg = json.load(open(os.path.join(d, "results.json")))["config"]
    if cfg.get("L", 4) != 4:
        W.set_lattice(cfg["L"])
    W.BETA = cfg["beta"]
    torch.manual_seed(seed)
    m = W.GPT(cfg["d"], cfg["layers"], 4, W.N + cfg["T"])
    m.load_state_dict(torch.load(os.path.join(d, f"model_seed{seed}.pt")))
    m.eval()
    return m, cfg


# ---------------------------------------------------------------- A: carriers + minimal circuit
@torch.no_grad()
def circuit(model, cfg, rng, patch_res, hm, mm):
    """Keep the layer-1 heads plus n heads of layers 2..L (chosen by patching recovery, or at random);
    mean-ablate every other head; measure KL. Sweep n."""
    L, H = len(model.blocks), model.blocks[0].h
    rec = np.array(patch_res["head_recovery_final_pos"])
    later = [(l, h) for l in range(1, L) for h in range(H)]
    ranked = sorted(later, key=lambda lh: -rec[lh])
    allh = [(l, h) for l in range(L) for h in range(H)]
    l1 = {(0, h) for h in range(H)}
    ev = W.make_batch(1000, cfg["T"], cfg["beta"], np.random.default_rng(4242))
    t = torch.from_numpy(ev[0])
    kl = lambda keep: M.pred_kl(M.forward(model, t, hm, set(allh) - keep), ev[3]).mean().item()
    sweep = {}
    for n in range(0, len(later) + 1, 3 if len(later) > 6 else 1):
        g = kl(l1 | set(ranked[:n]))
        r = [kl(l1 | {later[i] for i in rng.choice(len(later), size=n, replace=False)}) for _ in range(5)] if 0 < n < len(later) else [g]
        sweep[n] = {"guided": g, "random_mean": float(np.mean(r)), "random_sd": float(np.std(r))}
    unif = W.kl(torch.from_numpy(ev[3]), torch.full_like(torch.from_numpy(ev[3]), -np.log(W.N))).mean().item()
    return {"ranked_carriers": [list(c) for c in ranked], "head_recovery": rec.tolist(), "sweep": sweep, "KL_uniform": unif,
            "n_later_heads": len(later)}


# ---------------------------------------------------------------- B: stronger intervention
@torch.no_grad()
def strong_intervention(model, probes, cfg, rng, target_logit=4.0, B=1000):
    toks, states, s0, dists = W.make_batch(B, cfg["T"], cfg["beta"], rng)
    t = torch.from_numpy(toks)
    L = len(model.blocks)
    N, T = W.N, cfg["T"]
    s_last = states[:, -1].astype(np.float64)
    k = rng.integers(0, N, size=B)
    s_cf = s_last.copy(); s_cf[np.arange(B), k] *= -1
    p_orig = torch.from_numpy(W.flip_dist(s_last, W.BETA)).float()
    p_cf = torch.from_numpy(W.flip_dist(s_cf, W.BETA)).float()
    kt = torch.from_numpy(k)
    fin = N + T - 2                                         # position predicting the final flip
    flips = toks[:, N:N + T - 1]                            # flips visible up to fin
    last = np.full(B, -1)
    for b in range(B):
        idx = np.where(flips[b] == k[b])[0]
        last[b] = N + idx[-1] if len(idx) else N - 1        # edit from the last flip of k (or end of prefix)
    pos_mask = torch.zeros(B, N + T, dtype=torch.bool)
    for b in range(B):
        pos_mask[b, last[b]:fin + 1] = True
    gen = torch.Generator().manual_seed(1)
    D = model.tok.embedding_dim

    def make(kind, layers, all_pos):
        dirs = {l: F.normalize(torch.randn(B, N + T, D, generator=gen), dim=-1) for l in layers}
        def edit(li, x):
            if li not in layers:
                return x
            x = x.clone()
            Wk, bk = probes[li].weight[kt], probes[li].bias[kt]           # (B,D),(B,)
            z = (x * Wk[:, None]).sum(-1) + bk[:, None]                  # (B,T)
            new_z = -torch.sign(z) * torch.maximum(z.abs(), torch.full_like(z, target_logit))
            delta = ((new_z - z) / (Wk * Wk).sum(-1, keepdim=True))[..., None] * Wk[:, None]
            if kind == "random":
                delta = dirs[li] * delta.norm(dim=-1, keepdim=True)
            m = pos_mask if all_pos else torch.zeros_like(pos_mask).index_fill_(1, torch.tensor([fin]), True)
            return x + delta * m[..., None]
        return edit

    out = {}
    plans = {"PresI (last pos, layers 3-L)": (list(range(min(3, L), L + 1)), False),
             "all layers, last pos": (list(range(1, L + 1)), False),
             "all layers, all pos since last flip": (list(range(1, L + 1)), True)}
    base = F.log_softmax(model(t)[0][:, fin], -1)
    out["none"] = {"frac_closer_to_cf": (W.kl(p_cf, base) < W.kl(p_orig, base)).float().mean().item(),
                   "KL_to_cf": W.kl(p_cf, base).mean().item()}
    for name, (layers, all_pos) in plans.items():
        for kind in ["probe", "random"]:
            lq = F.log_softmax(model(t, make(kind, layers, all_pos))[0][:, fin], -1)
            out[f"{name} | {kind}"] = {"frac_closer_to_cf": (W.kl(p_cf, lq) < W.kl(p_orig, lq)).float().mean().item(),
                                       "KL_to_cf": W.kl(p_cf, lq).mean().item(),
                                       "KL_to_orig": W.kl(p_orig, lq).mean().item()}
    doses = {}
    for tl in [2.0, 4.0, 8.0, 16.0]:
        def mk(kind, tl=tl):
            layers = list(range(min(3, L), L + 1))
            dirs = {l: F.normalize(torch.randn(B, N + T, D, generator=gen), dim=-1) for l in layers}
            def edit(li, x):
                if li not in layers:
                    return x
                x = x.clone()
                Wk, bk = probes[li].weight[kt], probes[li].bias[kt]
                z = (x[:, fin] * Wk).sum(-1) + bk
                new_z = -torch.sign(z) * torch.maximum(z.abs(), torch.full_like(z, tl))
                delta = ((new_z - z) / (Wk * Wk).sum(-1)).unsqueeze(-1) * Wk
                if kind == "random":
                    delta = dirs[li][:, fin] * delta.norm(dim=-1, keepdim=True)
                x[:, fin] = x[:, fin] + delta
                return x
            return edit
        row = {}
        for kind in ["probe", "random"]:
            lq = F.log_softmax(model(t, mk(kind))[0][:, fin], -1)
            row[kind] = (W.kl(p_cf, lq) < W.kl(p_orig, lq)).float().mean().item()
        doses[tl] = row
    out["dose_response_PresI_plan"] = doses
    return out


# ---------------------------------------------------------------- C: nonlinear probes
def fit_mlp(X, Y, epochs=300, lr=3e-3, hidden=128):
    torch.manual_seed(0)
    p = nn.Sequential(nn.Linear(X.shape[1], hidden), nn.ReLU(), nn.Linear(hidden, Y.shape[1]))
    opt = torch.optim.Adam(p.parameters(), lr=lr, weight_decay=1e-4)
    for _ in range(epochs):
        opt.zero_grad(); F.binary_cross_entropy_with_logits(p(X), Y).backward(); opt.step()
    return p


def nonlinear_probes(model, untrained, cfg, rng):
    tr = W.make_batch(800, cfg["T"], cfg["beta"], rng); te = W.make_batch(400, cfg["T"], cfg["beta"], rng)
    ttr, tte = W.probe_targets(tr[1], tr[2]), W.probe_targets(te[1], te[2])
    R = {"trained": (W.collect(model, torch.from_numpy(tr[0])), W.collect(model, torch.from_numpy(te[0]))),
         "untrained": (W.collect(untrained, torch.from_numpy(tr[0])), W.collect(untrained, torch.from_numpy(te[0])))}
    out = {}
    for name in ttr:
        Ytr, Yte = torch.from_numpy(ttr[name]), torch.from_numpy(tte[name])
        res = {"majority": ((Ytr.mean(0) > 0.5).float() == Yte).float().mean().item()}
        for mname, (Xtr, Xte) in R.items():
            lin, mlp = [], []
            for li in range(len(Xtr)):
                lin.append(W.probe_acc(W.fit_probe(Xtr[li], Ytr), Xte[li], Yte))
                p = fit_mlp(Xtr[li], Ytr)
                with torch.no_grad():
                    mlp.append(((p(Xte[li]) > 0).float() == Yte).float().mean().item())
            res[f"{mname}_linear"], res[f"{mname}_mlp"] = lin, mlp
        last = len(R["trained"][0]) - 1
        perm_tr = torch.from_numpy(rng.permutation(len(Ytr))); perm_te = torch.from_numpy(rng.permutation(len(Yte)))
        p = fit_mlp(R["trained"][0][last], Ytr[perm_tr])
        with torch.no_grad():
            res["mlp_shuffled_label_last_layer"] = ((p(R["trained"][1][last]) > 0).float() == Yte[perm_te]).float().mean().item()
        if name.startswith("spin"):
            res["copy_initial_state"] = 1.0 - tte["flip parity (s_i != s_i(0))"].mean().item()
        out[name] = res
    return out


# ---------------------------------------------------------------- E: when tracking breaks
def tracking(model, cfg, rng):
    tr = W.make_batch(800, cfg["T"], cfg["beta"], rng); te = W.make_batch(1000, cfg["T"], cfg["beta"], rng)
    Xtr = W.collect(model, torch.from_numpy(tr[0]))[-1]; Xte = W.collect(model, torch.from_numpy(te[0]))[-1]
    Ytr = torch.from_numpy(W.probe_targets(tr[1], tr[2])["bond s_i s_j (Z2-invariant)"])
    Yte = torch.from_numpy(W.probe_targets(te[1], te[2])["bond s_i s_j (Z2-invariant)"])
    p = W.fit_probe(Xtr, Ytr)
    with torch.no_grad():
        acc = ((p(Xte) > 0).float() == Yte).float().mean(-1).numpy()
        klv = M.pred_kl(model(torch.from_numpy(te[0]))[0], te[3]).reshape(-1).numpy()
    N, T = W.N, cfg["T"]
    toks = te[0]
    maxc = np.zeros((toks.shape[0], T), dtype=int)
    for b in range(toks.shape[0]):
        cnt = np.zeros(N, dtype=int)
        for t in range(T):
            maxc[b, t] = cnt.max()                        # before predicting flip t
            cnt[toks[b, N + t]] += 1
    maxc = maxc.reshape(-1)
    bins = {"0": maxc == 0, "1": maxc == 1, "2": maxc == 2, "3": maxc == 3, "4+": maxc >= 4}
    return {k: {"frac": float(v.mean()), "KL": float(klv[v].mean()) if v.any() else None,
                "bond_acc": float(acc[v].mean()) if v.any() else None} for k, v in bins.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--parts", default="ABCDE")
    args = ap.parse_args()
    torch.set_num_threads(os.cpu_count() or 1)
    path = os.path.join(args.dir, "sunum2.json")
    out = json.load(open(path)) if os.path.exists(path) else {}
    for seed in args.seeds:
        model, cfg = load(args.dir, seed)
        rng = np.random.default_rng(7000 + seed)
        r = out.get(str(seed), {})
        hm, mm = M.means(model, torch.from_numpy(W.make_batch(1000, cfg["T"], cfg["beta"], rng)[0]))
        if "D" in args.parts or "A" in args.parts:
            r["attention"] = M.attention_taxonomy(model, torch.from_numpy(W.make_batch(400, cfg["T"], cfg["beta"], rng)[0]))
            r["patching"] = M.patching(model, rng, T=cfg["T"], beta=cfg["beta"])
            r["ablation"] = M.ablation(model, W.make_batch(1000, cfg["T"], cfg["beta"], rng), hm, mm)
            print(f"seed {seed}: D done", flush=True)
        if "A" in args.parts:
            r["circuit"] = circuit(model, cfg, rng, r["patching"], hm, mm)
            print(f"seed {seed}: A done", {n: (round(v['guided'], 3), round(v['random_mean'], 3)) for n, v in r['circuit']['sweep'].items()}, flush=True)
        if "B" in args.parts:
            torch.manual_seed(seed); untrained = W.GPT(cfg["d"], cfg["layers"], 4, W.N + cfg["T"]).eval()
            _, probes = W.run_probes(model, untrained, W.make_batch(1000, cfg["T"], cfg["beta"], rng),
                                     W.make_batch(500, cfg["T"], cfg["beta"], rng), rng)
            r["strong_intervention"] = strong_intervention(model, probes, cfg, rng)
            print(f"seed {seed}: B done", {k: (round(v['frac_closer_to_cf'], 3) if 'frac_closer_to_cf' in v else v) for k, v in r['strong_intervention'].items()}, flush=True)
        if "C" in args.parts:
            torch.manual_seed(seed + 100); untrained = W.GPT(cfg["d"], cfg["layers"], 4, W.N + cfg["T"]).eval()
            r["nonlinear_probes"] = nonlinear_probes(model, untrained, cfg, rng)
            print(f"seed {seed}: C done", flush=True)
        if "E" in args.parts:
            r["tracking"] = tracking(model, cfg, rng)
            print(f"seed {seed}: E done", r["tracking"], flush=True)
        out[str(seed)] = r
        json.dump(out, open(path, "w"), indent=1)
    print("done")


if __name__ == "__main__":
    main()
