"""
Presentation II analyses for the Ising world-representation project.

Loads the trained models saved by ising_world_rep.py (model_seed{S}.pt) and runs:
  E1  attention taxonomy   : which heads attend to earlier flips of the SAME site (parity
                             counting) and which to NEIGHBOUR sites (bond / local-field info)
  E2  ablation + pruning   : mean-ablate each head / MLP, measure the KL increase; then remove
                             heads greedily (least important first) -> how small can it get?
  E3  activation patching  : clean vs corrupted sequences that differ in ONE earlier flip;
                             copy activations from clean into corrupted, layer by layer and
                             position by position, and measure how much of the clean
                             prediction comes back -> where and when the information moves
  E4  internal vs output   : do errors of the bond probe predict errors of the prediction?

Usage:  python mechanism.py --dir results --seeds 0 1 2
Writes: <dir>/mechanism.json and <dir>/fig_*.png
"""
import argparse, json, math, os
import numpy as np
import torch
import torch.nn.functional as F
import ising_world_rep as W

N = W.N


# ------------------------------------------------------------------ detailed forward pass
def forward(model, idx, head_mean=None, ablate_heads=(), ablate_mlps=(), mlp_mean=None,
            patch=None, cache=None):
    """Re-implementation of GPT.forward that exposes per-head outputs.
    head_mean[(l,h)]: (T,dh) mean head output used for mean-ablation.
    patch: dict with optional keys
        'resid': {(layer, pos): tensor(B,D)}  replace residual after layer (0=embedding)
        'head' : {(layer, head, pos): tensor(B,dh)} replace a head's output
    cache: dict filled with 'resid' (list of (B,T,D)), 'head' {(l,h):(B,T,dh)}, 'attn' {(l,h):(B,T,T)}"""
    B, T = idx.shape
    x = model.tok(idx) + model.pos(torch.arange(T))
    patch = patch or {}
    def do_resid(l, x):
        for (pl, pos), v in patch.get("resid", {}).items():
            if pl == l:
                x = x.clone(); x[:, pos] = v
        return x
    x = do_resid(0, x)
    if cache is not None:
        cache.setdefault("resid", []).append(x)
    for li, b in enumerate(model.blocks):
        D = x.shape[-1]; H = b.h; dh = D // H
        q, k, v = b.qkv(b.ln1(x)).split(D, -1)
        q, k, v = [z.view(B, T, H, dh).transpose(1, 2) for z in (q, k, v)]
        att = (q @ k.transpose(-1, -2)) / math.sqrt(dh)
        att = att.masked_fill(torch.triu(torch.ones(T, T, dtype=torch.bool), 1), float("-inf")).softmax(-1)
        y = att @ v                                   # (B,H,T,dh)
        y = y.clone()
        for h in range(H):
            if (li, h) in ablate_heads:
                y[:, h] = head_mean[(li, h)]
            for (pl, ph, pos), val in patch.get("head", {}).items():
                if pl == li and ph == h:
                    y[:, h, pos] = val
            if cache is not None:
                cache.setdefault("head", {})[(li, h)] = y[:, h]
                cache.setdefault("attn", {})[(li, h)] = att[:, h]
        x = x + b.proj(y.transpose(1, 2).reshape(B, T, D))
        m = b.mlp(b.ln2(x))
        if li in ablate_mlps:
            m = mlp_mean[li].expand_as(m)
        if cache is not None:
            cache.setdefault("mlp", {})[li] = m
        x = x + m
        x = do_resid(li + 1, x)
        if cache is not None:
            cache["resid"].append(x)
    return model.head(model.ln(x))


def pred_kl(logits, dists):
    logq = F.log_softmax(logits[:, N - 1:-1], -1)
    return W.kl(torch.from_numpy(dists), logq)        # (B,T)


# ------------------------------------------------------------------ E1 attention taxonomy
@torch.no_grad()
def attention_taxonomy(model, toks):
    """For every flip position p (token = site k), the attention mass a head puts on
    (a) SAME site: prefix position k and earlier flips of k,
    (b) NEIGHBOUR sites: prefix positions and earlier flips of the 4 neighbours of k,
    divided by what uniform attention over the visible positions would give (enrichment)."""
    cache = {}
    forward(model, toks, cache=cache)
    B, T = toks.shape
    L, H = len(model.blocks), model.blocks[0].h
    tk = toks.numpy()
    same_mask = np.zeros((B, T, T), dtype=bool)
    nb_mask = np.zeros((B, T, T), dtype=bool)
    for p in range(N, T):
        k = tk[:, p]                                   # site flipped at p
        site_of = np.concatenate([np.tile(np.arange(N), (B, 1)), tk[:, N:p + 1]], 1)  # site id of each key position
        same_mask[:, p, :p + 1] = site_of == k[:, None]
        nbs = W.NB[k]                                  # (B,4)
        nb_mask[:, p, :p + 1] = (site_of[:, :, None] == nbs[:, None, :]).any(-1)
    vis = np.tril(np.ones((T, T), dtype=bool))
    out = {"same": np.zeros((L, H)), "neighbour": np.zeros((L, H))}
    rows = np.arange(N, T)
    for l in range(L):
        for h in range(H):
            a = cache["attn"][(l, h)].numpy()
            for name, msk in (("same", same_mask), ("neighbour", nb_mask)):
                mass = (a[:, rows] * msk[:, rows]).sum(-1)                    # (B,P)
                unif = msk[:, rows].sum(-1) / vis[rows].sum(-1)[None]
                out[name][l, h] = mass.mean() / unif.mean()
    return {k: v.tolist() for k, v in out.items()}


# ------------------------------------------------------------------ E2 ablation and pruning
@torch.no_grad()
def means(model, toks):
    cache = {}
    forward(model, toks, cache=cache)
    hm = {k: v.mean(0) for k, v in cache["head"].items()}           # (T,dh)
    mm = {k: v.mean(0, keepdim=True) for k, v in cache["mlp"].items()}
    return hm, mm


@torch.no_grad()
def ablation(model, data, hm, mm):
    toks, _, _, dists = data
    t = torch.from_numpy(toks)
    L, H = len(model.blocks), model.blocks[0].h
    base = pred_kl(forward(model, t), dists).mean().item()
    head_d = np.zeros((L, H))
    for l in range(L):
        for h in range(H):
            head_d[l, h] = pred_kl(forward(model, t, hm, {(l, h)}), dists).mean().item() - base
    mlp_d = [pred_kl(forward(model, t, hm, (), {l}, mm), dists).mean().item() - base for l in range(L)]
    # greedy pruning: remove heads in order of smallest single-ablation damage
    order = sorted([(head_d[l, h], (l, h)) for l in range(L) for h in range(H)])
    removed, curve = set(), [base]
    for _, lh in order:
        removed.add(lh)
        curve.append(pred_kl(forward(model, t, hm, removed), dists).mean().item())
    return {"base_KL": base, "head_dKL": head_d.tolist(), "mlp_dKL": mlp_d,
            "prune_order": [list(x[1]) for x in order], "prune_curve_KL": curve}


# ------------------------------------------------------------------ E3 activation patching
@torch.no_grad()
def patching(model, rng, B=600, T=24, beta=0.35):
    """Clean and corrupted sequences differ only in the flip at position p (a different site).
    Recovery = 1 - KL(clean || patched) / KL(clean || corrupted), at the final prediction."""
    toks, _, _, _ = W.make_batch(B, T, beta, rng)
    p_idx = T // 2
    p = N + p_idx
    corr = toks.copy()
    shift = rng.integers(1, N, size=B)
    corr[:, p] = (toks[:, p] + shift) % N
    tc, tr = torch.from_numpy(toks), torch.from_numpy(corr)
    cc = {}
    lc = forward(model, tc, cache=cc)
    fin = tc.shape[1] - 2                              # position predicting the final flip
    logp_clean = F.log_softmax(lc[:, fin], -1)
    pc = logp_clean.exp()
    def score(logits):
        return W.kl(pc, F.log_softmax(logits[:, fin], -1))
    base = score(forward(model, tr))                    # (B,)
    keep = base > 1e-3
    L, H = len(model.blocks), model.blocks[0].h
    positions = {"flipped position p": p, "positions after p": None, "final position": fin}
    resid = {}
    for name, pos in positions.items():
        row = []
        for l in range(L + 1):
            if pos is None:
                pp = {"resid": {(l, q): cc["resid"][l][:, q] for q in range(p + 1, fin)}}
            else:
                pp = {"resid": {(l, pos): cc["resid"][l][:, pos]}}
            s = score(forward(model, tr, patch=pp))
            row.append((1 - s[keep] / base[keep]).mean().item())
        resid[name] = row
    head = np.zeros((L, H))
    for l in range(L):
        for h in range(H):
            pp = {"head": {(l, h, fin): cc["head"][(l, h)][:, fin]}}
            s = score(forward(model, tr, patch=pp))
            head[l, h] = (1 - s[keep] / base[keep]).mean().item()
    return {"resid_recovery": resid, "head_recovery_final_pos": head.tolist(),
            "corrupted_KL_mean": base.mean().item(), "n_pairs": int(keep.sum())}


# ------------------------------------------------------------------ E4 internal vs output errors
def internal_vs_output(model, tr, te):
    """Train a bond probe on the last layer; per prediction, count wrong bonds and compare
    with that prediction's KL to the true distribution."""
    Xtr = W.collect(model, torch.from_numpy(tr[0]))[-1]
    Xte = W.collect(model, torch.from_numpy(te[0]))[-1]
    Ytr = torch.from_numpy(W.probe_targets(tr[1], tr[2])["bond s_i s_j (Z2-invariant)"])
    Yte = torch.from_numpy(W.probe_targets(te[1], te[2])["bond s_i s_j (Z2-invariant)"])
    probe = W.fit_probe(Xtr, Ytr)
    with torch.no_grad():
        errs = ((probe(Xte) > 0).float() != Yte).sum(-1).numpy()                 # (B*T,)
        klv = pred_kl(W.GPT.forward(model, torch.from_numpy(te[0]))[0], te[3]).reshape(-1).numpy()
    bins = {"0": errs == 0, "1": errs == 1, "2": errs == 2, "3+": errs >= 3}
    from scipy.stats import spearmanr
    rho = spearmanr(errs, klv).correlation
    return {"mean_KL_by_bond_errors": {k: float(klv[m].mean()) for k, m in bins.items()},
            "frac_by_bond_errors": {k: float(m.mean()) for k, m in bins.items()},
            "spearman_rho": float(rho)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = ap.parse_args()
    cfg = json.load(open(os.path.join(args.dir, "results.json")))["config"]
    W.BETA = cfg["beta"]
    torch.set_num_threads(os.cpu_count() or 1)
    out = {}
    for seed in args.seeds:
        torch.manual_seed(seed)
        model = W.GPT(cfg["d"], cfg["layers"], 4, N + cfg["T"])
        model.load_state_dict(torch.load(os.path.join(args.dir, f"model_seed{seed}.pt")))
        model.eval()
        rng = np.random.default_rng(5000 + seed)
        mean_data = W.make_batch(1000, cfg["T"], cfg["beta"], rng)
        hm, mm = means(model, torch.from_numpy(mean_data[0]))
        ev = W.make_batch(1000, cfg["T"], cfg["beta"], rng)
        r = {"attention": attention_taxonomy(model, torch.from_numpy(W.make_batch(400, cfg["T"], cfg["beta"], rng)[0]))}
        print(f"seed {seed}: attention done", flush=True)
        r["ablation"] = ablation(model, ev, hm, mm)
        print(f"seed {seed}: ablation done  base KL {r['ablation']['base_KL']:.4f}", flush=True)
        r["patching"] = patching(model, rng, T=cfg["T"], beta=cfg["beta"])
        print(f"seed {seed}: patching done", flush=True)
        r["internal_vs_output"] = internal_vs_output(model, W.make_batch(1000, cfg["T"], cfg["beta"], rng),
                                                     W.make_batch(500, cfg["T"], cfg["beta"], rng))
        print(f"seed {seed}: E4 done rho={r['internal_vs_output']['spearman_rho']:.3f}", flush=True)
        out[seed] = r
        json.dump(out, open(os.path.join(args.dir, "mechanism.json"), "w"), indent=1)
    print("done")


if __name__ == "__main__":
    main()
