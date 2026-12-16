"""
Ising world-representation experiment (MYZ 310E project, Presentation I).

A small transformer is trained from scratch on sequences of *accepted* spin
flips of a 4x4 periodic Ising model. The input contains the initial spin
configuration (16 prefix tokens) followed by flip-site tokens only; the current
spin state is never shown. We ask whether the model builds an internal spin
map, and whether that map is absolute (s_i) or Z2-invariant (bonds s_i s_j),
and whether it is causally used.

Usage:  python ising_world_rep.py --seeds 0 1 2 --steps 6000
Outputs: results/results.json, results/*.png
"""
import argparse, json, math, os, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

L_SIDE = 4
N = L_SIDE * L_SIDE
TOK_DOWN, TOK_UP = N, N + 1
VOCAB = N + 2

# ---------------------------------------------------------------- Ising physics
def neighbours():
    nb = np.zeros((N, 4), dtype=np.int64)
    for r in range(L_SIDE):
        for c in range(L_SIDE):
            i = r * L_SIDE + c
            nb[i] = [((r - 1) % L_SIDE) * L_SIDE + c, ((r + 1) % L_SIDE) * L_SIDE + c,
                     r * L_SIDE + (c - 1) % L_SIDE, r * L_SIDE + (c + 1) % L_SIDE]
    return nb

NB = neighbours()
BONDS = np.array(sorted({tuple(sorted((i, j))) for i in range(N) for j in NB[i]}))  # 32 bonds for 4x4


def set_lattice(L):
    """Switch to an L x L periodic lattice (default 4). Updates all module-level constants."""
    global L_SIDE, N, TOK_DOWN, TOK_UP, VOCAB, NB, BONDS, _POOL
    L_SIDE, N = L, L * L
    TOK_DOWN, TOK_UP, VOCAB = N, N + 1, N + 2
    NB = neighbours()
    BONDS = np.array(sorted({tuple(sorted((i, j))) for i in range(N) for j in NB[i]}))
    _POOL = {}


def flip_dist(s, beta):
    """Analytic distribution of the next *accepted* flip under Metropolis with
    uniform site proposals: p_i  proportional to  min(1, exp(-beta*dE_i))."""
    dE = 2.0 * s * s[:, NB].sum(-1)              # J = 1
    a = np.minimum(1.0, np.exp(-beta * dE))
    return a / a.sum(-1, keepdims=True)


def equilibrium_init(B, beta, rng, sweeps=30):
    s = rng.choice([-1, 1], size=(B, N)).astype(np.float64)
    for _ in range(sweeps * N):
        i = rng.integers(0, N, size=B)
        dE = 2.0 * s[np.arange(B), i] * s[np.arange(B)[:, None], NB[i]].sum(-1)
        acc = rng.random(B) < np.minimum(1.0, np.exp(-beta * dE))
        s[np.arange(B)[acc], i[acc]] *= -1
    return s


_POOL = {}

def make_batch(B, T, beta, rng):
    """Returns tokens (B, N+T), states before each prediction (B, T, N),
    initial state (B, N) and analytic next-flip distributions (B, T, N).
    Initial states are drawn from a pool of equilibrated Metropolis samples."""
    if beta not in _POOL:
        _POOL[beta] = equilibrium_init(50000, beta, np.random.default_rng(12345))
    s = _POOL[beta][rng.integers(0, len(_POOL[beta]), size=B)].copy()
    s0 = s.copy()
    toks = np.zeros((B, N + T), dtype=np.int64)
    toks[:, :N] = np.where(s > 0, TOK_UP, TOK_DOWN)
    states = np.zeros((B, T, N), dtype=np.float32)
    dists = np.zeros((B, T, N), dtype=np.float32)
    for t in range(T):
        p = flip_dist(s, beta)
        states[:, t] = s
        dists[:, t] = p
        u = rng.random((B, 1))
        k = (p.cumsum(-1) < u).sum(-1).clip(0, N - 1)
        toks[:, N + t] = k
        s[np.arange(B), k] *= -1
    return toks, states, s0.astype(np.float32), dists

# ---------------------------------------------------------------- model
class Block(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.h = h

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(self.ln1(x)).split(D, -1)
        q, k, v = [z.view(B, T, self.h, D // self.h).transpose(1, 2) for z in (q, k, v)]
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(y.transpose(1, 2).reshape(B, T, D))
        return x + self.mlp(self.ln2(x))


class GPT(nn.Module):
    def __init__(self, d=64, layers=4, heads=4, ctx=64):
        super().__init__()
        self.tok, self.pos = nn.Embedding(VOCAB, d), nn.Embedding(ctx, d)
        self.blocks = nn.ModuleList([Block(d, heads) for _ in range(layers)])
        self.ln, self.head = nn.LayerNorm(d), nn.Linear(d, N)

    def forward(self, idx, edit=None):
        """edit: optional fn(layer_index, x) -> x applied to the residual stream
        after the embedding (layer 0) and after each block (layer 1..L)."""
        x = self.tok(idx) + self.pos(torch.arange(idx.shape[1]))
        resid = [x]
        if edit: x = edit(0, x)
        for li, b in enumerate(self.blocks, 1):
            x = b(x)
            resid.append(x)
            if edit: x = edit(li, x)
        return self.head(self.ln(x)), resid

# ---------------------------------------------------------------- helpers
def pred_logits(model, toks, edit=None):
    logits, resid = model(toks, edit)
    # position N-1+t predicts flip t
    return logits[:, N - 1:-1], [r[:, N - 1:-1] for r in resid]


def kl(p, logq):
    p = p.clamp_min(1e-12)
    return (p * (p.log() - logq)).sum(-1)


def train(model, args, rng, log):
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.steps, pct_start=0.05)
    t0 = time.time()
    for step in range(args.steps):
        toks, _, _, dists = make_batch(args.batch, args.T, args.beta, rng)
        toks = torch.from_numpy(toks)
        logits, _ = pred_logits(model, toks)
        if args.soft:   # target = analytic next-flip distribution (input still contains no spins)
            loss = -(torch.from_numpy(dists) * F.log_softmax(logits, -1)).sum(-1).mean()
        else:           # target = the sampled next flip
            loss = F.cross_entropy(logits.reshape(-1, N), toks[:, N:].reshape(-1))
        opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        if step % max(1, args.steps // 10) == 0 or step == args.steps - 1:
            log(f"  step {step:6d}  loss {loss.item():.4f}  ({time.time()-t0:.0f}s)")


@torch.no_grad()
def evaluate(model, data):
    toks, states, s0, dists = data
    logits, _ = pred_logits(model, torch.from_numpy(toks))
    logq = F.log_softmax(logits, -1)
    p = torch.from_numpy(dists)
    res = {"KL_model": kl(p, logq).mean().item(),
           "KL_uniform": kl(p, torch.full_like(p, -math.log(N))).mean().item()}
    # stale baseline: model that only knows the initial state and ignores flips
    stale = torch.from_numpy(flip_dist(s0.astype(np.float64), BETA)).float()
    res["KL_stale_init_state"] = kl(p, stale.log().unsqueeze(1).expand_as(p)).mean().item()
    # KL as a function of how many flips have happened
    res["KL_model_by_t"] = kl(p, logq).mean(0).tolist()
    return res


def probe_targets(states, s0):
    """states (B,T,N) +-1 -> dict of binary targets (B*T, K)."""
    s = states.reshape(-1, N)
    init = np.repeat(s0, states.shape[1], axis=0)
    return {
        "spin s_i (absolute)": (s > 0).astype(np.float32),
        "flip parity (s_i != s_i(0))": (s != init).astype(np.float32),
        "bond s_i s_j (Z2-invariant)": (s[:, BONDS[:, 0]] * s[:, BONDS[:, 1]] > 0).astype(np.float32),
    }


def fit_probe(X, Y, epochs=400, lr=1e-2, wd=1e-4):
    probe = nn.Linear(X.shape[1], Y.shape[1])
    opt = torch.optim.Adam(probe.parameters(), lr=lr, weight_decay=wd)
    for _ in range(epochs):
        opt.zero_grad()
        F.binary_cross_entropy_with_logits(probe(X), Y).backward()
        opt.step()
    return probe


def probe_acc(probe, X, Y):
    with torch.no_grad():
        return ((probe(X) > 0).float() == Y).float().mean().item()


@torch.no_grad()
def collect(model, toks):
    _, resid = pred_logits(model, toks)
    return [r.reshape(-1, r.shape[-1]) for r in resid]


def run_probes(trained, untrained, tr, te, rng):
    out = {}
    tgt_tr, tgt_te = probe_targets(tr[1], tr[2]), probe_targets(te[1], te[2])
    R = {"trained": (collect(trained, torch.from_numpy(tr[0])), collect(trained, torch.from_numpy(te[0]))),
         "untrained": (collect(untrained, torch.from_numpy(tr[0])), collect(untrained, torch.from_numpy(te[0])))}
    probes = {}
    for name in tgt_tr:
        Ytr, Yte = torch.from_numpy(tgt_tr[name]), torch.from_numpy(tgt_te[name])
        maj = (Ytr.mean(0) > 0.5).float()
        res = {"majority": (maj == Yte).float().mean().item()}
        if name.startswith("spin"):   # "copy the initial state" baseline: s_i(t) = s_i(0)
            res["copy_initial_state"] = 1.0 - tgt_te["flip parity (s_i != s_i(0))"].mean().item()
        for mname, (Xtr_l, Xte_l) in R.items():
            accs = []
            for li in range(len(Xtr_l)):
                p = fit_probe(Xtr_l[li], Ytr)
                accs.append(probe_acc(p, Xte_l[li], Yte))
                if mname == "trained" and name.startswith("flip parity"):
                    probes[li] = p   # intervention uses the parity probe (flipping parity of k == flipping s_k)
            res[mname] = accs
        # label-shuffle control (selectivity, Hewitt & Liang style): same probe, labels
        # permuted across examples -> what a probe can fit with no real signal
        perm_tr = torch.from_numpy(rng.permutation(len(Ytr)))
        perm_te = torch.from_numpy(rng.permutation(len(Yte)))
        best = int(np.argmax(res["trained"]))
        p = fit_probe(R["trained"][0][best], Ytr[perm_tr])
        res["shuffled_label_control_at_best_layer"] = probe_acc(p, R["trained"][1][best], Yte[perm_te])
        out[name] = res
    return out, probes


@torch.no_grad()
def intervention(model, probes, data, start_layer, target_logit=4.0, n_layers=None, rng=None):
    """Probe-direction intervention at the last prediction position.
    For a random site k: push the residual along the spin-probe direction of site
    k so the flip-parity probe reads the *opposite* value (at layers start_layer..L). Compare the
    model's new next-flip distribution with the analytic distribution of the
    counterfactual state (site k flipped). Control: random direction, same norm."""
    toks, states, s0, dists = data
    toks = torch.from_numpy(toks)
    B = toks.shape[0]
    L = len(model.blocks)
    s_last = states[:, -1].astype(np.float64)
    k = rng.integers(0, N, size=B)
    s_cf = s_last.copy(); s_cf[np.arange(B), k] *= -1
    p_orig = torch.from_numpy(flip_dist(s_last, BETA)).float()
    p_cf = torch.from_numpy(flip_dist(s_cf, BETA)).float()
    kt = torch.from_numpy(k)
    layers = list(range(start_layer, L + 1))
    gen = torch.Generator().manual_seed(0)
    rand_dirs = {li: F.normalize(torch.randn(B, model.tok.embedding_dim, generator=gen), dim=-1) for li in layers}

    def make_edit(kind):
        def edit(li, x):
            if li not in layers:
                return x
            x = x.clone()
            h = x[:, -2]                              # last prediction position (predicts final flip)
            W, b = probes[li].weight[kt], probes[li].bias[kt]
            z = (h * W).sum(-1) + b
            new_z = -torch.sign(z) * torch.maximum(z.abs(), torch.full_like(z, target_logit))
            delta = ((new_z - z) / (W * W).sum(-1)).unsqueeze(-1) * W
            if kind == "random":
                delta = rand_dirs[li] * delta.norm(dim=-1, keepdim=True)
            x[:, -2] = h + delta
            return x
        return edit

    res = {}
    for kind in ["none", "probe", "random"]:
        logits, _ = model(toks, None if kind == "none" else make_edit(kind))
        logq = F.log_softmax(logits[:, -2], -1)
        kl_cf, kl_orig = kl(p_cf, logq), kl(p_orig, logq)
        res[kind] = {"KL_to_counterfactual": kl_cf.mean().item(),
                     "KL_to_original": kl_orig.mean().item(),
                     "frac_closer_to_counterfactual": (kl_cf < kl_orig).float().mean().item()}
    return res

# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--T", type=int, default=32)
    ap.add_argument("--beta", type=float, default=0.35)
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--n_probe", type=int, default=1500)
    ap.add_argument("--out", default="results")
    ap.add_argument("--soft", action="store_true", help="train on analytic next-flip distribution")
    ap.add_argument("--L", type=int, default=4, help="lattice side (L x L periodic)")
    args = ap.parse_args()
    global BETA; BETA = args.beta
    if args.L != 4:
        set_lattice(args.L)
    os.makedirs(args.out, exist_ok=True)
    torch.set_num_threads(os.cpu_count() or 1)
    logf = open(os.path.join(args.out, "log.txt"), "a")
    def log(m): print(m, flush=True); logf.write(m + "\n"); logf.flush()

    all_res = {"config": vars(args)}
    for seed in args.seeds:
        log(f"=== seed {seed} ===")
        torch.manual_seed(seed); rng = np.random.default_rng(seed)
        mk = lambda: GPT(args.d, args.layers, 4, N + args.T)
        model, untrained = mk(), mk()
        nparam = sum(p.numel() for p in model.parameters())
        log(f"params: {nparam}  ({nparam*4/1e6:.2f} MB fp32)")
        t0 = time.time()
        train(model, args, rng, log)
        train_time = time.time() - t0
        model.eval(); untrained.eval()
        erng = np.random.default_rng(1000 + seed)
        ev = make_batch(2000, args.T, args.beta, erng)
        E = evaluate(model, ev)
        log(f"EVAL  KL_model {E['KL_model']:.4f} | KL_uniform {E['KL_uniform']:.4f} | KL_stale {E['KL_stale_init_state']:.4f}")
        tr = make_batch(args.n_probe, args.T, args.beta, erng)
        te = make_batch(args.n_probe // 2, args.T, args.beta, erng)
        P, probes = run_probes(model, untrained, tr, te, erng)
        for name, r in P.items():
            log(f"PROBE {name}: majority {r['majority']:.3f} | copy-init {r.get('copy_initial_state', float('nan')):.3f} | shuffled-label ctrl {r['shuffled_label_control_at_best_layer']:.3f}")
            for li, (a, u) in enumerate(zip(r["trained"], r["untrained"])):
                log(f"   layer {li}: trained {a:.3f}  untrained {u:.3f}")
        I = {}
        for start in range(1, args.layers + 1):
            I[start] = intervention(model, probes, make_batch(1000, args.T, args.beta, erng), start, rng=erng)
            r = I[start]
            log(f"INTERVENE from layer {start}: KL->cf none {r['none']['KL_to_counterfactual']:.3f} "
                f"probe {r['probe']['KL_to_counterfactual']:.3f} random {r['random']['KL_to_counterfactual']:.3f} | "
                f"closer-to-cf: probe {r['probe']['frac_closer_to_counterfactual']:.2f} "
                f"random {r['random']['frac_closer_to_counterfactual']:.2f} none {r['none']['frac_closer_to_counterfactual']:.2f}")
        torch.save(model.state_dict(), os.path.join(args.out, f"model_seed{seed}.pt"))
        all_res[seed] = {"params": nparam, "train_seconds": train_time, "eval": E, "probes": P, "intervention": I}
        json.dump(all_res, open(os.path.join(args.out, "results.json"), "w"), indent=1)
    log("done")


if __name__ == "__main__":
    main()
