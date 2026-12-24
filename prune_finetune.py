"""
E5: prune heads, then briefly fine-tune -> how much smaller can the model get?

For each seed: remove k attention heads (mean-ablation, fixed), fine-tune the remaining
weights for --steps steps on the same task, and measure KL to the analytic distribution.
  * importance-guided: remove the k heads whose single ablation hurt least (from mechanism.json)
  * random control   : remove k random heads
  * k = 0            : same fine-tuning with nothing removed (controls for the extra training)

Usage: python prune_finetune.py --dir results --seeds 0 1 2
Writes <dir>/prune.json
"""
import argparse, json, os
import numpy as np
import torch
import torch.nn.functional as F
import ising_world_rep as W
import mechanism as M

N = W.N
HEAD_PARAMS = 4 * 64 * 16 + 3 * 16   # q,k,v rows + output-projection columns + q,k,v biases (d=64, dh=16)


def run(model, hm, removed, args, rng):
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    model.train()
    for _ in range(args.steps):
        toks, _, _, dists = W.make_batch(args.batch, args.T, args.beta, rng)
        logits = M.forward(model, torch.from_numpy(toks), hm, removed)
        loss = -(torch.from_numpy(dists) * F.log_softmax(logits[:, N - 1:-1], -1)).sum(-1).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    model.eval()
    ev = W.make_batch(1000, args.T, args.beta, np.random.default_rng(777))
    with torch.no_grad():
        before_ft = None
        return M.pred_kl(M.forward(model, torch.from_numpy(ev[0]), hm, removed), ev[3]).mean().item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=5e-4)
    args = ap.parse_args()
    cfg = json.load(open(os.path.join(args.dir, "results.json")))["config"]
    args.T, args.beta = cfg["T"], cfg["beta"]
    W.BETA = cfg["beta"]
    mech = json.load(open(os.path.join(args.dir, "mechanism.json")))
    torch.set_num_threads(os.cpu_count() or 1)
    out = {}
    for seed in args.seeds:
        order = [tuple(x) for x in mech[str(seed)]["ablation"]["prune_order"]]
        rng = np.random.default_rng(9000 + seed)
        res = {}
        plans = [("guided", k, set(order[:k])) for k in (0, 4, 8, 12)]
        allh = [(l, h) for l in range(4) for h in range(4)]
        for k in (8, 12):
            pick = rng.choice(len(allh), size=k, replace=False)
            plans.append(("random", k, {allh[i] for i in pick}))
        for kind, k, removed in plans:
            torch.manual_seed(seed)
            model = W.GPT(cfg["d"], cfg["layers"], 4, N + cfg["T"])
            model.load_state_dict(torch.load(os.path.join(args.dir, f"model_seed{seed}.pt")))
            model.eval()
            hm, _ = M.means(model, torch.from_numpy(W.make_batch(1000, args.T, args.beta, rng)[0]))
            hm = {key: v.detach() for key, v in hm.items()}
            with torch.no_grad():
                ev = W.make_batch(1000, args.T, args.beta, np.random.default_rng(777))
                kl0 = M.pred_kl(M.forward(model, torch.from_numpy(ev[0]), hm, removed), ev[3]).mean().item()
            kl1 = run(model, hm, removed, args, rng)
            key = f"{kind}_{k}"
            res[key] = {"heads_removed": k, "params_removed": k * HEAD_PARAMS,
                        "KL_before_finetune": kl0, "KL_after_finetune": kl1,
                        "removed": sorted(list(map(list, removed)))}
            print(f"seed {seed} {key}: KL {kl0:.4f} -> {kl1:.4f}", flush=True)
        out[seed] = res
        json.dump(out, open(os.path.join(args.dir, "prune.json"), "w"), indent=1)
    print("done")


if __name__ == "__main__":
    main()
