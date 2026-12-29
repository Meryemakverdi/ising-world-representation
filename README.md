# Does a transformer track hidden spins?

**World representations in a small transformer trained on Ising dynamics**
MYZ 310E course project · İstanbul Technical University · Fall 2026 · Meryem Akverdi

> **Türkçe özet.** Sadece mıknatısların dönme sırasını gören küçük bir transformer, mıknatısları hiç görmeden içeride takip ediyor. Bunu mutlak yön olarak değil, "iki komşu aynı yönde mi" şeklinde göreli olarak yapıyor; önce sayıp sonra taşıyarak hesaplıyor; bu bilgiyi nedensel olarak kullanıyor ve aynı mıknatıs çok dönünce bozuluyor. Sunumlar: [`docs/slides/`](docs/slides) · İlerleme günlüğü: [`docs/progress.md`](docs/progress.md)

## Question

A small transformer (205K parameters) is trained on sequences of *accepted* spin flips of a 4×4 periodic Ising model under Metropolis dynamics (β = 0.35). The input holds the initial spins and then only the indices of flipped sites, so **the current spins are never shown**. The next-flip distribution is known analytically, so every prediction can be scored exactly and every internal claim can be checked against the true hidden state.

1. Does the model represent the hidden spins, in absolute form (sᵢ) or in a form invariant under the global flip s → −s (bonds sᵢsⱼ, flip parity)?
2. Is the representation used causally?
3. Which components compute it?
4. Under which physical conditions is it used, and when does it fail?

## Main results (mean over 3 seeds)

| Result | Number |
|---|---|
| KL to the analytic next-flip distribution (0 = perfect) | **0.059** (uniform 0.359, stale initial-state physics 0.590) → 84% lower |
| Bond probe sᵢsⱼ, last layer | 0.72 (majority) → **0.85** linear, **0.90** MLP; untrained model stays at 0.71 |
| Absolute spin probe, last layer | **0.60**, below copying the initial state (0.75); MLP probe 0.89 in 1 of 3 seeds, ~0.60 in the others |
| Probe-direction intervention, edit strength 8 | 45% of predictions move toward the counterfactual (random direction 30%) |
| Same, cold system (β = 0.60), strength 16 | **83%** vs 16% random |
| Layer-1 attention to the same site's past flips | ≈ 5× chance (later layers ≈ 1×) |
| Keeping patching-selected vs random later heads | same KL → the moving step is distributed |
| Model depth | 1 layer 41% · 2 layers 67% · 4 layers 84% error reduction |
| Error vs repeated flips of one site | KL 0.011 → 0.101 (×9); bond-probe errors predict output error (Spearman ρ = 0.60) |

| Condition | KL reduction | Bond probe | Intervention: probe / random |
|---|---|---|---|
| 3×3 | 96% | 0.69 → 0.91 | 7% / 5% |
| **4×4 (main)** | **84%** | **0.72 → 0.85** | **34% / 23%** |
| 5×5 | 49% | 0.72 → 0.75 | 47% / 44% |
| β = 0.20 (hot) | 37% | 0.59 → 0.67 | 52% / 52% |
| β = 0.60 (cold) | 96% | 0.88 → 0.97 | 24% / 5% |

**Reading.** The model keeps what the physics needs: symmetry-invariant relations rather than an absolute spin map. Layer-1 heads count each site's flips; later layers move this information to the prediction position in a distributed way. It uses the state only as much as the dynamics depend on it, and it fails when counting gets long.

## Reproduce

Python 3, CPU only. Trained models and all result files are included, so figures can be redrawn without retraining.

```bash
pip install -r requirements.txt
bash run_all.sh            # everything from scratch, about 2 hours on a CPU
```

Single steps:

```bash
python ising_world_rep.py --seeds 0 1 2 --steps 4000 --n_probe 1000 --soft --T 24 --out results   # training, KL, probes, intervention
python mechanism.py --dir results --seeds 0 1 2          # attention, ablation, patching
python prune_finetune.py --dir results --seeds 0 1 2     # head removal + fine-tuning
bash run_sweeps.sh && python sweep_summary.py results sweeps   # lattice, temperature, model size
bash run_sunum2.sh                                       # circuit sweep, dose-response, MLP probes, failure analysis
```

A Colab version of the main steps is in [`notebooks/colab_quickstart.ipynb`](notebooks/colab_quickstart.ipynb).

## Repository layout

| Path | Contents |
|---|---|
| `ising_world_rep.py` | Simulation, model, training, KL evaluation, probes with controls, interventions |
| `mechanism.py` · `prune_finetune.py` | Attention, ablation, activation patching · head removal |
| `sunum2.py` | Presentation II analyses: circuit sweep, dose-response, nonlinear probes, failure analysis |
| `plot_*.py` · `sweep_summary.py` | Figures and summary tables |
| `run_all.sh` · `run_sweeps.sh` · `run_sunum2.sh` | Reproduction scripts |
| `results/` | Main run (3 seeds): `results.json`, `mechanism.json`, `prune.json`, `sunum2.json`, models, figures; `results/sunum2_figs/` |
| `sweeps/<run>/` | Lattice (`L3`, `L5`), temperature (`beta020`, `beta060`) and model-size (`layers1`, `layers2`, `d32`, `d32_layers2`) runs; `sweeps/summary.json` and figures |
| `docs/slides/` | Presentation I and II (PDF) |
| `docs/progress.md` | Progress log, newest first |

## AI assistance

An AI assistant (Claude, Anthropic) was used to help write code, run analyses and draft text and figures. The author checked the results against the output files and is responsible for all claims.

## License

MIT
