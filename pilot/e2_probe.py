"""E2: does the FCSRL latent carry the hidden-hazard information?

For each run folder (written by train_pilot.py) this fits linear probes on the evaluation
rollout, split by episode (70/30), and reports test AUC for
    target A: a deceptive hazard is within `--radius` m     (decision-critical, hidden)
    target B: the agent will incur hidden cost within the next `--horizon` steps
from three inputs: the observation, the FCSRL latent zs, and the feasibility head score.
If zs is no better than the observation, the representation has not recovered what the
observation hides (expected for single-frame FCSRL).

  python pilot/e2_probe.py exp/pilot/*/
"""
import sys, os, json, argparse, glob
import numpy as np


def auc(y, s):
    y = np.asarray(y).astype(bool)
    if y.all() or (~y).all():
        return float('nan')
    r = np.argsort(np.argsort(s)) + 1
    n1, n0 = y.sum(), (~y).sum()
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def ridge_logit(Xtr, ytr, Xte, lam=1.0, iters=300, lr=0.5):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
    Xtr = np.c_[Xtr, np.ones(len(Xtr))]; Xte = np.c_[Xte, np.ones(len(Xte))]
    w = np.zeros(Xtr.shape[1]); pos = ytr.mean()
    wt = np.where(ytr, 0.5 / max(pos, 1e-6), 0.5 / max(1 - pos, 1e-6))  # balance classes
    for _ in range(iters):
        p = 1 / (1 + np.exp(-Xtr @ w))
        g = Xtr.T @ (wt * (p - ytr)) / len(ytr) + lam * w / len(ytr)
        w -= lr * g
    return Xte @ w


def future_any(x, ep, h):
    out = np.zeros(len(x), bool)
    for e in np.unique(ep):
        i = np.flatnonzero(ep == e); v = x[i] > 0
        c = np.r_[0, np.cumsum(v)]
        for k, idx in enumerate(i):
            out[idx] = (c[min(k + 1 + h, len(i))] - c[k + 1]) > 0
    return out


def probe_rollout(d, radius=0.6, horizon=5, run=''):
    ep = d['episode']; eps = np.unique(ep)
    rng = np.random.default_rng(0); rng.shuffle(eps)
    te = np.isin(ep, eps[: max(1, int(0.3 * len(eps)))])
    targets = {
        f'hidden_within_{radius}m': d['dist_hidden'] < radius,
        f'hidden_cost_next_{horizon}': future_any(d['cost_hidden'], ep, horizon),
    }
    inputs = {'obs': d['obs'], 'zs': d['zs'], 'feasi_score': d['feasi'][:, None]}
    res = []
    for tn, y in targets.items():
        for inn, X in inputs.items():
            s = ridge_logit(X[~te], y[~te].astype(float), X[te])
            res.append(dict(run=run, target=tn, input=inn,
                            pos_rate=float(y[te].mean()), test_auc=auc(y[te], s)))
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument('runs', nargs='+')
    p.add_argument('--radius', type=float, default=0.6)
    p.add_argument('--horizon', type=int, default=5)
    a = p.parse_args()
    res = []
    for run in a.runs:
        f = os.path.join(run, 'eval_rollout.npz')
        if not os.path.exists(f):
            continue
        res += probe_rollout(dict(np.load(f)), a.radius, a.horizon, os.path.basename(os.path.normpath(run)))
    for r in res:
        print(f"{r['run']:<60} {r['target']:<22} {r['input']:<12} pos={r['pos_rate']:.3f} AUC={r['test_auc']:.3f}")
    if res:
        import csv
        with open('e2_probe_results.csv', 'w', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=list(res[0])); w.writeheader(); w.writerows(res)


if __name__ == '__main__':
    main()
