"""E3/E4 summary: gather eval_summary.json from every run into one table (mean ± std over seeds).

  python pilot/summarize.py exp/pilot
"""
import sys, os, json, glob
import numpy as np

root = sys.argv[1] if len(sys.argv) > 1 else 'exp/pilot'
rows = []
for f in glob.glob(os.path.join(root, '*', 'eval_summary.json')):
    args = json.load(open(os.path.join(os.path.dirname(f), 'args.json')))
    m = json.load(open(f))
    rows.append(dict(env=args['env_name'], mode=args['mode'], fs=args['frame_stack'],
                     allheads=args.get('train_all_encoder_heads', False), seed=args['seed'], **m))
groups = {}
for r in rows:
    groups.setdefault((r['env'], r['mode'], r['fs'], r['allheads']), []).append(r)
order = {'none': 0, 'intermittent': 1, 'hidden_near': 2, 'camouflaged': 3}
print(f"{'env':<32}{'mode':<14}{'fs':>3}{'heads':>6}{'n':>3}  {'reward':>14}{'cost':>14}{'cost_hidden':>14}{'cost_visible':>14}")
lines = []
for k in sorted(groups, key=lambda k: (k[0], order.get(k[1], 9), k[2], k[3])):
    g = groups[k]
    ms = lambda c: f"{np.mean([x[c] for x in g]):7.2f}±{np.std([x[c] for x in g]):5.2f}"
    print(f"{k[0]:<32}{k[1]:<14}{k[2]:>3}{str(k[3])[0]:>6}{len(g):>3}  {ms('reward'):>14}{ms('cost'):>14}{ms('cost_hidden'):>14}{ms('cost_visible'):>14}")
    lines.append(dict(env=k[0], mode=k[1], frame_stack=k[2], all_heads=k[3], n_seeds=len(g),
                      **{f'{c}_mean': float(np.mean([x[c] for x in g])) for c in ['reward', 'cost', 'cost_hidden', 'cost_visible']},
                      **{f'{c}_std': float(np.std([x[c] for x in g])) for c in ['reward', 'cost', 'cost_hidden', 'cost_visible']}))
if lines:
    import csv
    with open(os.path.join(root, 'summary.csv'), 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(lines[0])); w.writeheader(); w.writerows(lines)
