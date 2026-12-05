"""Pick lambda per (method, W) from held-out seed-99 runs by linear-probe mse_haz. Prints JSON."""
import glob, json, sys
best = {}
for f in glob.glob(f"{sys.argv[1] if len(sys.argv) > 1 else 'exp/hsdl/lamsel'}/*/metrics.json"):
    r = json.load(open(f)); c = r["config"]; k = f"{c['method']}_W{c['W']}"; v = r["linear"]["mse_haz"]
    if k not in best or v < best[k][1]: best[k] = (c["lam"], v)
print(json.dumps({k: v[0] for k, v in best.items()}))
