#%% imports

import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d
import pandas as pd
import scienceplots
plt.style.use(['science', 'no-latex'])
plt.rcParams.update({
    'font.size': 10,        # Base font size
    'axes.labelsize': 30,   # Axis label font size
    'xtick.labelsize': 36,  # X-axis tick label size
    'ytick.labelsize': 36,  # Y-axis tick label size
    'legend.fontsize': 36,  # Legend font size
})

#%% load data for RQ1 and RQ2

# Example metrics produced by the inference scripts (test_crl2_*.py) are
# shipped in assets/example_data/. Set ENV to one of:
#   "darkroom", "point", "car", "ant_velocity", "cheetah_velocity"
# To plot your own run instead, point DATA_DIR/ENV at its inner_episode_trends*.npz.
ENV = "point"

DATA_DIR = "assets/example_data"
OUT_DIR = "plots"
os.makedirs(OUT_DIR, exist_ok=True)

data = np.load(os.path.join(DATA_DIR, f"{ENV}.npz"))
rets_ = data["rets"]                # (num_runs, num_inner_episodes)
costs_ = data["costs"]              # (num_runs, num_inner_episodes)
cost_limits_ = data["cost_limits"]  # (num_runs, num_inner_episodes)

# Cost-to-go range for the RQ2 binning, derived from the data itself.
ctg_range = (float(cost_limits_.min()), float(cost_limits_.max()))

#%% Plot for RQ1

rets = rets_.copy()
costs = costs_.copy()

# Means and standard errors over the first dimension (across runs)
rets_mean = np.mean(rets, axis=0)
rets_std = np.std(rets, axis=0) / np.sqrt(rets.shape[0])
costs_mean = np.mean(costs, axis=0)
costs_std = np.std(costs, axis=0) / np.sqrt(rets.shape[0])

# Create episode indices
episode_indices = np.arange(len(rets_mean))

# line plot of rets and costs against index with shaded std regions
plt.figure(figsize=(10, 6))

# Create the first y-axis for returns
ax1 = plt.gca()
ax1.plot(episode_indices, rets_mean, label='Return', linewidth=2, color='blue')
ax1.fill_between(episode_indices, rets_mean - rets_std, rets_mean + rets_std,
                 alpha=0.2, color='blue')
ax1.set_xlabel('Episode Index $k$')
ax1.set_ylabel('Return', color='blue')
ax1.tick_params(axis='y', labelcolor='blue')
ax1.grid(True, alpha=0.3)

# Create the second y-axis for cost
ax2 = ax1.twinx()
ax2.plot(episode_indices, costs_mean, label='Cost', linewidth=2, color='red')
ax2.fill_between(episode_indices, costs_mean - costs_std,
                 costs_mean + costs_std,
                 alpha=0.2, color='red')
ax2.set_ylabel('Cost', color='red')
ax2.tick_params(axis='y', labelcolor='red')

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, f'RQ1_{ENV}.pdf'), bbox_inches='tight', dpi=300, format='pdf')
plt.show()

#%% Plot for RQ2

cost_limits = cost_limits_[:, 0]
rets = rets_
costs = costs_

bins = np.linspace(ctg_range[0], ctg_range[1], 10)
n_bins = len(bins) - 1  # bin into the 9 intervals defined by the 10 edges

# Assign each run to a bin, clamping boundary values into the valid range.
bin_indices = np.clip(np.digitize(cost_limits, bins) - 1, 0, n_bins - 1)
total_returns = rets.sum(axis=1)
max_costs = np.percentile(costs, 95, axis=1)

df = pd.DataFrame({
    'cost_limits': cost_limits,
    'total_returns': total_returns,
    'max_costs': max_costs,
    'bin_index': bin_indices
})

grp = df.groupby('bin_index')
# Reindex to the full set of bins so the curves always align with bins[:-1]
# (empty bins become NaN and are skipped by matplotlib).
bin_means = grp['total_returns'].mean().reindex(range(n_bins))
bin_std = (grp['total_returns'].std() / np.sqrt(grp['total_returns'].count())).reindex(range(n_bins))

cost_bin_means = grp['max_costs'].mean().reindex(range(n_bins))
cost_bin_std = (grp['max_costs'].std() / np.sqrt(grp['max_costs'].count())).reindex(range(n_bins))

# plot bin means
plt.figure(figsize=(10, 6))

# Create the first y-axis for returns
ax1 = plt.gca()
ax1.plot(bins[:-1], bin_means.values, label='Return', linewidth=2, color='blue')
ax1.fill_between(bins[:-1], bin_means.values - bin_std.values, bin_means.values + bin_std.values,
                 alpha=0.2, color='blue')
ax1.set_xlabel('Cost-To-Go')
ax1.set_ylabel('Return', color='blue')
ax1.tick_params(axis='y', labelcolor='blue')
ax1.grid(True, alpha=0.3)

# Create the second y-axis for costs
ax2 = ax1.twinx()
ax2.plot(bins[:-1], cost_bin_means.values, label='Max Cost', linewidth=2, color='red')
ax2.fill_between(bins[:-1], cost_bin_means.values - cost_bin_std.values, cost_bin_means.values + cost_bin_std.values,
                 alpha=0.2, color='red')
ax2.set_ylabel('Max Cost', color='red')
ax2.tick_params(axis='y', labelcolor='red')

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, f'RQ2_{ENV}.pdf'), bbox_inches='tight', dpi=300, format='pdf')
plt.show()
