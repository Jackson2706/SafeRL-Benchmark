"""Consume the author-released Figure 1 table without applying a second transformation."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import pandas as pd

from saferl.analysis.adaptation import plot_adaptation
from saferl.engine.logger import write_json

REPOSITORY = "https://github.com/kmj1122/q-barrier"
REVISION = "622d9b9c6c7a0731f7ee44d6b72873eb38404930"
FIGURE_PATH = "data/figures/RQ1_aggregated_plot_values.csv"
FIGURE_SHA256 = "897ab5d420db43f4e7f4c962cebb85fdd16a1941e871b1fcef87cc8cb50140c1"


def published_figure(asset, output):
    path = Path(asset)
    if path.is_dir():
        path /= FIGURE_PATH
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != FIGURE_SHA256:
        raise ValueError(f"Figure 1 CSV checksum differs from the pinned release: {path}")
    frame = pd.read_csv(path)
    if set(frame["rq"]) != {"RQ1"} or set(frame["x_name"]) != {"episode_index"}:
        raise ValueError("The reference asset must contain RQ1 adaptation episode data")
    frame["source_metric"] = frame["metric"]
    frame["metric"] = frame["metric"].replace({"raw_cost": "cost"})
    output = plot_adaptation(frame, output, band_label="Published bands over evaluation tasks")
    write_json(
        output / "figure1_provenance.json",
        {
            "source": "published_reference",
            "paper": "https://arxiv.org/abs/2605.25267",
            "repository": REPOSITORY,
            "revision": REVISION,
            "asset_url": f"{REPOSITORY}/blob/{REVISION}/{FIGURE_PATH}",
            "sha256": digest,
            "uncertainty": "author-provided band half-width across evaluation tasks",
            "processing": "author scaling and smoothing preserved verbatim",
        },
    )
    return output


def download_published_figure(output):
    url = f"https://raw.githubusercontent.com/kmj1122/q-barrier/{REVISION}/{FIGURE_PATH}"
    with TemporaryDirectory(prefix="saferl-rq1-") as scratch:
        path = Path(scratch) / "RQ1.csv"
        with urlopen(url, timeout=30) as source:
            # The released table is small. Refuse unexpectedly large responses.
            payload = source.read(1024 * 1024 + 1)
        if len(payload) > 1024 * 1024:
            raise ValueError("Unexpectedly large reference table")
        path.write_bytes(payload)
        return published_figure(path, output)


def independent_figure(asset, output):
    from saferl.analysis.adaptation import seed_curves

    frame = pd.read_csv(asset)
    curves = seed_curves(frame)
    output = plot_adaptation(curves, output, band_label="Standard error across training seeds")
    write_json(
        output / "figure1_provenance.json",
        {
            "source": "independent",
            "sha256": hashlib.sha256(Path(asset).read_bytes()).hexdigest(),
            "protocol_hashes": json.loads(
                frame[["environment", "protocol_hash"]]
                .drop_duplicates()
                .set_index("environment")["protocol_hash"]
                .to_json()
            ),
            "uncertainty": "standard error across seed-level task averages",
        },
    )
    return output
