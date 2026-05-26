"""Field methods: synthetic traverse + NPWGD sample locations."""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from usgs_npwgd.duckdb_io import require_db
from usgs_npwgd.reporting import export_metrics, log_dataframe
from usgs_npwgd.spatial_analytics import run_variogram_exports
from usgs_npwgd.runner import npwgd_fetch
from usgs_npwgd.project_config import ProjectConfig, load_config

logger = logging.getLogger(__name__)


def load_traverse(cfg: ProjectConfig) -> pd.DataFrame:
    return pd.read_csv(cfg.data_path("traverse"))


def traverse_length(df: pd.DataFrame) -> float:
    coords = df[["easting", "northing"]].to_numpy()
    return float(np.sum(np.linalg.norm(np.diff(coords, axis=0), axis=1)))


def strike_dip_stats(sd: pd.DataFrame) -> dict[str, float]:
    return {"mean_strike": float(sd["strike"].mean()), "mean_dip": float(sd["dip"].mean()), "n": float(len(sd))}


def plot_traverse(
    tr: pd.DataFrame,
    sites: pd.DataFrame,
    cfg: ProjectConfig,
    out_path: Path,
) -> Path:
    n = int(cfg.param("site_sample_n", 40))
    scale = float(cfg.param("coord_scale", 1000))
    sample = sites.sample(n=min(n, len(sites)), random_state=int(cfg.param("random_state", 42)))
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(tr["easting"], tr["northing"], "o-", color="saddlebrown", label="Teaching traverse")
    ax.scatter(sample["LONGITUDE"] * scale, sample["LATITUDE"] * scale, s=12, alpha=0.5, label="NPWGD sites")
    ax.set_title("Field traverse + produced-water sample cloud")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return out_path


def main() -> None:
    cfg = load_config(Path(__file__))
    cfg.configure_logging()
    require_db()
    logger.info("=== %s ===", cfg.run.get("title", "Geologic Field Methods"))

    tr = load_traverse(cfg)
    sd = pd.read_csv(cfg.data_path("strike_dip"))
    sites = npwgd_fetch(cfg)
    stats = strike_dip_stats(sd)
    scale = float(cfg.param("coord_scale", 1000))

    tr_coords = tr[["easting", "northing"]].to_numpy()
    site_xy = np.column_stack([sites["LONGITUDE"] * scale, sites["LATITUDE"] * scale])
    dists = np.min(
        np.linalg.norm(site_xy[:, None, :] - tr_coords[None, :, :], axis=2),
        axis=1,
    )
    logger.info(
        "Spatial analytics: traverse=%.0f m | NPWGD sites within 500 m (scaled): %d | median distance=%.0f m",
        traverse_length(tr),
        int((dists < 500).sum()),
        float(np.median(dists)),
    )
    logger.info("Mean strike/dip: %.0f° / %.1f° (%d beds)", stats["mean_strike"], stats["mean_dip"], stats["n"])
    log_dataframe("Units along traverse", tr[["point_id", "unit"]])
    log_dataframe("NPWGD sites by state", sites.groupby("STATE").size().reset_index(name="n"))
    export_metrics(
        {
            "traverse_length_m": traverse_length(tr),
            "sites_within_500m": int((dists < 500).sum()),
            "median_site_distance_m": float(np.median(dists)),
        },
        cfg.data_dir / "field_spatial_analytics.csv",
    )
    if "TDS" in sites.columns:
        run_variogram_exports(sites, cfg, label="Mid-Atlantic TDS")
    plot_traverse(tr, sites, cfg, cfg.output_path("traverse_map"))
    logger.info("Map saved to %s", cfg.output_path("traverse_map"))


if __name__ == "__main__":
    main()
