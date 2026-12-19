"""Analyze distributions, correlations, and synthetic data quality."""

from __future__ import annotations

import matplotlib
from augmentation.curves import augment
from run import (
    HERE,
    ROOT,
    StandardScaler,
    dump,
    feature_matrix,
    groups,
    np,
    pl,
)
from scipy.stats import wasserstein_distance
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupShuffleSplit

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main() -> None:
    """Analyze the training distribution and augmentation quality."""
    out = HERE / "reports/data"
    out.mkdir(parents=True, exist_ok=True)
    frame = pl.read_parquet(ROOT / "data/fragments/train.parquet")
    x, _ = feature_matrix(frame)
    cells, source, chem = groups(frame)
    y = frame["soh"].to_numpy()
    summary = pl.DataFrame({"cell": cells, "chemistry": chem, "source": source, "soh": y})
    summary.group_by("chemistry", "source").agg(
        pl.len().alias("windows"),
        pl.col("cell").n_unique().alias("cells"),
        pl.col("soh").min().alias("min_soh"),
        pl.col("soh").median().alias("median_soh"),
        (pl.col("soh") < 0.9).sum().alias("aged_windows"),
    ).write_csv(out / "distribution.csv")
    summary.group_by("cell", "chemistry", "source").agg(
        pl.len().alias("windows"), pl.col("soh").median().alias("median_soh")
    ).write_csv(out / "cells.csv")
    fig, ax = plt.subplots(figsize=(8, 4))
    for c in np.unique(chem):
        ax.hist(y[chem == c], bins=np.linspace(0.5, 1.1, 31), alpha=0.5, label=c)
    ax.set(xlabel="SOH", ylabel="Windows", yscale="log")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "soh.png", dpi=150)
    plt.close(fig)
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = np.corrcoef(x, rowvar=False)
    np.savetxt(out / "feature_correlation.csv", corr, delimiter=",")
    aug = augment(frame, 1000, 42)
    xs, _ = feature_matrix(aug.frame)
    scaler = StandardScaler().fit(x)
    xr = scaler.transform(x)
    zs = scaler.transform(xs)
    pca = PCA(n_components=2).fit(xr)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    a, b = pca.transform(xr), pca.transform(zs)
    axes[0].scatter(a[:, 0], a[:, 1], s=5, alpha=0.3, label="real")
    axes[0].scatter(b[:, 0], b[:, 1], s=5, alpha=0.3, label="augmented")
    axes[0].legend()
    parent = aug.frame["parent_fragment_id"][0]
    orig = frame.filter(pl.col("fragment_id") == parent)["q_norm"][0]
    axes[1].plot(orig, label="real")
    axes[1].plot(aug.frame["q_norm"][0], label="augmented")
    axes[1].legend()
    axes[1].set(xlabel="Voltage grid index", ylabel="Q / Q0")
    fig.tight_layout()
    fig.savefig(out / "synthetic_pca_curves.png", dpi=150)
    plt.close(fig)
    features = np.vstack([xr, zs])
    labels = np.r_[np.zeros(len(xr)), np.ones(len(zs))]
    parent_cells = np.r_[cells, aug.parents]
    tr, te = next(
        GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=42).split(
            features, labels, parent_cells
        )
    )
    model = LogisticRegression(max_iter=1000).fit(features[tr], labels[tr])
    dump(
        out / "synthetic_quality.json",
        {
            "standardized_wasserstein": [
                float(wasserstein_distance(xr[:, i], zs[:, i])) for i in range(x.shape[1])
            ],
            "group_discriminator_auc": float(
                roc_auc_score(labels[te], model.predict_proba(features[te])[:, 1])
            ),
        },
    )
    aug.frame.select(
        "fragment_id", "parent_cell_id", "parent_fragment_id", "generator", "soh"
    ).write_parquet(out / "augmentation_provenance.parquet")


if __name__ == "__main__":
    main()
