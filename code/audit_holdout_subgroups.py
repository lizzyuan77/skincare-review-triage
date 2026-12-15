"""Audit the held-out model at the 10% reply limit and plot subgroup results."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, PercentFormatter
import numpy as np
import pandas as pd


REVIEW_KEY = ["product_id", "text"]
METRICS = ["recall", "selected_rated_3_to_5_rate", "calibration_gap"]
FLAG_THRESHOLD = 0.05


def load_holdout(predictions_path, clean_path):
    predictions = pd.read_csv(
        predictions_path,
        usecols=REVIEW_KEY + ["neg", "p_hat", "answered_at_10pct"],
        dtype={"product_id": str},
    )
    clean = pd.read_parquet(
        clean_path,
        columns=REVIEW_KEY + ["final_test", "cat1", "mentions_skin_type", "free_sample", "neg"],
        filters=[("final_test", "=", 1)],
    ).drop(columns="final_test")
    reviews = predictions.merge(clean, on=REVIEW_KEY, validate="one_to_one", suffixes=("", "_clean"))
    if len(reviews) != len(predictions) or len(reviews) != len(clean):
        raise ValueError("The predictions must match every held-out review in the cleaned data.")
    if reviews.isna().any().any() or not reviews.neg.eq(reviews.neg_clean).all():
        raise ValueError("The audit requires complete fields and matching outcome labels.")
    if not reviews.p_hat.between(0, 1).all() or not reviews.neg.isin([0, 1]).all():
        raise ValueError("Expected probabilities from 0 to 1 and binary outcome labels.")
    if not reviews[["mentions_skin_type", "free_sample"]].isin([0, 1]).all().all():
        raise ValueError("Expected 0/1 values for the two mention flags.")
    reviews = reviews.sort_values("p_hat", ascending=False, kind="stable", ignore_index=True)
    selected = np.arange(len(reviews)) < round(len(reviews) / 10)
    if not np.array_equal(reviews.answered_at_10pct.to_numpy(), selected):
        raise ValueError("The saved reply decisions do not match the top 10% ranking.")
    return reviews


def audit_groups(reviews):
    category = [("Product category", name, reviews.cat1.eq(name)) for name in sorted(reviews.cat1.unique())]
    return category + [
        ("Skin-type mention", "No skin-type mention", reviews.mentions_skin_type.eq(0)),
        ("Skin-type mention", "Skin-type mention", reviews.mentions_skin_type.eq(1)),
        ("Free-sample mention", "No free-sample mention", reviews.free_sample.eq(0)),
        ("Free-sample mention", "Free-sample mention", reviews.free_sample.eq(1)),
    ]


def divide(numerator, denominator):
    return np.divide(numerator, denominator, out=np.full(len(denominator), np.nan), where=denominator != 0)


def summarize(group_masks, labels, scores, review_counts, reply_counts):
    reviews = group_masks @ review_counts
    negatives = group_masks @ (review_counts * labels)
    selected = group_masks @ reply_counts
    caught = group_masks @ (reply_counts * labels)
    observed = divide(negatives, reviews)
    predicted = divide(np.einsum("ij,j->i", group_masks, review_counts * scores), reviews)
    return {
        "reviews": reviews,
        "negatives": negatives,
        "selected": selected,
        "negative_caught": caught,
        "negative_missed": negatives - caught,
        "selected_rated_3_to_5": selected - caught,
        "recall": divide(caught, negatives),
        "precision": divide(caught, selected),
        "selected_rated_3_to_5_rate": divide(selected - caught, selected),
        "mean_predicted_rate": predicted,
        "observed_negative_rate": observed,
        "calibration_gap": predicted - observed,
    }


def bootstrap(group_masks, labels, scores, product_codes, product_count, draws, seed):
    rng = np.random.default_rng(seed)
    samples = {metric: np.empty((draws, len(group_masks))) for metric in METRICS}
    review_positions = np.arange(len(labels))
    for i in range(draws):
        product_draw = rng.integers(product_count, size=product_count)
        product_copies = np.bincount(product_draw, minlength=product_count)
        review_counts = product_copies[product_codes]
        # Review positions are already in descending risk order. Apply the same
        # reply rule to the resample, including copies from resampled products.
        slots = round(int(review_counts.sum()) / 10)
        selected = np.repeat(review_positions, review_counts)[:slots]
        reply_counts = np.bincount(selected, minlength=len(labels))
        summary = summarize(group_masks, labels, scores, review_counts, reply_counts)
        for metric in METRICS:
            samples[metric][i] = summary[metric]
    return samples


def interval(samples):
    valid = samples[np.isfinite(samples)]
    if len(valid) == 0:
        return float("nan"), float("nan"), 0
    low, high = np.quantile(valid, [0.025, 0.975])
    return low, high, len(valid)


def excludes_zero(low, high):
    return bool(low > 0 or high < 0)


def compare_groups(summary, samples, product_counts):
    reference_names = {
        "Product category": "Skincare",
        "Skin-type mention": "No skin-type mention",
        "Free-sample mention": "No free-sample mention",
    }
    rows = []
    for index, row in summary.iterrows():
        reference_name = reference_names[row.dimension]
        reference = summary.index[(summary.dimension == row.dimension) & (summary.group == reference_name)]
        if len(reference) == 0 or row.group == reference_name:
            continue
        ref = reference[0]
        for metric in METRICS:
            gap = row[metric] - summary.loc[ref, metric]
            low, high, valid = interval(samples[metric][:, index] - samples[metric][:, ref])
            rows.append({
                "dimension": row.dimension, "group": row.group, "reference": reference_name, "metric": metric,
                "group_products": product_counts[index], "reference_products": product_counts[ref],
                "group_rate": row[metric], "reference_rate": summary.loc[ref, metric], "gap": gap,
                "ci_low": low, "ci_high": high, "valid_bootstrap_draws": valid,
                "gap_over_5pp": bool(abs(gap) > FLAG_THRESHOLD),
                "ci_excludes_zero": excludes_zero(low, high),
            })
    return pd.DataFrame(rows)


def plot_audit(summary, path):
    fig, axes = plt.subplots(1, 3, figsize=(13.4, 5.3), sharey=True, layout="constrained")
    labels = [f"{row.group}  (n={row.reviews:,})" for row in summary.itertuples()]
    y = np.arange(len(labels))
    titles = ["Recall of negative reviews", "Selected reviews rated 3–5 stars", "Predicted minus observed risk"]
    colors = {"Product category": "#184d7b", "Skin-type mention": "#187067", "Free-sample mention": "#a6491d"}
    for axis, metric, title in zip(axes, METRICS, titles):
        for i, row in summary.iterrows():
            color = colors[row.dimension]
            axis.hlines(y[i], row[f"{metric}_ci_low"], row[f"{metric}_ci_high"], color=color, alpha=0.6, lw=2)
            axis.scatter(row[metric], y[i], color=color, s=38, zorder=3)
        axis.set_title(title, fontsize=12, fontweight="bold")
        axis.grid(axis="x", color="#e0e6ec")
        axis.spines[["top", "right"]].set_visible(False)
        if metric == "calibration_gap":
            axis.axvline(0, color="#545d6a", linestyle="--", linewidth=1)
            axis.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value * 100:g} pp"))
            axis.set_xlabel("Percentage-point gap")
        else:
            axis.xaxis.set_major_formatter(PercentFormatter(1))
            axis.set_xticks(np.linspace(0, 1, 6))
            axis.set(xlim=(-0.025, 1.025), xlabel="Share")
    axes[0].set_yticks(y, labels=labels)
    axes[0].invert_yaxis()
    fig.suptitle("Holdout subgroup audit at the 10% reply limit", fontsize=16, fontweight="bold")
    fig.supxlabel("Dots show observed estimates. Lines show 95% product-bootstrap intervals.", fontsize=10)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, default=Path("output/04_verify_model/test_predictions.csv"))
    parser.add_argument("--clean-data", type=Path, default=Path("data/clean/reviews_clean.parquet"))
    parser.add_argument("--output-dir", type=Path, default=Path("output/evaluation"))
    parser.add_argument("--bootstrap-draws", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    if args.bootstrap_draws < 1:
        parser.error("--bootstrap-draws must be positive.")

    reviews = load_holdout(args.predictions, args.clean_data)
    groups = audit_groups(reviews)
    masks = np.array([mask.to_numpy(dtype=int) for _, _, mask in groups])
    labels = reviews.neg.to_numpy(dtype=int)
    scores = reviews.p_hat.to_numpy()
    product_codes, products = pd.factorize(reviews.product_id)
    product_counts = [len(np.unique(product_codes[mask.astype(bool)])) for mask in masks]
    point = summarize(masks, labels, scores, np.ones(len(reviews), dtype=int), reviews.answered_at_10pct.to_numpy(dtype=int))
    samples = bootstrap(masks, labels, scores, product_codes, len(products), args.bootstrap_draws, args.seed)

    summary = pd.DataFrame({
        "dimension": [dimension for dimension, _, _ in groups],
        "group": [name for _, name, _ in groups],
        "products": product_counts,
        **point,
    })
    for metric in METRICS:
        bounds = [interval(samples[metric][:, i]) for i in range(len(summary))]
        for j, suffix in enumerate(["ci_low", "ci_high", "valid_bootstrap_draws"]):
            summary[f"{metric}_{suffix}"] = [row[j] for row in bounds]
    summary["calibration_gap_over_5pp"] = summary.calibration_gap.abs().gt(FLAG_THRESHOLD)
    summary["calibration_ci_excludes_zero"] = summary.calibration_gap_ci_low.gt(0) | summary.calibration_gap_ci_high.lt(0)
    contrasts = compare_groups(summary, samples, product_counts)

    figures = args.output_dir / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.output_dir / "subgroup_audit.csv", index=False, float_format="%.6f")
    contrasts.to_csv(args.output_dir / "subgroup_gaps.csv", index=False, float_format="%.6f")
    plot_audit(summary, figures / "subgroup_audit.png")
    print(f"Audited {len(reviews):,} reviews across {len(products)} products using {args.bootstrap_draws:,} bootstrap draws.")


if __name__ == "__main__":
    main()
