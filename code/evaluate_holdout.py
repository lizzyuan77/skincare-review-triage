"""Evaluate the saved Group 9 holdout predictions without fitting a model.

From the repository root, run ``python evaluate_holdout.py``. The script reads
the stage 4 predictions and writes CSVs to ``output/evaluation/``. Rates in the
CSV files are proportions (0.679 means 67.9%).
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score


CAPACITIES = (5, 10, 15, 20, 25, 30)
COLUMNS = ["product_id", "product_name", "rating", "neg", "p_hat", "dict_count"]


def score_at_capacity(labels, ranking, capacity):
    slots = round(len(labels) * capacity / 100)
    caught = int(labels[ranking[:slots]].sum())
    return {
        "capacity_pct": capacity,
        "reviews_selected": slots,
        "negative_caught": caught,
        "negative_missed": int(labels.sum()) - caught,
        "selected_rated_3_to_5": slots - caught,
        "recall": caught / labels.sum(),
        "precision": caught / slots if slots else float("nan"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--predictions", type=Path,
        default=Path("output/04_verify_model/test_predictions.csv"),
        help="Stage 4 predictions CSV. Defaults to the file in the project repository.",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("output/evaluation"))
    args = parser.parse_args()

    reviews = pd.read_csv(args.predictions, usecols=COLUMNS, dtype={"product_id": str})
    if reviews.isna().any().any():
        parser.error("The evaluation columns contain missing values.")
    if not reviews.rating.isin(range(1, 6)).all() or not reviews.neg.eq(reviews.rating.le(2)).all():
        parser.error("Ratings must be 1–5, with neg equal to 1 only for ratings of 1 or 2.")
    if reviews.neg.nunique() != 2 or not reviews.p_hat.between(0, 1).all():
        parser.error("The predictions need both outcome classes and probabilities from 0 to 1.")

    labels = reviews.neg.to_numpy(dtype=int)
    probabilities = reviews.p_hat.to_numpy()
    # Preserve stage 4's dictionary tie-break. The seed is applied in CSV row order.
    dictionary = reviews.dict_count.to_numpy() + np.random.default_rng(0).random(len(reviews)) * 0.01
    model_ranking = np.argsort(-probabilities, kind="stable")
    dictionary_ranking = np.argsort(-dictionary, kind="stable")

    metrics = pd.DataFrame([
        {
            "method": "TF-IDF logistic regression",
            "roc_auc": roc_auc_score(labels, probabilities),
            "average_precision": average_precision_score(labels, probabilities),
            "log_loss": log_loss(labels, probabilities),
            "brier_score": brier_score_loss(labels, probabilities),
            "mean_predicted_rate": probabilities.mean(),
            "observed_negative_rate": labels.mean(),
        },
        {
            "method": "Negative-word dictionary",
            "roc_auc": roc_auc_score(labels, dictionary),
            "average_precision": average_precision_score(labels, dictionary),
            "observed_negative_rate": labels.mean(),
        },
    ])
    capacities = pd.DataFrame([
        {"method": method, **score_at_capacity(labels, ranking, capacity)}
        for capacity in CAPACITIES
        for method, ranking in (
            ("TF-IDF logistic regression", model_ranking),
            ("Negative-word dictionary", dictionary_ranking),
        )
    ])

    # Use the same selection for all 10% summaries.
    reviews["selected"] = False
    reviews.loc[model_ranking[:round(len(reviews) / 10)], "selected"] = True
    reviews["negative_caught"] = reviews.neg.eq(1) & reviews.selected
    reviews["negative_missed"] = reviews.neg.eq(1) & ~reviews.selected
    by_rating = reviews.groupby("rating").agg(
        reviews=("neg", "size"),
        selected=("selected", "sum"),
        negative_missed=("negative_missed", "sum"),
    )
    by_rating["selection_rate"] = by_rating.selected / by_rating.reviews

    by_product = reviews.groupby(["product_id", "product_name"]).agg(
        reviews=("neg", "size"),
        negatives=("neg", "sum"),
        selected=("selected", "sum"),
        negative_caught=("negative_caught", "sum"),
        negative_missed=("negative_missed", "sum"),
        mean_predicted_rate=("p_hat", "mean"),
        observed_negative_rate=("neg", "mean"),
    ).sort_values("negative_missed", ascending=False)
    by_product["recall"] = by_product.negative_caught / by_product.negatives.replace(0, np.nan)

    # Decile 10 contains the highest scores. Predicted and observed rates use the same rows.
    reviews["risk_decile"] = pd.qcut(reviews.p_hat.rank(method="first"), 10, labels=False) + 1
    calibration = reviews.groupby("risk_decile").agg(
        reviews=("neg", "size"),
        mean_predicted_rate=("p_hat", "mean"),
        observed_negative_rate=("neg", "mean"),
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(args.output_dir / "metrics.csv", index=False, float_format="%.6f")
    capacities.to_csv(args.output_dir / "capacity.csv", index=False, float_format="%.6f")
    by_rating.to_csv(args.output_dir / "errors_by_rating.csv", float_format="%.6f")
    by_product.to_csv(args.output_dir / "errors_by_product.csv", float_format="%.6f")
    calibration.to_csv(args.output_dir / "calibration.csv", float_format="%.6f")

    print(f"Evaluated {len(reviews):,} reviews across {reviews.product_id.nunique()} products.")
    columns = ["method", "reviews_selected", "negative_caught", "recall", "precision"]
    print(capacities.loc[capacities.capacity_pct.eq(10), columns].to_string(index=False))
    print(f"Wrote five evaluation tables to {args.output_dir}.")


if __name__ == "__main__":
    main()
