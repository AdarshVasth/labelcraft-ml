"""Compare uncertainty sampling and random sampling on synthetic inspection data."""

import argparse
import csv
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = ("edge_roughness_mm", "mass_error_g", "surface_score")
STRATEGIES = ("uncertainty", "random")


def make_samples(size, seed):
    """Return synthetic component readings and simulated inspection labels."""
    rng = np.random.default_rng(seed)
    features = rng.normal(size=(size, len(FEATURES)))
    roughness, mass_error, surface = features.T
    risk = 1.4 * roughness + 0.7 * mass_error - 1.1 * surface
    labels = (risk + rng.normal(0, 0.65, size) > 0.55).astype(int)
    features = features * [0.06, 0.18, 9] + [0.35, 0.0, 60]
    return features, labels


def choose_batch(model, features, available, size, strategy, rng):
    if strategy == "random":
        return rng.choice(available, size=size, replace=False)
    probabilities = model.predict_proba(features[available])[:, 1]
    order = np.argsort(np.abs(probabilities - 0.5), kind="stable")
    return available[order[:size]]


def run_trial(seed, budget, batch_size):
    """Evaluate both strategies on the same holdout and starter labels."""
    if not 4 <= budget <= 400:
        raise ValueError("Budget must be between 4 and 400 labels.")
    if batch_size < 1:
        raise ValueError("Batch size must be positive.")
    if seed < 0:
        raise ValueError("Seed must be nonnegative.")

    pool_x, pool_y = make_samples(600, seed)
    test_x, test_y = make_samples(240, seed + 100_000)
    # A small, class-balanced starter set simulates known examples from each class.
    rng = np.random.default_rng(seed)
    starter = np.concatenate([
        rng.choice(np.flatnonzero(pool_y == label), size=2, replace=False)
        for label in (0, 1)
    ])
    available = np.setdiff1d(np.arange(len(pool_y)), starter)

    results = []
    for strategy in STRATEGIES:
        rng = np.random.default_rng(seed)
        selected = starter.copy()
        remaining = available.copy()
        while True:
            model = make_pipeline(StandardScaler(), LogisticRegression())
            model.fit(pool_x[selected], pool_y[selected])
            score = balanced_accuracy_score(test_y, model.predict(test_x))
            results.append((strategy, len(selected), score))
            if len(selected) == budget:
                break

            size = min(batch_size, budget - len(selected))
            batch = choose_batch(model, pool_x, remaining, size, strategy, rng)
            selected = np.concatenate((selected, batch))
            remaining = remaining[~np.isin(remaining, batch)]
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget", type=int, default=64, help="Total labels per strategy")
    parser.add_argument("--batch-size", type=int, default=10)
    parser.add_argument("--trials", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--csv", type=Path, help="Write per-trial results to a new CSV file")
    args = parser.parse_args(argv)
    if not 1 <= args.trials <= 100:
        parser.error("Trials must be between 1 and 100.")

    try:
        rows = [
            (seed, strategy, labels, score)
            for seed in range(args.seed, args.seed + args.trials)
            for strategy, labels, score in run_trial(seed, args.budget, args.batch_size)
        ]
        if args.csv:
            with args.csv.open("x", encoding="utf-8", newline="") as output:
                writer = csv.writer(output)
                writer.writerow(("seed", "strategy", "labels", "balanced_accuracy"))
                writer.writerows(rows)
    except (ValueError, OSError) as error:
        parser.error(str(error))

    scores = {}
    for _, strategy, labels, score in rows:
        scores.setdefault((labels, strategy), []).append(score)

    print(f"Mean held-out balanced accuracy across {args.trials} synthetic trial(s)")
    print(f"{'Labels':>6}  {'Uncertainty':>11}  {'Random':>8}  {'Gap (pp)':>9}")
    for labels in sorted({row[2] for row in rows}):
        uncertainty = np.mean(scores[labels, "uncertainty"])
        random = np.mean(scores[labels, "random"])
        gap = 100 * (uncertainty - random)
        print(f"{labels:>6}  {uncertainty:>11.1%}  {random:>8.1%}  {gap:>+9.1f}")


if __name__ == "__main__":
    main()
