"""Fit a symmetric logistic model and evaluate its probabilities."""

from dataclasses import dataclass
from datetime import date
from math import exp, log
from typing import Iterable, Sequence

from .history import Example, Features, Result, examples


Weights = tuple[float, ...]
EVEN = (0.0, 0.0, 0.0)


def predict(weights: Weights, features: Features) -> float:
    # No intercept: reversing A and B should complement the probability.
    z = sum(w * x for w, x in zip(weights, features, strict=True))
    small = exp(-abs(z))
    return 1 / (1 + small) if z >= 0 else small / (1 + small)


def fit(training: Sequence[Example]) -> Weights:
    if not training:
        raise ValueError("Need at least one training match.")
    weights = EVEN
    for _ in range(300):
        gradient = [0.0] * len(weights)
        for row in training:
            error = predict(weights, row.features) - row.a_won
            for i, value in enumerate(row.features):
                gradient[i] += error * value

        # Full-batch gradient descent with a unit step and L2 regularization.
        weights = tuple(
            w - (g / len(training) + 0.01 * w)
            for w, g in zip(weights, gradient, strict=True)
        )
    return weights


@dataclass(frozen=True)
class Scores:
    log_loss: float
    brier: float


def score(weights: Weights, rows: Sequence[Example]) -> Scores:
    if not rows:
        raise ValueError("Need at least one evaluation match.")
    loss = brier = 0.0
    for row in rows:
        p = predict(weights, row.features)
        loss -= log(max(1e-15, p if row.a_won else 1 - p))
        brier += (p - row.a_won) ** 2
    return Scores(loss / len(rows), brier / len(rows))


@dataclass(frozen=True)
class Backtest:
    weights: Weights
    training_count: int
    holdout: list[Example]


def backtest(results: Iterable[Result], cutoff: date) -> Backtest:
    training, holdout = [], []
    for row in examples(results):
        if row.fixture.day < cutoff:
            training.append(row)
        else:
            holdout.append(row)
    if not training or not holdout:
        raise ValueError("The cutoff must leave matches on both sides.")
    return Backtest(fit(training), len(training), holdout)
