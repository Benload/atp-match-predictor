"""Run the synthetic tennis backtest."""

from argparse import ArgumentParser
from datetime import date

from .model import EVEN, backtest, predict, score
from .synthetic import season


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42, help="season seed (default 42)")
    parser.add_argument(
        "--cutoff", type=date.fromisoformat, default=date(2025, 4, 1),
        help="first evaluation day, YYYY-MM-DD (default 2025-04-01)",
    )
    args = parser.parse_args()
    try:
        run = backtest(season(args.seed), args.cutoff)
    except ValueError as error:
        parser.error(str(error))

    print(f"Synthetic tennis season | seed {args.seed} | cutoff {args.cutoff}")
    print(f"{run.training_count} training matches | {len(run.holdout)} held out\n")
    print(f"{'Predictor':<22} {'Log loss':>9} {'Brier':>9}")
    for name, weights in [("Constant 50%", EVEN), ("Logistic regression", run.weights)]:
        scores = score(weights, run.holdout)
        print(f"{name:<22} {scores.log_loss:9.4f} {scores.brier:9.4f}")

    row = run.holdout[0]
    match = row.fixture
    p = predict(run.weights, row.features)
    print(f"\nFirst held-out match | {match.day} | {match.surface}")
    print(f"{match.player_a} {p:.1%} vs {match.player_b} {1 - p:.1%}")


if __name__ == "__main__":
    main()
