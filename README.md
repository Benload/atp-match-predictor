# Tennis match predictor

Can a model estimate a player's win probability using only information available before match day? This small Python project follows a fictional tennis season one day at a time, builds player histories, and evaluates a logistic regression on the final month.

**All data is synthetic.** This is a standalone, reduced reimplementation of a modeling idea from a team course project. The code was written from scratch. The original code, data, trained weights, and results are excluded. The example contains no ATP records.

## Run locally

Use Python 3.11 or newer from the repository root. The demo uses only the standard library and runs offline.

```sh
python3 -m tennis_demo
python3 -m unittest discover -s tests -v
```

To change the fictional season and the first day of evaluation, run `python3 -m tennis_demo --seed 19 --cutoff 2025-03-15`.

## Example run

The default seed generates 24 fictional players and six matches per day from January 1 through April 30, 2025. The model trains on the first 90 days and predicts the remaining 30.

```text
Synthetic tennis season | seed 42 | cutoff 2025-04-01
540 training matches | 180 held out

Predictor               Log loss     Brier
Constant 50%              0.6931    0.2500
Logistic regression       0.6286    0.2187

First held-out match | 2025-04-01 | hard
P04 64.1% vs P06 35.9%
```

Lower scores are better. Log loss penalizes confident errors heavily. The Brier score is the mean squared difference between each predicted probability and the observed outcome. Both scores improve over the constant prediction in this simulated season.

## What the model sees

[The simulator](tennis_demo/synthetic.py) gives each player a hidden skill level, a preference for each surface, and fatigue that decays daily. The model has access to the fixture and past results. It estimates each player's form and workload from those records.

| Feature | Window before match day | Value per player |
| --- | --- | --- |
| Recent form | Last 10 matches on any surface | `(wins + 1) / (matches + 2)` |
| Surface form | All previous matches on today's surface | `(wins + 2) / (matches + 4)` |
| Workload | Previous 7 calendar days | Minutes played divided by 600 |

The added counts pull sparse win rates toward 50%. Workload is a proxy for fatigue, measured in units of ten hours.

[The model](tennis_demo/model.py) subtracts player B's features from player A's. It applies a logistic function to a weighted sum of those differences. Omitting the intercept makes player order irrelevant. Swapping the players turns a probability of `p` into `1 − p`. Training uses 300 full-batch gradient steps with L2 regularization.

## How the time split works

1. [Build features](tennis_demo/history.py) for every fixture on a date before recording any results from that date. A match's duration and winner become available the following day.
2. Fit the model once using matches strictly before the cutoff. Keep its weights fixed throughout evaluation.
3. Predict each new day using the updated player histories. An April 1 result can inform an April 2 prediction, even though neither match contributes to training.

[The tests](tests/) change outcomes and durations, shuffle records, and check the exact seven-day boundary. They also verify that a changed evaluation result leaves fitted weights untouched while updating later player histories.

The simulator deliberately makes past performance informative. A single synthetic season demonstrates the evaluation procedure and provides no estimate of predictive accuracy on professional matches.
