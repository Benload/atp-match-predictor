"""Generate a small, reproducible season with entirely fictional players."""

from datetime import date, timedelta
from math import exp
from random import Random
from typing import Iterator

from .history import Fixture, Result


def season(seed: int = 42) -> Iterator[Result]:
    rng = Random(seed)
    players = [f"P{i:02}" for i in range(1, 25)]
    surfaces = ("hard", "clay", "grass")
    ability = {player: rng.gauss(0, 0.8) for player in players}
    affinity = {
        (player, court): rng.gauss(0, 0.6)
        for player in players
        for court in surfaces
    }
    # The simulator knows hidden skill and recovery. The model sees only results.
    fatigue = dict.fromkeys(players, 0.0)
    for offset in range(120):
        day = date(2025, 1, 1) + timedelta(days=offset)
        surface = surfaces[(offset // 7) % len(surfaces)]
        for player in players:
            fatigue[player] *= 0.65

        def strength(player: str) -> float:
            return ability[player] + affinity[player, surface] - fatigue[player]

        draw = rng.sample(players, 12)
        for a, b in zip(draw[::2], draw[1::2], strict=True):
            probability = 1 / (1 + exp(strength(b) - strength(a)))
            a_won = rng.random() < probability
            minutes = rng.randint(55, 195)
            fatigue[a] += minutes / 300
            fatigue[b] += minutes / 300
            yield Result(Fixture(day, a, b, surface), a_won, minutes)
