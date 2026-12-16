"""Build pre-match features in calendar order."""

from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from datetime import date, timedelta
from itertools import groupby
from typing import Iterable, Iterator, NamedTuple


@dataclass(frozen=True, order=True)
class Fixture:
    day: date
    player_a: str
    player_b: str
    surface: str


@dataclass(frozen=True)
class Result:
    fixture: Fixture
    a_won: bool
    minutes: int


class Features(NamedTuple):
    form: float
    surface_form: float
    workload: float


@dataclass(frozen=True)
class Example:
    fixture: Fixture
    features: Features
    a_won: bool


@dataclass
class PlayerHistory:
    recent: deque[bool] = field(default_factory=lambda: deque(maxlen=10))
    matches: Counter[str] = field(default_factory=Counter)
    wins: Counter[str] = field(default_factory=Counter)
    sessions: deque[tuple[date, int]] = field(default_factory=deque)

    def record(self, fixture: Fixture, won: bool, minutes: int) -> None:
        self.recent.append(won)
        self.matches[fixture.surface] += 1
        self.wins[fixture.surface] += int(won)
        self.sessions.append((fixture.day, minutes))

    def snapshot(self, fixture: Fixture) -> Features:
        start = fixture.day - timedelta(days=7)
        while self.sessions and self.sessions[0][0] < start:
            self.sessions.popleft()
        surface = fixture.surface
        return Features(
            form=(sum(self.recent) + 1) / (len(self.recent) + 2),
            surface_form=(self.wins[surface] + 2) / (self.matches[surface] + 4),
            workload=sum(minutes for _, minutes in self.sessions) / 600,
        )


def examples(results: Iterable[Result]) -> Iterator[Example]:
    history = defaultdict(PlayerHistory)
    ordered = sorted(results, key=lambda result: result.fixture)
    for _, group in groupby(ordered, key=lambda result: result.fixture.day):
        today = list(group)
        # Only the date is known, so no match can use a result from the same day.
        for result in today:
            fixture = result.fixture
            a = history[fixture.player_a].snapshot(fixture)
            b = history[fixture.player_b].snapshot(fixture)
            features = Features(*(x - y for x, y in zip(a, b, strict=True)))
            yield Example(fixture, features, result.a_won)

        for result in today:
            fixture = result.fixture
            history[fixture.player_a].record(fixture, result.a_won, result.minutes)
            history[fixture.player_b].record(fixture, not result.a_won, result.minutes)
