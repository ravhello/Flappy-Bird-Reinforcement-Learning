"""First-visit Monte Carlo control and accumulating-trace SARSA."""

from __future__ import annotations

from collections import defaultdict
import math
import random


State = tuple[int, int, int]
StateAction = tuple[State, int]

DISCOUNT = 0.99
INITIAL_Q = 15.0
TRACE_CUTOFF = 0.01


def exploration_rate(progress: float) -> float:
    if progress < 0.1:
        return 0.5
    if progress < 0.3:
        return 0.3
    return max(0.001, 0.2 * math.exp(-3.0 * progress))


def learning_rate(progress: float) -> float:
    return max(0.01, 0.1 * (1.0 - progress))


def trace_decay(progress: float) -> float:
    return 0.9 - 0.4 * progress


class TabularPolicy:
    def __init__(self, seed: int) -> None:
        self.values: dict[StateAction, float] = {}
        self.rng = random.Random(seed)

    def value(self, pair: StateAction) -> float:
        return self.values.get(pair, INITIAL_Q)

    def action(self, state: State, epsilon: float = 0.0) -> int:
        if epsilon and self.rng.random() < epsilon:
            return self.rng.randrange(2)
        return int(self.value((state, 1)) > self.value((state, 0)))


class MonteCarlo(TabularPolicy):
    def __init__(self, seed: int) -> None:
        super().__init__(seed)
        self.visits: dict[StateAction, int] = defaultdict(int)

    def update_episode(self, samples: list[tuple[StateAction, float]]) -> None:
        returns = [0.0] * len(samples)
        discounted_return = 0.0
        for index in range(len(samples) - 1, -1, -1):
            discounted_return = samples[index][1] + DISCOUNT * discounted_return
            returns[index] = discounted_return

        seen = set()
        for (pair, _), full_return in zip(samples, returns):
            if pair in seen:
                continue
            seen.add(pair)
            self.visits[pair] += 1
            old = self.value(pair)
            self.values[pair] = old + (full_return - old) / self.visits[pair]


class SarsaLambda(TabularPolicy):
    def __init__(self, seed: int) -> None:
        super().__init__(seed)
        self.traces: dict[StateAction, float] = {}

    def reset_episode(self) -> None:
        self.traces.clear()

    def update(
        self,
        pair: StateAction,
        reward: float,
        next_pair: StateAction | None,
        *,
        alpha: float,
        lambda_: float,
    ) -> None:
        target = reward
        if next_pair is not None:
            target += DISCOUNT * self.value(next_pair)
        delta = alpha * (target - self.value(pair))
        self.traces[pair] = self.traces.get(pair, 0.0) + 1.0
        decay = DISCOUNT * lambda_
        drop = []
        for active_pair, trace in self.traces.items():
            self.values[active_pair] = self.value(active_pair) + delta * trace
            next_trace = trace * decay
            if next_trace < TRACE_CUTOFF:
                drop.append(active_pair)
            else:
                self.traces[active_pair] = next_trace
        for active_pair in drop:
            del self.traces[active_pair]
