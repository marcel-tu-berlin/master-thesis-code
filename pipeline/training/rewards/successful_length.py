"""The length cost of E2, charged on successful episodes only.

The component returns negative costs; the composer adds the independently
weighted task reward. The cost follows Arora and Zanette (2025), with an explicit
one-token floor on the standard deviation:

    cost_i = sigmoid((length_i - mean) / max(sd, 1))

mean and population sd are taken over the successful rollouts of the same prompt
group. A failed rollout costs 0. A single successful rollout, or several of equal
length, cost 0.5 each.
"""

import math
import statistics

from domains.env_base import CORRECT_REWARD_THRESHOLD
from training.rewards.compose import _group_indices
from training.rewards.utils import model_token_count


def successful_length_costs(
    lengths: list[int], correct: list[bool], group_size: int
) -> list[float]:
    if len(lengths) != len(correct):
        raise ValueError("Aligned correctness and lengths required")
    if any(type(n) is not int or n < 0 for n in lengths):
        raise ValueError("Lengths must be nonnegative integer token counts")
    groups = _group_indices(len(lengths), group_size)
    costs = [0.0] * len(lengths)
    for group in groups:
        successful = [i for i in group if correct[i]]
        if not successful:
            continue
        values = [lengths[i] for i in successful]
        mean = statistics.mean(values)
        scale = max(statistics.pstdev(values), 1.0)
        for i in successful:
            z = (lengths[i] - mean) / scale
            # Stable sigmoid, including deliberately extreme test fixtures.
            exp = math.exp(-abs(z))
            costs[i] = 1 / (1 + exp) if z >= 0 else exp / (1 + exp)
    return costs


class SuccessfulLengthPenalty:
    def __init__(self, tokenizer, num_generations: int):
        self.tokenizer = tokenizer
        self.num_generations = num_generations

    def __call__(self, prompts, completions, **kwargs) -> list[float]:
        environments = kwargs.get("environments")
        if environments is None or len(environments) != len(completions):
            raise ValueError("SuccessfulLengthPenalty requires aligned environments")
        lengths = [model_token_count(c, self.tokenizer) for c in completions]
        correct = [float(e.reward) >= CORRECT_REWARD_THRESHOLD for e in environments]
        return [
            -c for c in successful_length_costs(lengths, correct, self.num_generations)
        ]
