from collections.abc import Callable


def _group_indices(n: int, group_size: int) -> list[list[int]]:
    """Positional prompt-groups of a batch.

    TRL groups advantages positionally - rewards.view(-1, num_generations)
    (grpo_trainer.py) - so the length cost and the placebo must cut the same
    consecutive blocks. Grouping by equal prompt text would merge neighbouring
    groups whose prompts happen to be identical.
    """
    if group_size <= 0:
        raise ValueError(f"group_size must be positive, got {group_size}")
    if n % group_size:
        raise ValueError(
            f"{n} completions do not divide into groups of {group_size}; "
            f"num_generations is out of sync with the trainer"
        )
    return [list(range(i, i + group_size)) for i in range(0, n, group_size)]


class NaiveSumComposer:
    """Plain weighted sum of the reward components.

    With `scale_rewards: none`, TRL then only centres the sum within each prompt
    group, so a component's weight stays its dose.
    """

    def __init__(self, components: list[tuple[Callable, float]]) -> None:
        self.components = components
        self.__name__ = "naive_sum_composer"
        # Per-step diagnostics, drained by a TrainerCallback. Purely
        # observational - never read back into the composed reward.
        self._step_metrics: list[dict] = []

    def __call__(self, prompts, completions, **kwargs) -> list[float]:
        n = len(completions)
        total = [0.0] * n

        call_metrics: dict[str, float] = {}
        for fn, weight in self.components:
            raw = fn(prompts, completions, **kwargs)
            for i in range(n):
                total[i] += weight * raw[i]
            if n:
                mean = sum(raw) / n
                var = sum((x - mean) ** 2 for x in raw) / n
                name = type(fn).__name__
                call_metrics[f"reward/{name}/raw_mean"] = float(mean)
                call_metrics[f"reward/{name}/raw_std"] = float(var**0.5)
                call_metrics[f"reward/{name}/contrib_l1"] = float(
                    sum(abs(weight * x) for x in raw) / n
                )

        self._step_metrics.append(call_metrics)
        return total

    def pop_step_metrics(self) -> dict:
        """Average the buffered per-component metrics across this step's
        reward-fn calls, then clear the buffer."""
        buf = self._step_metrics
        if not buf:
            return {}
        agg: dict[str, float] = {}
        for key in buf[0]:
            vals = [m[key] for m in buf if key in m]
            agg[key] = sum(vals) / len(vals)
        self._step_metrics = []
        return agg
