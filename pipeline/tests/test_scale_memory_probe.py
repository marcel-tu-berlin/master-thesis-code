"""Pure helpers of the trainer-side memory probe (the GPU path runs on the box)."""

from probes.scale_memory_probe import lengths_to_probe, lora_parameter_count, verdict


def test_probe_reaches_the_full_campaign_sequence_last():
    pairs = lengths_to_probe(4096, 4096)
    assert pairs == [(4096, 1024), (4096, 2048), (4096, 4096)]
    assert max(p + c for p, c in pairs) == 8192


def test_verdict_keeps_a_margin_on_reserved_memory():
    assert verdict(20.0, 22.03, 1.5) == "fits"
    assert verdict(21.0, 22.03, 1.5) == "tight"
    assert verdict(22.5, 22.03, 1.5) == "does_not_fit"


def test_lora_count_matches_the_documented_1_7b_adapter():
    # grpo_runner documents ~17M LoRA parameters for Qwen3-1.7B at r=16.
    assert lora_parameter_count(2048, 6144, 28, 2048, 1024, 16) == 17_432_576
