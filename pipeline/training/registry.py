# slug -> kwargs for the model loader (AutoModelForCausalLM + LoRA)
MODEL_REGISTRY: dict[str, dict] = {
    "qwen3-1.7b": {
        "model_name": "Qwen/Qwen3-1.7B",
        "max_seq_length": 2048,
        "max_lora_rank": 32,
    },
}

LORA_TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]


def get_model_config(slug: str) -> dict:
    if slug not in MODEL_REGISTRY:
        raise KeyError(
            f"Unknown model slug: {slug!r}. Available: {list(MODEL_REGISTRY)}"
        )
    return MODEL_REGISTRY[slug]
