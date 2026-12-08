"""Guards for TRL 1.6.0 generation through a separate `trl vllm-serve` process.

Colocate mode, which every campaign so far used, never reaches this code.

TRL 1.6.0 server mode assumes every generation call receives prompt groups:
`VLLMGeneration.generate` keeps `prompts[::num_generations]` and asks the server
for `num_generations` samples of each. That holds for the first turn, where the
sampler repeats each dataset row `num_generations` times. It does not hold for
the post-tool turns of a multi-turn episode: there every slot carries its own
history, yet `_generate_single_turn` still passes `num_generations`, so slot 0's
history is sampled eight times and handed to slots 0-7. Nothing errors; the
trajectories are silently wrong. TRL fixed this upstream (1.14 passes
`num_generations=1` from the tool loop); the pinned 1.6.0 needs it here.

The first-turn dedup also silently assumes that the eight slots of a group saw
the same reset observation. `check_grouped_prompts` makes that assumption loud.
"""


def check_grouped_prompts(prompt_ids, num_generations: int) -> None:
    """Refuse a server-mode call whose groups are not identical prompts."""
    if num_generations <= 1:
        return
    if len(prompt_ids) % num_generations:
        raise RuntimeError(
            f"server-mode generation got {len(prompt_ids)} prompts, not a multiple "
            f"of num_generations={num_generations}"
        )
    for start in range(0, len(prompt_ids), num_generations):
        group = prompt_ids[start : start + num_generations]
        if any(list(ids) != list(group[0]) for ids in group[1:]):
            raise RuntimeError(
                "server-mode generation would sample one prompt for a group whose "
                f"prompts differ (slots {start}-{start + num_generations - 1}); "
                "the environment reset is not deterministic per seed"
            )


def is_server_mode(trainer) -> bool:
    return bool(getattr(trainer, "use_vllm", False)) and (
        getattr(trainer, "vllm_mode", None) == "server"
    )


def generate_post_tool_turn(trainer, prompt_ids, images, multimodal_fields):
    """Generate one continuation per slot, in either vLLM mode.

    Colocate mode calls the native method unchanged. Server mode sets the
    group size to 1 for the duration of the call, which is what TRL >= 1.14
    passes from its tool loop.
    """
    if not is_server_mode(trainer):
        return trainer._generate_single_turn(prompt_ids, images, multimodal_fields)
    saved = (trainer.num_generations, trainer.num_generations_eval)
    trainer.num_generations = trainer.num_generations_eval = 1
    try:
        return trainer._generate_single_turn(prompt_ids, images, multimodal_fields)
    finally:
        trainer.num_generations, trainer.num_generations_eval = saved


def context_ceiling(trainer) -> int:
    """The length at which the tool loop drops feedback, in server mode.

    Colocate reads the engine's `max_model_len` (the config's max_seq_length).
    TRL 1.6.0 falls back to the model's `max_position_embeddings` (40,960 for
    Qwen3) in server mode, which would let a trajectory reach a length the
    server then rejects. Use the same configured cap as colocate instead.
    """
    cap = getattr(trainer.args, "vllm_max_model_length", None)
    if not cap:
        raise RuntimeError("server mode requires args.vllm_max_model_length")
    return int(cap)
