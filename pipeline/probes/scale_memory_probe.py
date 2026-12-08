"""Trainer-side peak memory of one GRPO micro-batch, without generation.

Answers one question for the Qwen3-4B feasibility study
(docs/plans/qwen3-4b-feasibility.md): does the policy update of a bf16 LoRA
model fit one L4 at the campaign's worst-case sequence, 4,096 prompt tokens
plus a 4,096-token trajectory, with the trainer's settings unchanged?

It mirrors the memory path of TRL 1.6.0 `_compute_loss` for micro-batch 1:
gradient checkpointing (use_reentrant=False), `logits_to_keep`, temperature
division in place, `selective_log_softmax`, entropies under no_grad, backward,
and a fused AdamW step on the LoRA parameters. It does not start vLLM, an
environment or a dataset, so it takes minutes and touches one GPU.

`--hold-gib` pre-allocates a block before loading the model. Set it to what a
colocated vLLM engine would hold (weights + KV + its overhead) to test the
colocate layout directly; leave it 0 for the server layout's trainer card.

The token ids are random. Memory does not depend on their values, and nothing
this probe prints is a task-success or efficiency measurement.

    CUDA_VISIBLE_DEVICES=0 python -m probes.scale_memory_probe --slug qwen3-4b \
        --revision <sha> --out runs/fz4b-memory/trainer-c8192.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

if __name__ == "__main__":
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")
    os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

GIB = 1024**3
# Free memory the update must keep in reserve: allocator fragmentation and the
# variation between questions (the inbox E1 OOM came after a passing capture).
DEFAULT_MARGIN_GIB = 1.5


def lengths_to_probe(prompt_len: int, completion_len: int) -> list[tuple[int, int]]:
    """Shorter completions first, so a failure still leaves a usable curve."""
    steps = sorted({max(completion_len // 4, 1), completion_len // 2, completion_len})
    return [(prompt_len, c) for c in steps if c > 0]


def verdict(peak_reserved_gib: float, total_gib: float, margin_gib: float) -> str:
    """fits / tight / does_not_fit, judged on reserved (what nvidia-smi sees)."""
    if peak_reserved_gib + margin_gib <= total_gib:
        return "fits"
    if peak_reserved_gib <= total_gib:
        return "tight"
    return "does_not_fit"


def lora_parameter_count(
    hidden: int, intermediate: int, layers: int, q_out: int, kv_out: int, rank: int
) -> int:
    """LoRA A+B parameters over q,k,v,o,gate,up,down (registry targets)."""
    shapes = [
        (hidden, q_out),  # q_proj
        (hidden, kv_out),  # k_proj
        (hidden, kv_out),  # v_proj
        (q_out, hidden),  # o_proj
        (hidden, intermediate),  # gate_proj
        (hidden, intermediate),  # up_proj
        (intermediate, hidden),  # down_proj
    ]
    return layers * sum(rank * (i + o) for i, o in shapes)


def run(args) -> dict:
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM
    from trl.trainer.utils import entropy_from_logits, selective_log_softmax

    from training.registry import LORA_TARGET_MODULES, get_model_config

    device = torch.device("cuda:0")
    total_gib = torch.cuda.get_device_properties(device).total_memory / GIB
    hold = None
    if args.hold_gib > 0:
        hold = torch.empty(int(args.hold_gib * GIB), dtype=torch.uint8, device=device)

    name = get_model_config(args.slug)["model_name"]
    model = AutoModelForCausalLM.from_pretrained(
        name, revision=args.revision, dtype=torch.bfloat16, device_map={"": 0}
    )
    model.config.use_cache = False
    cfg = model.config
    model = get_peft_model(
        model,
        LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_r * 2,
            target_modules=LORA_TARGET_MODULES,
            lora_dropout=0.0,
            bias="none",
            task_type="CAUSAL_LM",
        ),
    )
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    model.train()
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=0.0, fused=True)
    after_load = torch.cuda.memory_allocated(device) / GIB

    results = []
    for prompt_len, completion_len in lengths_to_probe(
        args.prompt_len, args.completion_len
    ):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        gen = torch.Generator(device="cpu").manual_seed(0)
        total = prompt_len + completion_len
        ids = torch.randint(0, cfg.vocab_size, (1, total), generator=gen).to(device)
        mask = torch.ones_like(ids)
        started = time.perf_counter()
        status = "ok"
        try:
            for _ in range(args.repeats):
                logits = model(
                    input_ids=ids,
                    attention_mask=mask,
                    logits_to_keep=completion_len + 1,
                    use_cache=False,
                ).logits
                logits = logits[:, :-1, :][:, -completion_len:, :]
                logits.div_(args.temperature)
                logps = selective_log_softmax(logits, ids[:, -completion_len:])
                with torch.no_grad():
                    entropy_from_logits(logits)
                # Shape of the dapo loss with a unit advantage; values are irrelevant.
                loss = -(logps.sum() / completion_len)
                loss.backward()
                del logits, logps, loss
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            torch.cuda.synchronize(device)
        except torch.OutOfMemoryError as exc:
            status = f"oom: {str(exc).splitlines()[0]}"
            optimizer.zero_grad(set_to_none=True)
        peak_alloc = torch.cuda.max_memory_allocated(device) / GIB
        peak_reserved = torch.cuda.max_memory_reserved(device) / GIB
        results.append(
            {
                "prompt_len": prompt_len,
                "completion_len": completion_len,
                "status": status,
                "seconds": round(time.perf_counter() - started, 2),
                "peak_allocated_gib": round(peak_alloc, 3),
                "peak_reserved_gib": round(peak_reserved, 3),
                "verdict": (
                    verdict(peak_reserved, total_gib, args.margin_gib)
                    if status == "ok"
                    else "does_not_fit"
                ),
            }
        )
        print(json.dumps(results[-1]), flush=True)
        if status != "ok":
            break

    del hold
    return {
        "probe": "scale_memory_probe",
        "slug": args.slug,
        "model_name": name,
        "revision": args.revision,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "device_name": torch.cuda.get_device_name(device),
        "device_total_gib": round(total_gib, 3),
        "hold_gib": args.hold_gib,
        "margin_gib": args.margin_gib,
        "lora_r": args.lora_r,
        "trainable_params": sum(p.numel() for p in trainable),
        "allocated_after_load_gib": round(after_load, 3),
        "model_dims": {
            k: getattr(cfg, k, None)
            for k in (
                "hidden_size",
                "intermediate_size",
                "num_hidden_layers",
                "num_attention_heads",
                "num_key_value_heads",
                "head_dim",
                "vocab_size",
                "tie_word_embeddings",
            )
        },
        "versions": {
            "torch": torch.__version__,
            "transformers": __import__("transformers").__version__,
            "trl": __import__("trl").__version__,
            "peft": __import__("peft").__version__,
        },
        "results": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--slug", default="qwen3-4b")
    parser.add_argument("--revision", required=True)
    parser.add_argument("--prompt-len", type=int, default=4096)
    parser.add_argument("--completion-len", type=int, default=4096)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--hold-gib", type=float, default=0.0)
    parser.add_argument("--margin-gib", type=float, default=DEFAULT_MARGIN_GIB)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"{out} exists; give each probe its own output path")
    report = run(args)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
