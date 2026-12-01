"""LoRA supervised fine-tuning on verified agent transcripts (one GPU).

    python -m agentic_fvrl.train.sft --data data/sft/c-v2 --model qwen3-8b --out sft-c-v2

Runs inside rl.sif (torch, transformers; peft from the image or third_party/pydeps).

* Each example is a whole agent episode rendered with the model's own chat template,
  exactly as vLLM renders it at inference time (enable_thinking=False).
* Loss is computed only on the assistant's tokens (its tool calls and reasoning text);
  the system prompt, the task and every <tool_response> are context, not targets.
* LoRA adapters on all attention and MLP projections; the base weights stay frozen.

Outputs (all inside PROJ_ROOT):
  models/sft/<out>/adapter/    LoRA weights
  models/sft/<out>/merged/     base + adapter merged, served by vLLM like any model
  runs/sft/<out>/metrics.jsonl train loss per step, val loss per epoch
  runs/sft/<out>/config.json   everything needed to reproduce the run
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
import time
from pathlib import Path

from agentic_fvrl.paths import ensure_inside, project_root

# Assistant turns in the Qwen/ChatML format: the content and the closing tag are targets.
_ASSISTANT = re.compile(r"<\|im_start\|>assistant\n(.*?<\|im_end\|>)", re.DOTALL)


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


_EMPTY_THINK = "<think>\n\n</think>\n\n"


def assistant_spans(text: str) -> list[tuple[int, int]]:
    """Character spans of assistant content (+ <|im_end|>) in a rendered conversation.

    With enable_thinking=False, Qwen3 templates may render an empty think block at the
    start of a reply; at inference that block is part of the prompt, so it is not a target.
    """
    spans = []
    for m in _ASSISTANT.finditer(text):
        start, end = m.span(1)
        if text.startswith(_EMPTY_THINK, start):
            start += len(_EMPTY_THINK)
        spans.append((start, end))
    return spans


def label_mask(offsets: list[tuple[int, int]], spans: list[tuple[int, int]]) -> list[bool]:
    """True for tokens that start inside an assistant span."""
    out, j = [], 0
    for start, end in offsets:
        while j < len(spans) and spans[j][1] <= start:
            j += 1
        out.append(j < len(spans) and spans[j][0] <= start < spans[j][1] and end > start)
    return out


def encode(tokenizer, messages: list[dict], max_len: int) -> dict | None:
    text = tokenizer.apply_chat_template(messages, tokenize=False, enable_thinking=False)
    enc = tokenizer(text, return_offsets_mapping=True, add_special_tokens=False)
    ids, offsets = enc["input_ids"], enc["offset_mapping"]
    if len(ids) > max_len:
        return None                                   # dropped, not truncated: a cut episode teaches nothing
    mask = label_mask(offsets, assistant_spans(text))
    labels = [t if m else -100 for t, m in zip(ids, mask, strict=True)]
    n_target = sum(mask)
    return {"input_ids": ids, "labels": labels, "n_tokens": len(ids), "n_target": n_target} if n_target else None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m agentic_fvrl.train.sft")
    ap.add_argument("--data", required=True, help="dir with train.jsonl / val.jsonl (from sft_data)")
    ap.add_argument("--model", default="qwen3-8b", help="alias under models/base or a path in models/")
    ap.add_argument("--out", required=True, help="name: models/sft/<out>, runs/sft/<out>")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--max-len", type=int, default=16384)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=64)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--warmup-frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-merge", action="store_true")
    args = ap.parse_args(argv)

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    try:
        from peft import LoraConfig, get_peft_model
    except ImportError:
        print("peft is not importable in this container; run: sbatch slurm/stage.sbatch pydeps", file=sys.stderr)
        return 2

    root = project_root()
    data = ensure_inside(root / args.data)
    base = root / "models" / ("base/" + args.model if "/" not in args.model else args.model)
    base = ensure_inside(base)
    model_out = ensure_inside(root / "models" / "sft" / args.out)
    run_out = ensure_inside(root / "runs" / "sft" / args.out)
    run_out.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    tok = AutoTokenizer.from_pretrained(base)
    train_rows, val_rows = load_jsonl(data / "train.jsonl"), load_jsonl(data / "val.jsonl")
    train = [e for e in (encode(tok, r["messages"], args.max_len) for r in train_rows) if e]
    val = [e for e in (encode(tok, r["messages"], args.max_len) for r in val_rows) if e]
    dropped = len(train_rows) + len(val_rows) - len(train) - len(val)
    if not train:
        print("no usable training examples", file=sys.stderr)
        return 1

    model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16, device_map={"": 0},
                                                 attn_implementation="sdpa")
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    lora = LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                      task_type="CAUSAL_LM")
    model = get_peft_model(model, lora)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.0)
    steps = args.epochs * math.ceil(len(train) / args.grad_accum)   # an epoch ends with a partial step
    warm = max(1, int(steps * args.warmup_frac))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / max(1, steps)))))

    config = {**vars(args), "base": str(base.relative_to(root)), "train_examples": len(train),
              "val_examples": len(val), "dropped_too_long": dropped, "optimizer_steps": steps,
              "trainable_params": trainable, "total_params": total,
              "train_tokens": sum(e["n_tokens"] for e in train),
              "train_target_tokens": sum(e["n_target"] for e in train)}
    (run_out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    print(json.dumps(config, indent=2), flush=True)
    log = (run_out / "metrics.jsonl").open("a")

    def run_val() -> float | None:
        if not val:
            return None
        model.eval()
        tot, n = 0.0, 0
        with torch.no_grad():
            for e in val:
                ids = torch.tensor([e["input_ids"]], device="cuda")
                lab = torch.tensor([e["labels"]], device="cuda")
                tot += model(input_ids=ids, labels=lab).loss.item() * e["n_target"]
                n += e["n_target"]
        model.train()
        return tot / n

    model.train()
    step, t0 = 0, time.time()
    log.write(json.dumps({"epoch": 0, "val_loss": run_val()}) + "\n")
    for epoch in range(1, args.epochs + 1):
        order = list(range(len(train)))
        random.shuffle(order)
        acc_loss, acc_n = 0.0, 0
        for i, k in enumerate(order, 1):
            e = train[k]
            ids = torch.tensor([e["input_ids"]], device="cuda")
            lab = torch.tensor([e["labels"]], device="cuda")
            loss = model(input_ids=ids, labels=lab).loss
            (loss / args.grad_accum).backward()
            acc_loss += loss.item()
            acc_n += 1
            if i % args.grad_accum == 0 or i == len(order):
                gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item()
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                rec = {"step": step, "epoch": epoch, "loss": acc_loss / acc_n, "grad_norm": gn,
                       "lr": sched.get_last_lr()[0], "seconds": round(time.time() - t0, 1),
                       "max_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1)}
                log.write(json.dumps(rec) + "\n")
                log.flush()
                print(f"[sft] step {step}/{steps} epoch {epoch} loss {rec['loss']:.4f} "
                      f"gn {gn:.2f} mem {rec['max_mem_gb']}G", flush=True)
                acc_loss, acc_n = 0.0, 0
        vl = run_val()
        log.write(json.dumps({"epoch": epoch, "val_loss": vl}) + "\n")
        log.flush()
        print(f"[sft] epoch {epoch} val_loss {vl}", flush=True)

    model.save_pretrained(model_out / "adapter")
    tok.save_pretrained(model_out / "adapter")
    if not args.no_merge:
        merged = model.merge_and_unload()
        merged.save_pretrained(model_out / "merged", safe_serialization=True)
        tok.save_pretrained(model_out / "merged")
        # vLLM reads the generation defaults too
        gen = base / "generation_config.json"
        if gen.exists():
            (model_out / "merged" / "generation_config.json").write_text(gen.read_text())
    print(f"[sft] done: models/sft/{args.out}/ ; metrics runs/sft/{args.out}/metrics.jsonl", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
