"""GRPO trainer server: holds the policy (base + LoRA) on one GPU and does one update per batch.

    python -m agentic_fvrl.train.grpo_trainer --port 8100

Runs inside rl.sif. The orchestrator (agentic_fvrl.train.grpo, on the host) talks to it:

  POST /init   {"base": models/..., "run": <name>, "resume": bool, lora/optimizer settings}
               -> loads the base, creates (or resumes) the LoRA, saves adapter step-<k>
  POST /step   {"batch": path to rows jsonl, "step": k}
               -> one optimizer step, saves adapter step-<k>, returns metrics
  GET  /health

Objective (token-level, on the assistant tokens of each episode, as in SFT):
    loss = sum_i sum_t [ -A_i * log pi(y_t) + beta * KL_t ] / (number of target tokens)
with A_i the group-relative advantage. One optimizer step per rollout batch keeps the
update strictly on-policy (the rollouts came from exactly these weights), so the PPO
ratio is 1 and needs no clipping. KL_t is the k3 estimator against the starting model,
computed by switching the LoRA off (no second model in memory); beta = 0 skips it.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
import traceback
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from agentic_fvrl.paths import ensure_inside, project_root
from agentic_fvrl.train.sft import encode, load_jsonl


class Trainer:
    def __init__(self):
        self.model = None

    def init(self, cfg: dict) -> dict:
        import torch
        from peft import LoraConfig, PeftModel, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer

        root = project_root()
        self.cfg = cfg
        self.base = ensure_inside(root / "models" / cfg["base"])
        self.out = ensure_inside(root / "models" / "grpo" / cfg["run"])
        self.out.mkdir(parents=True, exist_ok=True)
        self.tok = AutoTokenizer.from_pretrained(self.base)
        model = AutoModelForCausalLM.from_pretrained(self.base, dtype=torch.bfloat16, device_map={"": 0},
                                                     attn_implementation="sdpa")
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
        resume = cfg.get("resume_step")
        if resume is not None:
            self.model = PeftModel.from_pretrained(model, self.out / f"step-{resume}", is_trainable=True)
            self.step = int(resume)
        else:
            lora = LoraConfig(r=cfg["lora_r"], lora_alpha=cfg["lora_alpha"], lora_dropout=0.0,
                              target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                              "gate_proj", "up_proj", "down_proj"], task_type="CAUSAL_LM")
            self.model = get_peft_model(model, lora)      # LoRA B = 0: step 0 == base model
            self.step = 0
        self.params = [p for p in self.model.parameters() if p.requires_grad]
        self.opt = torch.optim.AdamW(self.params, lr=cfg["lr"], betas=(0.9, 0.99), weight_decay=0.0)
        opt_file = self.out / f"step-{self.step}" / "optimizer.pt"
        if resume is not None and opt_file.exists():
            self.opt.load_state_dict(torch.load(opt_file, map_location="cuda"))
        self.model.train()
        path = self._save()
        return {"step": self.step, "adapter": str(path.relative_to(root)),
                "trainable_params": sum(p.numel() for p in self.params)}

    def _save(self) -> Path:
        import torch
        d = self.out / f"step-{self.step}"
        self.model.save_pretrained(d)
        torch.save(self.opt.state_dict(), d / "optimizer.pt")
        return d

    def _token_logps(self, ids, labels):
        """log pi(label_t | prefix) for the target positions (labels != -100)."""
        import torch
        # Run the transformer body, then the vocabulary projection only at target positions:
        # a long episode is mostly prompt, and full logits (len x 152k vocab) for a 32k-token
        # episode would cost tens of GB. LoRA layers live inside the body, so
        # disable_adapter() still switches them off for the reference pass.
        base = self.model.get_base_model()
        hidden = base.model(input_ids=ids).last_hidden_state[:, :-1, :]
        tgt = labels[:, 1:]
        mask = tgt != -100
        h, y = hidden[mask], tgt[mask]
        out = []
        for i in range(0, h.shape[0], 4096):          # bounded fp32 softmax per chunk
            logits = base.lm_head(h[i:i + 4096]).float()
            out.append(torch.log_softmax(logits, dim=-1).gather(-1, y[i:i + 4096].unsqueeze(-1)).squeeze(-1))
        return torch.cat(out) if out else h.new_zeros(0, dtype=torch.float32)

    def train_step(self, batch_path: str, step: int) -> dict:
        import torch
        root = project_root()
        rows = load_jsonl(ensure_inside(root / batch_path))
        beta, max_len = float(self.cfg["beta"]), int(self.cfg["max_len"])
        enc = []
        dropped = 0
        for r in rows:
            e = encode(self.tok, r["messages"], max_len)
            if e is None:
                dropped += 1
                continue
            enc.append((e, float(r["advantage"])))
        n_tok = sum(e["n_target"] for e, _ in enc)
        t0 = time.time()
        stats = {"rows": len(rows), "rows_used": len(enc), "rows_dropped_too_long": dropped,
                 "target_tokens": n_tok, "pg_loss": 0.0, "kl": 0.0, "mean_logp": 0.0}
        self.opt.zero_grad(set_to_none=True)
        stats["rows_oom"] = 0
        if enc:
            for e, adv in enc:
                ids = torch.tensor([e["input_ids"]], device="cuda")
                lab = torch.tensor([e["labels"]], device="cuda")
                try:
                    kl_val = 0.0
                    if beta > 0:
                        with torch.no_grad(), self.model.disable_adapter():
                            ref = self._token_logps(ids, lab)
                    logp = self._token_logps(ids, lab)
                    pg = -(adv * logp).sum()
                    loss = pg
                    if beta > 0:
                        d = ref - logp
                        kl = (torch.exp(d) - d - 1.0).sum()          # k3: unbiased, always >= 0
                        loss = loss + beta * kl
                        kl_val = kl.item()
                    (loss / n_tok).backward()
                except torch.cuda.OutOfMemoryError:
                    # One oversized episode must not kill a 12-hour job: skip it, keep the rest.
                    stats["rows_oom"] += 1
                    del ids, lab
                    torch.cuda.empty_cache()
                    print(f"[trainer] step {step}: out of memory on a {e['n_tokens']}-token episode, skipped",
                          flush=True)
                    continue
                stats["kl"] += kl_val
                stats["pg_loss"] += pg.item()
                stats["mean_logp"] += logp.sum().item()
                del logp, pg, loss
            gn = torch.nn.utils.clip_grad_norm_(self.params, float(self.cfg["max_grad_norm"])).item()
            self.opt.step()
            self.opt.zero_grad(set_to_none=True)
        else:
            gn = 0.0
        self.step = step
        path = self._save()
        for k in ("pg_loss", "kl", "mean_logp"):
            stats[k] = stats[k] / n_tok if n_tok else 0.0
        stats.update({"grad_norm": gn if math.isfinite(gn) else None, "train_seconds": round(time.time() - t0, 1),
                      "max_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1),
                      "adapter": str(path.relative_to(root)), "step": step})
        return stats


def make_handler(trainer: Trainer):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, obj: dict):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            self._send(200, {"ok": True, "ready": trainer.model is not None})

        def do_POST(self):
            try:
                req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                if self.path == "/init":
                    self._send(200, trainer.init(req))
                elif self.path == "/step":
                    self._send(200, trainer.train_step(req["batch"], int(req["step"])))
                else:
                    self._send(404, {"error": f"unknown path {self.path}"})
            except Exception as e:     # report, keep serving: the orchestrator decides what to do
                traceback.print_exc()
                self._send(500, {"error": f"{type(e).__name__}: {e}"})

        def log_message(self, fmt, *args):
            print(f"[trainer] {self.address_string()} {fmt % args}", flush=True)

    return Handler


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m agentic_fvrl.train.grpo_trainer")
    ap.add_argument("--port", type=int, default=8100)
    args = ap.parse_args(argv)
    server = HTTPServer(("127.0.0.1", args.port), make_handler(Trainer()))
    print(f"[trainer] listening on 127.0.0.1:{args.port}", flush=True)
    server.serve_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main())
