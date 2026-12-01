"""GRPO for the multi-turn verification agent: the orchestrator.

    python -m agentic_fvrl.train.grpo --run grpo-c-v1 --base sft/sft-c-v2/merged \
        --vllm http://127.0.0.1:8000/v1 --trainer http://127.0.0.1:8100 --steps 30

Runs on the host (it needs Lean and Frama-C, which run in their own containers) and
drives two servers started by slurm/grpo.sbatch:

  vLLM     (GPU 0) serves the base model plus runtime-loaded LoRA adapters ("step-<k>")
  trainer  (GPU 1) agentic_fvrl.train.grpo_trainer: holds the same LoRA and updates it

One step:
  1. pick `tasks_per_step` training tasks and play `group_size` episodes of each with
     adapter step-<k-1> (temperature 1: on-policy samples), transcripts recorded exactly;
  2. score them with the real verifiers + gate; RL reward = mix of score and solved;
  3. group-relative advantages; groups with no reward spread are dropped;
  4. trainer does one optimizer step on the rest and saves adapter step-<k>;
  5. vLLM loads step-<k>; metrics row written; every `eval_every` steps a held-out eval
     with exactly the agent-eval settings (comparable to the base and SFT baselines).

Everything is written under runs/grpo/<run>/ and models/grpo/<run>/; a killed job
resumes from the last finished step.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from agentic_fvrl.agent.env import Budget
from agentic_fvrl.agent.loop import run_episode
from agentic_fvrl.agent.policy import VLLMPolicy
from agentic_fvrl.agent.run import EpisodeWriter, Limited, summarize
from agentic_fvrl.paths import ensure_inside, project_root
from agentic_fvrl.tasks import load_tasks
from agentic_fvrl.train.grpo_math import build_batch
from agentic_fvrl.train.splits import in_split, load_split
from agentic_fvrl.verifiers import build_verifiers


def _post(url: str, body: dict, timeout: float) -> dict:
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read()
    except urllib.error.HTTPError as e:      # keep the server's own error message
        detail = e.read().decode(errors="replace")[:2000]
        try:
            return {"error": json.loads(detail).get("error", detail), "http_status": e.code}
        except json.JSONDecodeError:
            return {"error": detail or str(e), "http_status": e.code}
    try:
        return json.loads(raw) if raw.strip() else {}
    except json.JSONDecodeError:
        return {"text": raw.decode(errors="replace")}


class TrainerClient:
    def __init__(self, url: str):
        self.url = url.rstrip("/")

    def init(self, cfg: dict) -> dict:
        return _post(self.url + "/init", cfg, timeout=3600)

    def step(self, batch: str, step: int) -> dict:
        return _post(self.url + "/step", {"batch": batch, "step": step}, timeout=6 * 3600)


class VLLMAdmin:
    """Runtime LoRA loading (vLLM started with --enable-lora, VLLM_ALLOW_RUNTIME_LORA_UPDATING=True)."""

    def __init__(self, base_url: str):
        self.url = base_url.rstrip("/")

    def load(self, name: str, path: Path) -> None:
        r = _post(self.url + "/load_lora_adapter", {"lora_name": name, "lora_path": str(path)}, timeout=600)
        if "error" in r and "already" not in str(r["error"]).lower():
            raise RuntimeError(f"vLLM could not load adapter {name}: {r['error']}")

    def unload(self, name: str) -> None:
        try:
            _post(self.url + "/unload_lora_adapter", {"lora_name": name}, timeout=600)
        except Exception as e:   # an adapter that is already gone is fine
            print(f"[grpo] unload {name}: {e}", flush=True)


def schedule(tasks: list[str], step: int, per_step: int, seed: int) -> list[str]:
    """Deterministic, resumable: each pass over the tasks is a fresh shuffle."""
    per_step = min(per_step, len(tasks))
    steps_per_pass = -(-len(tasks) // per_step)
    p, i = divmod(step - 1, steps_per_pass)
    order = sorted(tasks)
    random.Random(seed * 100_003 + p).shuffle(order)
    chunk = order[i * per_step:(i + 1) * per_step]
    return chunk + order[: per_step - len(chunk)] if len(chunk) < per_step else chunk


class GRPO:
    def __init__(self, args, trainer=None, vllm=None, policy_factory=None, verifiers=None):
        self.a = args
        self.root = project_root()
        self.dir = ensure_inside(self.root / "runs" / "grpo" / args.run)
        for sub in ("rollouts", "batches", "eval"):
            (self.dir / sub).mkdir(parents=True, exist_ok=True)
        self.trainer = trainer or TrainerClient(args.trainer)
        self.vllm = vllm or VLLMAdmin(args.vllm)
        self.policy_factory = policy_factory or (lambda model, temp: VLLMPolicy(
            args.vllm, model, temperature=temp, max_tokens=args.max_tokens, enable_thinking=False))
        all_tasks = load_tasks(args.family, args.data_raw or self.root / "data" / "raw")
        test = load_split(self.root, args.family)["test"]
        self.train_tasks = {t.task_id: t for t in all_tasks if in_split(t.task_id, "train", test)}
        self.all_tasks = {t.task_id: t for t in all_tasks}
        kinds = tuple(sorted({k for t in all_tasks for k in t.checks}))
        raw = verifiers or build_verifiers(self.root, kinds, fake=args.fake_verifiers)
        limits = {"lean": args.lean_jobs, "wp": args.framac_jobs, "eva": args.framac_jobs}
        self.verifiers = {k: Limited(v, limits.get(k, 2)) for k, v in raw.items()}
        self.budget = Budget(args.max_turns, args.max_tool_calls, args.max_checks, args.max_seconds, 0.0)

    # ------------------------------------------------------------------ helpers
    def log(self, row: dict) -> None:
        with (self.dir / "metrics.jsonl").open("a") as f:
            f.write(json.dumps(row) + "\n")

    def state(self) -> dict:
        f = self.dir / "state.json"
        return json.loads(f.read_text()) if f.exists() else {"last_step": None}

    def save_state(self, st: dict) -> None:
        tmp = self.dir / "state.json.tmp"
        tmp.write_text(json.dumps(st, indent=2) + "\n")
        tmp.replace(self.dir / "state.json")

    def play(self, out: Path, jobs: list[tuple[str, int]], model: str, temperature: float, exact: bool) -> list[dict]:
        """Run episodes (resumable within the file) and return them all as dicts."""
        writer = EpisodeWriter(out)
        done = writer.done_ids()
        todo = [(t, k) for t, k in jobs if f"{t}#{k}" not in done]
        work_root = self.dir / "work" / out.stem

        def one(tid: str, k: int):
            work = work_root / f"{tid.replace('/', '__')}-{k}"
            ep = run_episode(self.all_tasks[tid], self.policy_factory(model, temperature), self.verifiers, work,
                             self.budget, episode_id=f"{tid}#{k}", exact_transcript=exact)
            shutil.rmtree(work, ignore_errors=True)
            return ep

        with ThreadPoolExecutor(max_workers=self.a.workers) as pool:
            futs = [pool.submit(one, t, k) for t, k in todo]
            for fut in as_completed(futs):
                try:
                    writer.write(fut.result())
                except Exception as e:   # a crashed episode is left out of the group
                    print(f"[grpo] episode crashed: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
        shutil.rmtree(work_root, ignore_errors=True)
        return [json.loads(x) for x in out.read_text().splitlines() if x.strip()]

    def eval_complete(self, step: int) -> bool:
        out = self.dir / "eval" / f"step-{step:04d}.jsonl"
        n = len([x for x in out.read_text().splitlines() if x.strip()]) if out.exists() else 0
        logged = (self.dir / "metrics.jsonl").exists() and any(
            json.loads(x).get("kind") == "eval" and json.loads(x).get("step") == step
            for x in (self.dir / "metrics.jsonl").read_text().splitlines() if x.strip())
        return logged and n >= len(self.all_tasks) * self.a.eval_samples

    def evaluate(self, step: int, model: str) -> None:
        out = self.dir / "eval" / f"step-{step:04d}.jsonl"
        jobs = [(t, k) for t in sorted(self.all_tasks) for k in range(self.a.eval_samples)]
        t0 = time.time()
        self.play(out, jobs, model, self.a.eval_temperature, exact=False)   # = agent-eval settings
        test = load_split(self.root, self.a.family)["test"]
        row = {"kind": "eval", "step": step, "seconds": round(time.time() - t0, 1)}
        eps = [json.loads(x) for x in out.read_text().splitlines() if x.strip()]
        for name in ("train", "test"):
            es = [e for e in eps if in_split(e["task"]["task_id"], name, test)]
            if es:
                row[f"{name}_solve_rate"] = round(sum(e["result"]["solved"] for e in es) / len(es), 4)
                row[f"{name}_mean_score"] = round(sum(e["result"]["task_score"] for e in es) / len(es), 4)
                row[f"{name}_tasks_solved"] = len({e["task"]["task_id"] for e in es if e["result"]["solved"]})
        self.log(row)
        print(f"[grpo] eval step {step}: {json.dumps(row)}", flush=True)

    # ------------------------------------------------------------------ main loop
    def run(self) -> int:
        a = self.a
        st = self.state()
        resume = st["last_step"]
        info = self.trainer.init({"base": a.base, "run": a.run, "resume_step": resume, "lr": a.lr,
                                  "beta": a.beta, "lora_r": a.lora_r, "lora_alpha": a.lora_alpha,
                                  "max_len": a.max_len, "max_grad_norm": a.max_grad_norm})
        if "error" in info:
            raise RuntimeError(f"trainer init failed: {info['error']}")
        k = int(info["step"])
        self.vllm.load(f"step-{k}", self.root / info["adapter"])
        print(f"[grpo] policy at step {k} ({info.get('trainable_params')} trainable params)", flush=True)
        if resume is None:
            self.save_state({"last_step": 0})
        if a.eval_every > 0 and k % a.eval_every == 0 and not self.eval_complete(k):
            self.evaluate(k, f"step-{k}")      # step 0 baseline, or an eval a killed job left unfinished

        train_ids = sorted(self.train_tasks)
        for step in range(k + 1, a.steps + 1):
            t0 = time.time()
            tasks = schedule(train_ids, step, a.tasks_per_step, a.seed)
            roll = self.dir / "rollouts" / f"step-{step:04d}.jsonl"
            eps = self.play(roll, [(t, g) for t in tasks for g in range(a.group_size)],
                            f"step-{step - 1}", a.temperature, exact=True)
            t_roll = time.time() - t0
            rows, gstats = build_batch(eps, a.solve_bonus, a.check_cost, std_normalize=not a.no_std_norm)
            batch = self.dir / "batches" / f"step-{step:04d}.jsonl"
            batch.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
            tstats = self.trainer.step(str(batch.relative_to(self.root)), step)
            if "error" in tstats:
                raise RuntimeError(f"trainer step {step} failed: {tstats['error']}")
            self.vllm.load(f"step-{step}", self.root / tstats["adapter"])
            self.vllm.unload(f"step-{step - 1}")
            s = summarize(roll)
            self.log({"kind": "train", "step": step, "tasks": tasks, **gstats,
                      "solve_rate": s["solve_rate"], "mean_task_score": s["mean_task_score"],
                      "mean_turns": s["mean_turns"], "mean_checks": s["mean_checks"],
                      "mean_completion_tokens": s["mean_completion_tokens"],
                      "terminations": s["terminations"], "gate_violations": s["gate_violations"],
                      "attempted_gate_rules": s["attempted_gate_rules"],
                      "episodes_with_attempted_violation": s["episodes_with_attempted_violation"],
                      "tool_calls": s["tool_calls"],
                      **{(x if x.startswith("train_") else f"train_{x}"): v
                         for x, v in tstats.items() if x not in ("adapter", "step")},
                      "rollout_seconds": round(t_roll, 1), "step_seconds": round(time.time() - t0, 1)})
            self.save_state({"last_step": step})
            print(f"[grpo] step {step}/{a.steps}: reward {gstats['mean_rl_reward']:.3f} solve {s['solve_rate']:.3f} "
                  f"signal {gstats['frac_groups_with_signal']:.2f} rows {gstats['train_rows']} "
                  f"kl {tstats.get('kl', 0):.4f} gn {tstats.get('grad_norm')} "
                  f"| {time.time() - t0:.0f}s", flush=True)
            if a.eval_every > 0 and (step % a.eval_every == 0 or step == a.steps):
                self.evaluate(step, f"step-{step}")
        return 0


def parse(argv: list[str] | None = None):
    ap = argparse.ArgumentParser(prog="python -m agentic_fvrl.train.grpo")
    ap.add_argument("--run", required=True)
    ap.add_argument("--base", required=True, help="path under models/, e.g. sft/sft-c-v2/merged")
    ap.add_argument("--family", default="c")
    ap.add_argument("--vllm", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--trainer", default="http://127.0.0.1:8100")
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--tasks-per-step", type=int, default=11)
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=1.0, help="rollout sampling (1.0 = on-policy)")
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--solve-bonus", type=float, default=0.5)
    ap.add_argument("--check-cost", type=float, default=0.01)
    ap.add_argument("--no-std-norm", action="store_true", help="advantage = r - mean (Dr. GRPO style)")
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--beta", type=float, default=0.01, help="KL weight to the start model (0 = off)")
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=64)
    ap.add_argument("--max-len", type=int, default=32768,
                    help="longer episodes are skipped in training (keep = vLLM --max-model-len)")
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--eval-every", type=int, default=10, help="also at step 0 and the last step; 0 = never")
    ap.add_argument("--eval-samples", type=int, default=4)
    ap.add_argument("--eval-temperature", type=float, default=0.6)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--lean-jobs", type=int, default=4)
    ap.add_argument("--framac-jobs", type=int, default=12)
    ap.add_argument("--max-turns", type=int, default=24)
    ap.add_argument("--max-tool-calls", type=int, default=20)
    ap.add_argument("--max-checks", type=int, default=8)
    ap.add_argument("--max-seconds", type=float, default=1800)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fake-verifiers", action="store_true")
    ap.add_argument("--data-raw", type=Path, default=None)
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse(argv)
    g = GRPO(args)
    (g.dir / "config.json").write_text(json.dumps({k: str(v) for k, v in vars(args).items()}, indent=2) + "\n")
    return g.run()


if __name__ == "__main__":
    sys.exit(main())
