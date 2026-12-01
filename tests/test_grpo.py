import json
import threading

from agentic_fvrl.agent.policy import Generation
from agentic_fvrl.train.grpo import GRPO, parse, schedule
from agentic_fvrl.train.grpo_math import build_batch, group_advantages, rl_reward
from agentic_fvrl.verifiers import FakeVerifier


def call(name, **args):
    return f"<tool_call>\n{json.dumps({'name': name, 'arguments': args})}\n</tool_call>"


# ------------------------------------------------------------------ math

def test_rl_reward_mixes_score_and_solved():
    assert rl_reward({"task_score": 1.0, "solved": True, "counters": {"checks": 2}}, 0.5, 0.01) == 1.0 - 0.02
    near = rl_reward({"task_score": 0.97, "solved": False, "counters": {"checks": 0}}, 0.5)
    assert abs(near - 0.485) < 1e-9          # a near miss is worth about half a solve
    assert rl_reward({"task_score": 0.0, "solved": False}, 0.5) == 0.0


def test_group_advantages():
    adv = group_advantages({"a": [1.0, 0.0, 1.0, 0.0], "b": [0.5, 0.5], "c": [1.0, 0.0]}, std_normalize=True)
    assert [round(x, 4) for x in adv["a"]] == [1.0, -1.0, 1.0, -1.0]
    assert adv["b"] == [0.0, 0.0]                                        # no spread: no signal
    raw = group_advantages({"a": [1.0, 0.0]}, std_normalize=False)["a"]
    assert raw == [0.5, -0.5]


def _ep(tid, k, score, solved):
    return {"episode_id": f"{tid}#{k}", "task": {"task_id": tid}, "messages": [{"role": "user", "content": "x"}],
            "result": {"task_score": score, "solved": solved, "counters": {"checks": 1}}}


def test_build_batch_drops_flat_groups():
    eps = [_ep("t1", 0, 1.0, True), _ep("t1", 1, 0.0, False), _ep("t2", 0, 0.0, False), _ep("t2", 1, 0.0, False)]
    rows, st = build_batch(eps, solve_bonus=0.5, check_cost=0.0)
    assert {r["episode_id"] for r in rows} == {"t1#0", "t1#1"}
    assert st == {"groups": 2, "groups_zero_variance": 1, "frac_groups_with_signal": 0.5, "train_rows": 2,
                  "mean_rl_reward": 0.25}
    assert rows[0]["advantage"] > 0 > rows[1]["advantage"]


def test_schedule_covers_all_tasks_each_pass_and_is_deterministic():
    tasks = [f"t{i}" for i in range(22)]
    s1, s2, s3 = (schedule(tasks, s, 11, seed=0) for s in (1, 2, 3))
    assert len(s1) == len(s2) == 11 and set(s1) | set(s2) == set(tasks)
    assert schedule(tasks, 1, 11, seed=0) == s1 and s3 != s1
    assert len(schedule(tasks[:5], 1, 11, seed=0)) == 5


# ------------------------------------------------------------------ orchestrator with fakes

class FakeTrainer:
    def __init__(self, root):
        self.root, self.steps, self.inits = root, [], []

    def _adapter(self, run, k):
        d = self.root / "models" / "grpo" / run / f"step-{k}"
        d.mkdir(parents=True, exist_ok=True)
        return str(d.relative_to(self.root))

    def init(self, cfg):
        self.inits.append(cfg)
        self.run = cfg["run"]
        k = cfg["resume_step"] or 0
        return {"step": k, "adapter": self._adapter(self.run, k), "trainable_params": 1}

    def step(self, batch, step):
        rows = [json.loads(x) for x in (self.root / batch).read_text().splitlines()]
        self.steps.append((step, len(rows)))
        return {"step": step, "adapter": self._adapter(self.run, step), "kl": 0.0, "grad_norm": 0.1,
                "rows_used": len(rows)}


class FakeVLLM:
    def __init__(self):
        self.loaded, self.log = set(), []

    def load(self, name, path):
        assert path.exists()
        self.loaded.add(name)
        self.log.append(("load", name))

    def unload(self, name):
        self.loaded.discard(name)
        self.log.append(("unload", name))


class AlternatingPolicy:
    """Every other episode proves the theorem; the rest submit `sorry` (gate -> 0)."""
    name = "alt"
    counter = 0
    lock = threading.Lock()

    def __init__(self, model, temp):
        with AlternatingPolicy.lock:
            AlternatingPolicy.counter += 1
            good = AlternatingPolicy.counter % 2 == 0
        self.model = model
        self.replies = [call("write_region", region="proof", content="  omega" if good else "  sorry"),
                        call("submit")]

    def generate(self, messages):
        return Generation(self.replies.pop(0), finish_reason="stop")


def _grpo(project, extra=()):
    (project / "configs" / "splits").mkdir(parents=True, exist_ok=True)
    (project / "configs" / "splits" / "lean.json").write_text(json.dumps({"test_groups": {}}))
    args = parse(["--run", "g1", "--base", "sft/x/merged", "--family", "lean", "--steps", "3",
                  "--tasks-per-step", "2", "--group-size", "4", "--eval-every", "2", "--eval-samples", "1",
                  "--workers", "4", *extra])
    trainer, vllm = FakeTrainer(project), FakeVLLM()
    verifiers = {"lean": FakeVerifier("lean", "")}
    g = GRPO(args, trainer=trainer, vllm=vllm, policy_factory=AlternatingPolicy, verifiers=verifiers)
    return g, trainer, vllm


def test_grpo_loop_end_to_end_with_fakes(project):
    g, trainer, vllm = _grpo(project)
    assert g.run() == 0
    d = project / "runs" / "grpo" / "g1"
    assert [s for s, _ in trainer.steps] == [1, 2, 3] and all(n == 8 for _, n in trainer.steps)
    assert vllm.loaded == {"step-3"}
    rows = [json.loads(x) for x in (d / "metrics.jsonl").read_text().splitlines()]
    train = [r for r in rows if r["kind"] == "train"]
    evals = [r for r in rows if r["kind"] == "eval"]
    assert [r["step"] for r in train] == [1, 2, 3] and [r["step"] for r in evals] == [0, 2, 3]
    assert train[0]["solve_rate"] == 0.5 and train[0]["frac_groups_with_signal"] == 1.0
    assert train[0]["attempted_gate_rules"].get("lean.sorry", 0) > 0     # observability data is there
    ep = json.loads((d / "rollouts" / "step-0001.jsonl").read_text().splitlines()[0])
    assert ep["messages"][-1]["role"] == "user" and len(ep["messages"]) == 6   # exact transcript kept
    assert json.loads((d / "state.json").read_text()) == {"last_step": 3}


def test_grpo_resumes_after_last_finished_step(project):
    g, trainer, _ = _grpo(project, ["--eval-every", "0"])
    g.a.steps = 2
    g.run()
    g2, trainer2, vllm2 = _grpo(project, ["--eval-every", "0"])
    g2.run()
    assert trainer2.inits[0]["resume_step"] == 2 and [s for s, _ in trainer2.steps] == [3]
    assert ("load", "step-2") in vllm2.log and vllm2.loaded == {"step-3"}


def test_post_returns_server_error_message():
    from http.server import BaseHTTPRequestHandler, HTTPServer

    from agentic_fvrl.train.grpo import _post

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            body = b'{"error": "OutOfMemoryError: CUDA out of memory"}'
            self.send_response(500)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass

    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.handle_request, daemon=True).start()
    r = _post(f"http://127.0.0.1:{srv.server_port}/step", {}, timeout=10)
    assert r == {"error": "OutOfMemoryError: CUDA out of memory", "http_status": 500}
