# Thin wrapper over the scripts; every target works from PROJ_ROOT.
SHELL := /bin/bash
.SHELLFLAGS := -euo pipefail -c
.DEFAULT_GOAL := help

PY ?= $(if $(wildcard venvs/gateway/bin/python),venvs/gateway/bin/python,python3)

.PHONY: verl-grpo grpo sft sft-data replay inspect calibrate-c cpu-% help probe stage stage-job stage-% agent-dry agent-dry-real agent-eval probe-gpu smoke-gpu smoke-checkers test lint audit-start audit clean-tmp

help:  ## list targets
	@grep -hE '^[a-zA-Z_%-]+:.*?## ' $(MAKEFILE_LIST) | awk -F':.*?## ' '{printf "  %-16s %s\n", $$1, $$2}'

probe:  ## login node: partitions (incl. cbuild), budget, quota, apptainer, internet
	bash scripts/probe_cluster.sh

stage-job:  ## submit staging to the `staging` partition instead of running on the login node
	mkdir -p runs/slurm && sbatch slurm/stage.sbatch

stage:  ## login/staging node: fetch + build everything offline-ready (idempotent)
	PROJ_ONLINE=1 bash scripts/stage.sh all

stage-%:  ## run one staging step, e.g. make stage-lean
	PROJ_ONLINE=1 bash scripts/stage.sh $*

probe-gpu:  ## submit 15-min gpu_mig job: driver/CUDA vs image, torch, vllm, verl
	mkdir -p runs/slurm && sbatch slurm/probe_gpu.sbatch

smoke-gpu:  ## submit 30-min gpu_mig job: offline vLLM serve + request + home audit
	mkdir -p runs/slurm && sbatch slurm/smoke_vllm.sbatch

smoke-checkers:  ## run Lean+lean-smt and Frama-C Eva/WP(cvc5) smoke tests (CPU, ~minutes)
	bash scripts/smoke_checkers.sh

calibrate-c:  ## run WP+Eva on every C reference solution; keep only tasks with reachable reward
	source env.sh && PYTHONPATH=src $(PY) -m agentic_fvrl.tasks.calibrate --jobs $${JOBS:-12}

agent-dry:  ## agent loop end to end on staged data: scripted policy, fake verifiers (CPU, seconds)
	source env.sh && PYTHONPATH=src $(PY) -m agentic_fvrl.agent.run --run-id dry-lean --family lean --tasks verina/verina_basic_1 \
	  --policy scripted --script configs/dryrun/lean_verina_basic_1.json --fake-verifiers
	source env.sh && PYTHONPATH=src $(PY) -m agentic_fvrl.agent.run --run-id dry-c --family c --tasks acsl/Nonmutating/find \
	  --policy scripted --script configs/dryrun/c_find.json --fake-verifiers

agent-dry-real:  ## same scripted episodes, real Lean + Frama-C (validates tool wiring and output parsers)
	source env.sh && PYTHONPATH=src $(PY) -m agentic_fvrl.agent.run --run-id dry-real-lean --family lean --tasks verina/verina_basic_1 \
	  --policy scripted --script configs/dryrun/lean_verina_basic_1.json --keep-work
	source env.sh && PYTHONPATH=src $(PY) -m agentic_fvrl.agent.run --run-id dry-real-c --family c --tasks acsl/Nonmutating/find \
	  --policy scripted --script configs/dryrun/c_find.json --keep-work

cpu-%:  ## run a make target as a cbuild job (cheap CPU), e.g. make cpu-smoke-checkers
	mkdir -p runs/slurm && sbatch --export=ALL slurm/cpu.sbatch $*

agent-eval:  ## submit agent evaluation (vLLM + parallel episodes), e.g. FAMILY=c MODEL=qwen3-8b LIMIT=20 make agent-eval
	@test -n "$${FAMILY:-}" || { echo "set FAMILY=lean or FAMILY=c"; exit 1; }
	@echo "submitting: FAMILY=$${FAMILY} MODEL=$${MODEL:-qwen3-8b} LIMIT=$${LIMIT:-all} TASK_PREFIX=$${TASK_PREFIX:-none} SPLIT=$${SPLIT:-all} PARTITION=$${PARTITION:-gpu_a100} GPUS=$${GPUS:-1} SAMPLES=$${SAMPLES:-1} RUN_ID=$${RUN_ID:-auto}"
	mkdir -p runs/slurm && sbatch --export=ALL $${PARTITION:+--partition=$$PARTITION} $${GPUS:+--gpus=$$GPUS} $${TIME:+--time=$$TIME} \
	  $$( [ "$${PARTITION:-}" = gpu_h100 ] && echo --cpus-per-task=16 ) slurm/agent_eval.sbatch

replay:  ## re-run verifiers on one episode and show raw output (needs a compute node: use cpu-replay)
	PYTHONPATH=src $(PY) -m agentic_fvrl.agent.replay $(RUN) $(if $(TASK),--task $(TASK),)

verl-grpo:  ## GRPO with verl on 2 H100s (resumable), e.g. make verl-grpo RUN=verl-c-v1 BASE=sft/sft-c-v2/merged
	@test -n "$${RUN:-}" -a -n "$${BASE:-}" || { echo "set RUN=<name> BASE=<path under models/>"; exit 1; }
	mkdir -p runs/slurm && sbatch --export=ALL $${TIME:+--time=$$TIME} slurm/verl_grpo.sbatch

grpo:  ## GRPO on 2 H100s (resumable), e.g. make grpo RUN=grpo-c-v1 BASE=sft/sft-c-v2/merged STEPS=30
	@test -n "$${RUN:-}" -a -n "$${BASE:-}" || { echo "set RUN=<name> BASE=<path under models/>"; exit 1; }
	mkdir -p runs/slurm && sbatch --export=ALL $${TIME:+--time=$$TIME} slurm/grpo.sbatch

sft:  ## LoRA SFT on one H100, e.g. make sft DATA=data/sft/c-v2 OUT=sft-c-v2
	@test -n "$${DATA:-}" -a -n "$${OUT:-}" || { echo "set DATA=data/sft/<set> OUT=<name>"; exit 1; }
	mkdir -p runs/slurm && sbatch --export=ALL slurm/sft.sbatch

sft-data:  ## build the SFT set from verified episodes, e.g. make sft-data RUNS="runs/teacher-c-30b" OUT=data/sft/c-v1
	PYTHONPATH=src $(PY) -m agentic_fvrl.train.sft_data --family $${FAMILY:-c} --runs $(RUNS) --out $(OUT)

inspect:  ## why do episodes fail? e.g. make inspect RUN=runs/eval-c-qwen3-8b-123
	PYTHONPATH=src $(PY) -m agentic_fvrl.agent.inspect $(RUN)

test:  ## unit tests (stdlib only)
	PYTHONPATH=src $(PY) -m pytest

lint:  ## ruff + shellcheck + bash -n
	$(PY) -m ruff check src tests
	bash -n env.sh bin/ctr scripts/*.sh slurm/*.sbatch
	@if command -v shellcheck >/dev/null; then shellcheck -x -P SCRIPTDIR:. env.sh bin/ctr scripts/*.sh slurm/*.sbatch; else echo "shellcheck not installed; skipped"; fi

audit-start:  ## mark time; later `make audit` lists anything written outside PROJ_ROOT
	bash scripts/audit_home.sh start

audit:  ## fail if anything was written to the real home or /tmp since audit-start
	bash scripts/audit_home.sh check

clean-tmp:  ## remove per-job scratch (never touches data, models, runs)
	rm -rf tmp/jobs/* tmp/ray/*
