# Thin wrapper over the scripts; every target works from PROJ_ROOT.
SHELL := /bin/bash
.SHELLFLAGS := -euo pipefail -c
.DEFAULT_GOAL := help

PY ?= $(if $(wildcard venvs/gateway/bin/python),venvs/gateway/bin/python,python3)

.PHONY: help probe stage stage-job stage-% probe-gpu smoke-gpu smoke-checkers test lint audit-start audit clean-tmp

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

test:  ## unit tests (stdlib only)
	PYTHONPATH=src $(PY) -m pytest

lint:  ## ruff + shellcheck + bash -n
	$(PY) -m ruff check src tests
	bash -n env.sh bin/ctr scripts/*.sh slurm/*.sbatch
	@if command -v shellcheck >/dev/null; then shellcheck -x -P SCRIPTDIR:. env.sh bin/ctr scripts/*.sh slurm/*.sbatch; else echo "shellcheck not installed; skipped"; fi

audit-start:  ## mark time; later `make audit` lists anything written outside PROJ_ROOT
	bash scripts/audit_home.sh start

audit:  ## fail if anything was written to $$HOME or /tmp since audit-start
	bash scripts/audit_home.sh check

clean-tmp:  ## remove per-job scratch (never touches data, models, runs)
	rm -rf tmp/jobs/* tmp/ray/*
