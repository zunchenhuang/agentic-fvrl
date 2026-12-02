#!/bin/bash
#SBATCH --job-name=afvrl-verl
#SBATCH --partition=gpu_h100
#SBATCH --gpus=2
#SBATCH --cpus-per-task=32
#SBATCH --time=14:00:00
#SBATCH --output=runs/slurm/%x-%j.out
# GRPO with verl (option B). Same tasks, budget and reward as option A (make grpo):
#   verifier service (host) + verl main_ppo inside rl.sif (FSDP LoRA actor, vLLM rollout, 2 GPUs).
#   RUN=verl-c-v1 BASE=sft/sft-c-v2/merged STEPS=30 make verl-grpo     (resubmit to resume)
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
source ./env.sh

RUN="${RUN:?RUN not set}"
BASE="${BASE:?BASE not set (path under models/)}"
STEPS="${STEPS:-30}"
DATA="${DATA:-data/verl/c-v1}"
EXTRA="${VERL_ARGS:-}"                       # extra Hydra overrides
base_dir="${PROJ_MODELS}/${BASE}"
run_dir="${PROJ_RUNS}/verl/${RUN}"
ckpt_dir="${PROJ_MODELS}/verl/${RUN}"
mkdir -p "${run_dir}" "${ckpt_dir}"
[[ -f "${base_dir}/config.json" ]] || { echo "missing ${base_dir}" >&2; exit 1; }
echo "[verl] run=${RUN} base=${BASE} steps=${STEPS} data=${DATA} node=$(hostname)"
bash scripts/audit_home.sh start

# 1. datasets (inside the container: pandas/pyarrow)
if [[ ! -f "${PROJ_ROOT}/${DATA}/train.parquet" ]]; then
  ctr rl bash -c "PYTHONPATH=src:\${PYTHONPATH:-} python -m agentic_fvrl.train.verl_data --family c --out ${DATA}"
fi

# 2. verifier service on the host (Frama-C/Lean run in their own containers from here)
vport="$(python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1])')"
PYTHONPATH="${PROJ_ROOT}/src" "${PROJ_VENVS}/gateway/bin/python" -m agentic_fvrl.verifiers.server \
  --families c --port "${vport}" --framac-jobs "${FRAMAC_JOBS:-12}" >> "${run_dir}/verify-server.log" 2>&1 &
vs_pid=$!
trap 'kill ${vs_pid} 2>/dev/null || true' EXIT
until curl -sf "http://127.0.0.1:${vport}/health" >/dev/null; do
  kill -0 "${vs_pid}" 2>/dev/null || { echo "verifier service died"; tail -20 "${run_dir}/verify-server.log"; exit 1; }
  sleep 2
done
echo "[verl] verifier service ready on port ${vport}"

# 3. verl. Budget/reward = option A defaults; one optimizer step per batch of 11 tasks x 8 episodes.
# shellcheck disable=SC2086
ctr rl env \
  AFVRL_VERIFY_URL="http://127.0.0.1:${vport}" AFVRL_RUN_DIR="runs/verl/${RUN}" \
  AFVRL_MAX_TURNS=24 AFVRL_MAX_TOOL_CALLS=20 AFVRL_MAX_CHECKS=8 AFVRL_MAX_SECONDS=1800 \
  AFVRL_SOLVE_BONUS=0.5 AFVRL_CHECK_COST=0.01 \
  VERL_FILE_LOGGER_PATH="${run_dir}/metrics.jsonl" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  bash -c "PYTHONPATH=src:\${PYTHONPATH:-} python -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo algorithm.use_kl_in_reward=False \
    data.train_files=${DATA}/train.parquet data.val_files=${DATA}/val.parquet \
    data.train_batch_size=11 data.max_prompt_length=6144 data.max_response_length=26624 \
    data.filter_overlong_prompts=True data.truncation=error data.return_raw_chat=True \
    +data.apply_chat_template_kwargs.enable_thinking=False \
    actor_rollout_ref.model.path=${base_dir} \
    actor_rollout_ref.model.lora_rank=32 actor_rollout_ref.model.lora_alpha=64 \
    actor_rollout_ref.model.target_modules=all-linear \
    actor_rollout_ref.model.use_remove_padding=True actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.optim.lr=2e-5 \
    actor_rollout_ref.actor.ppo_mini_batch_size=11 actor_rollout_ref.actor.ppo_epochs=1 \
    actor_rollout_ref.actor.use_dynamic_bsz=True actor_rollout_ref.actor.ppo_max_token_len_per_gpu=34000 \
    actor_rollout_ref.actor.use_kl_loss=True actor_rollout_ref.actor.kl_loss_coef=0.01 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.actor.loss_agg_mode=token-mean \
    actor_rollout_ref.rollout.name=vllm actor_rollout_ref.rollout.mode=async \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 actor_rollout_ref.rollout.gpu_memory_utilization=0.5 \
    actor_rollout_ref.rollout.max_model_len=32768 actor_rollout_ref.rollout.n=8 \
    actor_rollout_ref.rollout.temperature=1.0 \
    actor_rollout_ref.rollout.load_format=safetensors actor_rollout_ref.rollout.layered_summon=True \
    actor_rollout_ref.rollout.multi_turn.enable=True \
    actor_rollout_ref.rollout.agent.num_workers=8 \
    actor_rollout_ref.rollout.agent.default_agent_loop=agentic_fvrl \
    actor_rollout_ref.rollout.agent.agent_loop_config_path=configs/verl/agent_loop.yaml \
    actor_rollout_ref.rollout.val_kwargs.n=4 actor_rollout_ref.rollout.val_kwargs.temperature=0.6 \
    actor_rollout_ref.rollout.val_kwargs.do_sample=True \
    trainer.n_gpus_per_node=2 trainer.nnodes=1 trainer.total_training_steps=${STEPS} \
    trainer.test_freq=10 trainer.save_freq=10 trainer.val_before_train=True \
    trainer.project_name=agentic-fvrl trainer.experiment_name=${RUN} \
    'trainer.logger=[console,file]' trainer.default_local_dir=${ckpt_dir} trainer.resume_mode=auto \
    trainer.max_actor_ckpt_to_keep=2 \
    ${EXTRA}" 2>&1 | tee -a "${run_dir}/verl.log"

bash scripts/audit_home.sh check
