#!/usr/bin/env bash
# Independent Fourth experiment. Never resume a baseline run or rewrite its cache.
set -euo pipefail

die() { echo "[exp3] $*" >&2; exit 2; }
(( $# >= 4 )) || die "Usage: bash train_sft_exp3.sh pilot|full MCORE_MODEL TRAIN_CACHE NEW_OUTPUT [--gpu-ids 0,1,2,3,4,5,6,7] [--micro-batch-size 1|2]"
mode="$1"; model="$2"; cache="$3"; out="$4"
shift 4
here="$(cd -- "$(dirname -- "$0")" && pwd)"
gpu_ids="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
micro=2
while (( $# )); do
  (( $# >= 2 )) || die "缺少参数值 $1"
  case "$1" in
    --gpu-ids) gpu_ids="$2" ;;
    --micro-batch-size) micro="$2" ;;
    *) die "未知参数 $1" ;;
  esac
  shift 2
done
[[ "$gpu_ids" =~ ^[0-9]+(,[0-9]+){7}$ ]] || die "需要指定八张 GPU"
[[ "$(tr ',' '\n' <<< "$gpu_ids" | sort -nu | wc -l)" -eq 8 ]] || die "GPU 编号重复"
[[ "$micro" == 1 || "$micro" == 2 ]] || die "micro batch 仅支持 1 或 2"
case "$mode" in
  pilot) global_batch=64; schedule=(--train_iters 3 --save_interval 3 --log_interval 1) ;;
  full) global_batch=2992; schedule=(--max_epochs 1 --save_interval 50 --log_interval 5) ;;
  *) die "请选择 pilot 或 full" ;;
esac
[[ -d "$model" && -d "$cache" ]] || die "需要 MCore 基座目录及现成的 train.cache"
for name in fourth_cache.json state.json dataset_info.json tokens.txt check.jsonl; do
  [[ -f "$cache/$name" ]] || die "缺少 $cache/$name"
done
[[ -n "$out" && ! -e "$out" && ! -L "$out" ]] || die "请指定一个全新的输出目录，已有目录不会覆盖"
out="$(realpath -m -- "$out")"
case "$out/" in
  "$(realpath -- "$model")/"*|"$(realpath -- "$cache")/"*) die "不能把输出写进模型或缓存" ;;
esac
export CUDA_VISIBLE_DEVICES="$gpu_ids" ENABLE_AUDIO_OUTPUT=0 PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
unset OMNICOMMIT_REQUIRE_HISTORY OMNICOMMIT_PACKED_NO_FLASH OMNICOMMIT_SFT_ATTENTION_COMPAT
history=()
if grep -Eq '"intervention_rows"[[:space:]]*:[[:space:]]*[1-9]' "$cache/fourth_cache.json"; then
  export OMNICOMMIT_REQUIRE_HISTORY=1
  history=(--strict true)
fi
python3 "$here/check_sft.py" "$cache/check.jsonl" --rows 2 --tokens-file "$cache/tokens.txt" \
  --framework --cache-manifest "$cache/fourth_cache.json"
mkdir -p -- "$(dirname -- "$out")"
mkdir -- "$out"
echo "[exp3] $mode | GPUs=$gpu_ids | cache=$cache | output=$out"
echo "[exp3] micro_batch_size=$micro | global_batch_size=$global_batch"
# freeze_aligner limits LoRA targets. Full audio projections are explicit modules_to_save.
python3 -m torch.distributed.run \
  --nproc_per_node 8 --nnodes 1 --master_port "${EXP3_MASTER_PORT:-29683}" \
  --module swift.cli._megatron.sft \
  --load "$model" --cached_dataset "$cache" "${history[@]}" \
  --external_plugins "$here/omnicommit_exp3_plugin.py" \
  --template omnicommit_fourth_qwen3_omni --new_special_tokens "$cache/tokens.txt" \
  --train_type lora --lora_rank 32 --lora_alpha 128 --target_modules all-linear \
  --freeze_llm false --freeze_vit true --freeze_aligner true \
  --modules_to_save word_embeddings output_layer thinker.audio_tower.proj1 thinker.audio_tower.proj2 \
  --loss_scale default --sequence_parallel true --attention_backend flash \
  --packing true --padding_free true --max_length 4096 --packing_length 4096 \
  --load_from_cache_file false --split_dataset_ratio 0 --expert_model_parallel_size 2 \
  --moe_permute_fusion true --moe_grouped_gemm true \
  --moe_shared_expert_overlap true --moe_aux_loss_coeff 1e-3 \
  --micro_batch_size "$micro" --global_batch_size "$global_batch" "${schedule[@]}" \
  --recompute_granularity full --recompute_method uniform --recompute_num_layers 1 \
  --finetune true --cross_entropy_loss_fusion false \
  --lr 1e-4 --lr_warmup_fraction 0.05 --min_lr 1e-5 \
  --save "$out" --add_version false --save_safetensors true --merge_lora false \
  --eval_interval 1000000 --vit_gradient_checkpointing true \
  --num_workers 8 --dataset_num_proc 8 --no_save_optim true --no_save_rng true
[[ -s "$out/exp3_verified.json" ]] || die "未取得实验三检查点验证结果，请检查插件及保存日志"
echo "[exp3] $mode 完成，已验证 $out/exp3_verified.json"
