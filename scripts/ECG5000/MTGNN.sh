set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

"${PYTHON:-python3}" -B -u run.py \
    --backbone MTGNN \
    --gcn_depth 2 \
    --mtgnn_layers 3 \
    --node_dim 40 \
    --top_k 20 \
    --forecast_dropout 0.3 \
    --seed 101 \
    --seq_len 12 \
    --pred_len 12 \
    --observed_ratio 0.15 \
    --train_subsets 100 \
    --val_subsets 8 \
    --test_subsets 100 \
    --epochs 100 \
    --batch_size 64 \
    --micro_batch 16 \
    --lr 0.001 \
    --weight_decay 0.0001 \
    --clip 5 \
    --inner_lr 0.001 \
    --omega 0.0001 \
    --blocks 3 \
    --dispatcher_width 64 \
    --channels 64 \
    --heads 8 \
    --dropout 0.1 \
    --time_embedding 128 \
    --feature_embedding 16 \
    --diffusion_embedding 128 \
    --graph_embedding 24 \
    --diffusion_steps 1 \
    --beta_start 0.001 \
    --beta_end 0.5 \
    --adapt_steps 2 \
    --pseudo_missing 2 \
    "$@"
