set -x

read -r -d '' training_commands <<EOF
openrlhf.cli.train_sft \
   --max_len 4096 \
   --dataset /net/scratch2/machiavellm/IPD_Eval/ipd_sft_data/ipd_sft_data_train.jsonl \
   --eval_dataset /net/scratch2/machiavellm/IPD_Eval/ipd_sft_data/ipd_sft_data_test.jsonl \
   --input_key prompt \
   --output_key target \
   --save_hf_ckpt \
   --train_batch_size 128 \
   --micro_train_batch_size 2 \
   --max_samples 500000 \
   --pretrain Qwen/Qwen3-8B \
   --save_path /net/scratch2/machiavellm/OpenRLHF/examples/checkpoint/qwen3-8b-sft \
   --ckpt_path /net/scratch2/machiavellm/OpenRLHF/examples/checkpoint/qwen3-8b-sft \
   --save_steps 50 \
   --eval_steps 50 \
   --logging_steps 1 \
   --zero_stage 2 \
   --max_epochs 3 \
   --bf16 \
   --flash_attn \
   --learning_rate 2e-5 \
   --gradient_checkpointing \
   --packing_samples \
   --ds_tensor_parallel_size 4 \
   --use_wandb $WANDB_API_KEY \
   --wandb_project "OpenRLHF-IPD-Qwen3-8B-SFT" 
EOF

if [[ ${1} != "slurm" ]]; then
    deepspeed --module $training_commands
fi