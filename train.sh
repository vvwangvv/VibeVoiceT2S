port=35505

RANK=${MY_POD_NAME##*-}
uid=${ARNOLD_TRIAL_ID}

echo "[RANK $RANK] Starting training with trial ID: $uid"

if [ $RANK -eq 0 ]; then
  echo ${MY_HOST_IP} > .$uid
  master_ip=${MY_HOST_IP}
  echo "[RANK $RANK] Master node IP written to file .$uid"
else
  while [ ! -f .$uid ]; do
    echo "[RANK $RANK] Waiting for master node to write its IP..."
    sleep 1
  done
  master_ip=$(cat .$uid)
fi

echo "[RANK $RANK] Master IP is $master_ip; run with ${ARNOLD_APPLIED_GPU_NUM} GPUs, number of machines: ${ARNOLD_WORKER_NUM}"
echo "port=$port; config using $conf"

devices=$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l)
accelerate launch 
    --mixed_precision=bf16 \
    --machine_rank $RANK \
    --main_process_ip ${master_ip} \
    --main_process_port $port \
    --num_machines ${ARNOLD_WORKER_NUM} \
    --num_processes ${ARNOLD_APPLIED_GPU_NUM} \
    vibevoice/finetune/train_vibevoice.py \
    --dataloader_num_workers 4 \
    --model_name_or_path vibevoice/VibeVoice-1.5B \
    --train_jsonl data/manifest/v1/emilia_en/train.jsonl \
    --text_column_name text \
    --audio_column_name audio \
    --voice_prompts_column_name audio \
    --output_dir exp/debug \
    --per_device_train_max_samples 16 \
    --per_device_train_max_tokens 8192 \
    --gradient_accumulation_steps 1 \
    --learning_rate 3e-5 \
    --num_train_epochs 10 \
    --logging_steps 10 \
    --save_steps 10000 \
    --eval_steps 10000 \
    --report_to none \
    --gradient_checkpointing True \
    --remove_unused_columns False \
    --train_connectors True \
    --bf16 True \
    --do_train \
    --gradient_clipping \
    --gradient_checkpointing False \
    --ddpm_batch_mul 4 \
    --diffusion_loss_weight 1 \
    --train_diffusion_head True \
    --ce_loss_weight 1 \
    --voice_prompt_drop_rate 1.0 \
    --lr_scheduler_type constant \
    --warmup_ratio 0 \
    --max_grad_norm 0.8
    # --resume_from_checkpoint ./vibevoice_generation_emilia/checkpoint-10 \
