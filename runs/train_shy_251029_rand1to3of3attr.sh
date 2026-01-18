. path.sh
devices=$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l)
accelerate launch --mixed_precision=bf16 --num_processes=$devices --main_process_port=12345 \
    vibevoice/finetune/train_vibevoice.py \
    --dataloader_num_workers 4 \
    --model_name_or_path vibevoice/VibeVoice-1.5B \
    --train_jsonl data/manifest/shy_251029/data.jsonl \
    --text_column_name text \
    --audio_column_name audio \
    --voice_prompts_column_name audio \
    --output_dir exp/shy_251029_rand1to3of3attr \
    --per_device_train_max_samples 12 \
    --per_device_train_max_tokens 8192 \
    --gradient_accumulation_steps 1 \
    --learning_rate 3e-5 \
    --num_train_epochs 10 \
    --logging_steps 100 \
    --save_steps 10000 \
    --eval_steps 10000 \
    --report_to wandb \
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
    --max_grad_norm 0.8 \
    --speaker_min_attrs 1 \
    --speaker_max_attrs 3
    # --resume_from_checkpoint ./vibevoice_generation_emilia/checkpoint-10 \
