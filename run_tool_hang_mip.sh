export HF_ENDPOINT=https://hf-mirror.com
export CUDA_VISIBLE_DEVICES=0

python  examples/train_robomimic.py     task=tool_hang_ph_image     network=chitransformer     optimization.loss_type=mip     log.wandb_mode=online
