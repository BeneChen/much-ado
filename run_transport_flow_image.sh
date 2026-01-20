export HF_ENDPOINT=https://hf-mirror.com
export CUDA_VISIBLE_DEVICES=2


python  examples/train_robomimic.py     task=transport_ph_image     network=chitransformer     optimization.loss_type=flow     log.wandb_mode=online
