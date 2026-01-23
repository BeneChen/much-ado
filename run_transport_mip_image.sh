export HF_ENDPOINT=https://hf-mirror.com
export CUDA_VISIBLE_DEVICES=3


python  examples/train_robomimic.py     task=transport_ph_state     network=chitransformer     optimization.loss_type=mip     log.wandb_mode=online
