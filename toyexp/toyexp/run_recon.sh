cd /root/much-ado-about-noising/toyexp/toyexp

MODES=(
  regression
  flow
  straight_flow
  mip
  mip_one_step_integrate
)

for MODE in "${MODES[@]}"; do
  echo "===== Running recon experiment: mode=${MODE} ====="

  python -m toyexp.scripts.train_recon \
    --config toyexp/configs/config_recon.yaml \
    experiment.mode=${MODE} \
    training.loss_type=l2
done
