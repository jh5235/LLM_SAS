cd "$(dirname "$0")"
W=$PWD; D="${DATA_ROOT:?set DATA_ROOT to the challenge data folder}"
cd MP-SENet
COMMON=(--data $W/dataset --target_dir $W/dataset/clean_shaped --val_clean "$D/validation/clean" --val_noisy "$D/validation/noisy" \
        --pb_clean $W/pseudo_babble6/clean --pb_noisy $W/pseudo_babble6/noisy --max_steps 40000 --disc_warm 2000 --val_every 2500 --lr 5e-4 --lora_norms 1)
for r in 16 64; do
  python train_ft.py "${COMMON[@]}" --lora $r --out $W/runs/B_lora$r > $W/runs/B_lora$r.log 2>&1
  python inference.py --checkpoint_file $W/runs/B_lora$r/g_best --input_noisy_wavs_dir "$D/validation/noisy" --output_dir $W/final/B_lora$r/val > /dev/null 2>&1
  python inference.py --checkpoint_file $W/runs/B_lora$r/g_best --input_noisy_wavs_dir $W/pseudo_babble6/noisy --output_dir $W/final/B_lora$r/pseudo_babble > /dev/null 2>&1
  python $W/../gpu_kit/eval_pesq.py --data "$D" --out $W/final/B_lora$r/val --csv $W/final/B_lora$r/val.csv
  python $W/../gpu_kit/eval_pesq.py --clean $W/pseudo_babble6/clean --out $W/final/B_lora$r/pseudo_babble --csv $W/final/B_lora$r/pseudo_babble.csv
done
echo ALL_DONE
