cd "$(dirname "$0")"
W=$PWD; D="${DATA_ROOT:?set DATA_ROOT to the challenge data folder}"
until grep -q PREP_DONE prep.log; do grep -q -i "error\|Traceback" prep.log && { echo PREP_FAILED; exit 1; }; sleep 30; done
cd MP-SENet
COMMON=(--data $W/dataset --val_clean "$D/validation/clean" --val_noisy "$D/validation/noisy" \
        --pb_clean $W/pseudo_babble6/clean --pb_noisy $W/pseudo_babble6/noisy --max_steps 40000 --disc_warm 2000 --val_every 2500)
python train_ft.py "${COMMON[@]}" --target_dir $W/dataset/clean_shaped --out $W/runs/B_shaped > $W/runs/B_shaped.log 2>&1
python train_ft.py "${COMMON[@]}" --out $W/runs/A_clean > $W/runs/A_clean.log 2>&1
for r in B_shaped A_clean; do
  python inference.py --checkpoint_file $W/runs/$r/g_best --input_noisy_wavs_dir "$D/validation/noisy" --output_dir $W/final/$r/val > /dev/null 2>&1
  python inference.py --checkpoint_file $W/runs/$r/g_best --input_noisy_wavs_dir $W/pseudo_babble6/noisy --output_dir $W/final/$r/pseudo_babble > /dev/null 2>&1
  python $W/../gpu_kit/eval_pesq.py --data "$D" --out $W/final/$r/val --csv $W/final/$r/val.csv
  python $W/../gpu_kit/eval_pesq.py --clean $W/pseudo_babble6/clean --out $W/final/$r/pseudo_babble --csv $W/final/$r/pseudo_babble.csv
done
echo ALL_DONE
