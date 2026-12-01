set -e
cd "$(dirname "$0")"
E=../ext/curated
python ../gpu_kit/make_dataset.py --data "${DATA_ROOT:?set DATA_ROOT to the challenge data folder}" --out dataset \
  --ext_noise $E/esc50 $E/vocalsound $E/demand --n 60000 --seg 2.0 --p_ext 0.45 --p_babble 0.2
python make_shaped.py dataset/clean dataset/clean_shaped
echo PREP_DONE
