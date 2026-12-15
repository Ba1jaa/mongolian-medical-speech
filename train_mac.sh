#!/bin/zsh
# Train whisper-small on an 8 GB Mac (decoder only), then evaluate. Takes a few hours.
#
#   ./train_mac.sh            # full run (400 steps, ~1 h on an 8 GB M-series Mac)
#   ./train_mac.sh test       # 5-minute check of memory and speed (10 steps)
#
# Stops the demo and the recording app first (they need the memory); restart them afterwards.
# Keep the Mac plugged in with the lid open. Log: results/train_mac.log
set -e
setopt NULL_GLOB  # a glob with no matches expands to nothing (zsh errors otherwise)
cd "$(dirname "$0")"
PY=.venv/bin/python
export PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONUNBUFFERED=1
OUT=outputs/whisper-small-mn-med-mac
STEPS=400; EVAL=200  # best at step 400; 800 ran out of memory after ~650 on 8 GB
if [[ "$1" == "test" ]]; then OUT=outputs/whisper-mac-test; STEPS=10; EVAL=10; fi

echo "Stopping demo and recording app to free memory..."
pkill -f 09_demo.py || true
pkill -f record_app.py || true
sleep 3

echo "1/3 Quality check and dataset (includes your newest recordings)"
(cd my_data && ../$PY check_data.py | tail -3)
$PY 01_prepare_data.py --out data/asr_v2 --custom_csv my_data/metadata.csv --custom_dir my_data/wavs \
    2>&1 | grep -E "Own recordings|utterances|Saved"

echo "2/3 Training $STEPS steps -> $OUT"
caffeinate -dimsu $PY 03_finetune_whisper.py --model Blgn94/whisper-small-mn-v3 --data data/asr_v2 --out $OUT \
    --freeze_encoder --steps $STEPS --batch 1 --accum 8 --lr 1e-5 --warmup 30 \
    --eval_steps $EVAL --eval_samples 30 --repeat_custom 5 --augment

echo "3/3 Evaluation"
rm -f results/raw_${OUT//\//_}_final_*.json   # cached outputs of an older run of this model
for split in medical_test new_speaker_test new_speaker_unseen; do
  echo "== $split"
  $PY 13_eval_improved.py --model $OUT/final --data data/asr_v2 --split $split --settings greedy 2>/dev/null | grep "^|" | head -2
done
$PY 13_eval_improved.py --model $OUT/final --data data/asr_v2 --split test --max_samples 50 --settings greedy 2>/dev/null \
    | grep "^|" | head -2 | sed 's/^/FLEURS 50: /'
echo "Done. Model: $OUT/final"
