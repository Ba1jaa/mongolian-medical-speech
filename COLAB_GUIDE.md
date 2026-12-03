# Training on Google Colab, step by step

The notebook is [`notebooks/medical_speech_colab.ipynb`](notebooks/medical_speech_colab.ipynb).
The repository is public, so Colab downloads the code directly (no token needed).

## Part A: On your Mac (5 minutes)

**1. Zip the recordings**
```bash
cd my_data && zip -r ~/Desktop/wavs.zip wavs -x "*.DS_Store"
```

**2. Upload to Google Drive**
1. Open [drive.google.com](https://drive.google.com).
2. In **My Drive**, create a folder named exactly `medical-speech`.
3. Upload `wavs.zip` into it → `My Drive/medical-speech/wavs.zip`.

## Part B: Open Colab

**3. Open the notebook:**
https://colab.research.google.com/github/Ba1jaa/mongolian-medical-speech/blob/main/notebooks/medical_speech_colab.ipynb
Sign in with the same Google account as your Drive. Click **Copy to Drive** so your outputs are kept.

**4. Turn on the GPU:** Runtime → Change runtime type → **T4 GPU** → Save.

## Part C: Run the cells in order

Press ▶ on each cell and wait for it to finish before the next.

| Step | Notebook section | What to do | Time |
|---|---|---|---|
| 5 | 1. GPU check and Google Drive | Allow Drive access. Output must show "Tesla T4". | 1 min |
| 6 | 2. Get the code from GitHub | Run **only the first cell**. Skip "Private repo only". | 30 s |
| 7 | 3. Install packages | Ignore red dependency warnings. | 2–3 min |
| 8 | Hugging Face login | Optional, skip. Common Voice is then skipped; FLEURS + your recordings are used. | – |
| 9 | 4. Put your recordings in place | Should print **117 wav files**; `metadata.csv` 118 lines. | 1 min |
| 10 | 5. Test the text normalizer | Numbers become Mongolian words. | 10 s |
| 11 | 6. Build the dataset | Saved to Drive (`data_asr`). | 10–20 min |
| 12 | 7. Baselines | **Write down WER and CER** for `test` and `medical_test`. | 5–10 min |
| 13 | 8. Quick test | 200 steps, checks that training works. | ~15 min |
| 14 | 8. Full training | The real training. Keep the tab open. | 3–5 h |
| 15 | 9. Evaluate | **Write down the new WER and CER**, compare with step 12. | 5–10 min |
| 16 | 10. TTS | Plays a speech sample. | 1 min |
| 17 | 11. Upload to Hugging Face | Optional, skip. | – |

## Part D: During training

- Keep the browser tab open; Colab disconnects closed or idle tabs.
- `loss` is printed every 25 steps and should go down.
- Every 1000 steps it evaluates and saves a checkpoint to `My Drive/medical-speech/whisper-small-mn/`.

## Part E: If Colab disconnects

Checkpoints are safe on Drive.
1. Runtime → Change runtime type → T4 GPU (if needed).
2. Run sections **1, 2, 3** again.
3. Run the **resume cell** under section 8.

Do **not** run section 6 again; the dataset is already on Drive.

## Part F: After training

1. Download `My Drive/medical-speech/whisper-small-mn/final` to `outputs/whisper-small-mn/final` on your Mac.
2. Test it locally in VS Code (Run and Debug presets 5a / 5c, with the model path changed).
3. Fill in the results table in [PROJECT_PLAN.md](PROJECT_PLAN.md#results-fill-in-after-training).

## Common problems

| Problem | Fix |
|---|---|
| No GPU / `nvidia-smi` fails | Runtime → Change runtime type → T4 GPU, run again from section 1 |
| "Cannot connect to GPU backend" | Free daily limit reached; try again later |
| `FileNotFoundError: wavs.zip` | Path must be exactly `My Drive/medical-speech/wavs.zip` |
| `CUDA out of memory` | Add `--batch 4 --accum 4` to the training command |
| "Common Voice skipped" | Fine; FLEURS + your recordings are used |
