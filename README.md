# Mongolian Medical Speech Recognition (ASR) and Speech Synthesis (TTS)

Speech-to-text and text-to-speech for Mongolian medical systems. The project fine-tunes Whisper on public Mongolian speech plus our own medical recordings, tests it on held-out sentences and a second speaker, and serves it as a REST API.

**Best result:** 26.4% word error rate (10.6% character error rate) on 64 clips from a speaker never used in training. See [Results](#results) and the full [REPORT.md](REPORT.md).

> Internship prototype, not for clinical use. The model still gets some drug names and doses wrong, so a person must check every transcript.

```
Own medical recordings (my_data/wavs)  +  FLEURS  (+ Common Voice, optional)
   -> text normalization (mn_text.py)
   -> baseline evaluation (WER / CER)
   -> fine-tune Whisper                  -> evaluate on medical_test
   -> Mongolian TTS (Meta MMS)
   -> FastAPI server (/stt, /tts)
```

**Project plan:** objectives, work packages, milestones, KPIs and risks are in [PROJECT_PLAN.md](PROJECT_PLAN.md).
**Train on Google Colab:** step-by-step guide in [COLAB_GUIDE.md](COLAB_GUIDE.md).
**Use the public API in your app:** [API_GUIDE.md](API_GUIDE.md) · **Host it free 24/7:** [deploy/oracle/README.md](deploy/oracle/README.md).

**Contents**
1. [What has been done](#1-what-has-been-done)
2. [Project structure](#2-project-structure)
3. [Setup](#3-setup)
4. [How to record data](#4-how-to-record-data)
5. [How to run the code](#5-how-to-run-the-code)
6. [How my recordings are used](#6-how-my-recordings-are-used)
7. [Next steps](#7-next-steps)
8. [Privacy](#8-privacy)
9. [Troubleshooting](#9-troubleshooting)

---

## 1. What has been done

| Part | Status |
|---|---|
| Pipeline code (data prep, evaluation, Whisper fine-tune, transcription, TTS, API) | Done (`01_` to `14_` scripts) |
| Mongolian text normalizer: numbers, units (мг, мл…), punctuation | Done (`mn_text.py`) |
| Sentence set: **701 sentences** (503 medical in 7 categories + 198 conversation and everyday) | Done (`my_data/sentences.csv`) |
| Recording plan: 10 speakers, **1750 files** | Done (`my_data/recording_plan.csv`, `speaker_sheets/`) |
| Bilingual consent form | Done (`my_data/consent_form.pdf`) |
| Browser recording app and quality-check script | Done (`record_app.py`, `check_data.py`) |
| **Recordings, spk01: 301 files, all passed the quality check, 19.2 min** | Done, used for training (11 held out) |
| **Recordings, spk02: 64 files, all passed the quality check, 4.4 min** | Done, used only for testing |
| Recordings, spk03–spk10 | Not recorded yet (marked `missing` in `qc_report.csv`) |
| Colab notebook that runs the whole ASR pipeline on a free GPU | Done (`notebooks/medical_speech_colab.ipynb`) |
| Whisper fine-tuning: three models (v1, v2, v3) | Done, see the results below |
| Medical-term correction of the transcripts | Done (`asr_postprocess.py`) |
| Demo page and public API server | Done (`09_demo.py`, `11_public_server.py`) |
| Final report | Draft in [REPORT.md](REPORT.md) |
| TTS listening test (MOS) | Not done |

### Results

WER / CER, lower is better. v2 and v3 use greedy decoding and medical-term correction.

| Model | `medical_test` (11) | `new_speaker_test` (64) | FLEURS |
|---|---|---|---|
| `whisper-base` (original) | 2064.2% / 1837.4% | – | 651.9% / 483.8% (100) |
| v1 `whisper-base-mn` | 71.6% / 30.1% | – | 63.4% / 22.0% (100) |
| v2 `whisper-small-mn-med` | 50.7% / 22.6% | 39.7% / 16.1% | 16.2% / 6.0% (50) |
| **v3 `whisper-small-mn-med-mac`** | **40.3% / 20.5%** | **26.4% / 10.6%** | 17.2% / 6.8% (50) |

The number of clips is in brackets; the FLEURS columns use different sample sizes, so v1 is not directly comparable there.
Values over 100% mean the model invented repeated text.

---

## 2. Project structure

| File | What it does |
|---|---|
| `requirements.txt` | Python packages |
| `mn_text.py` | Mongolian text normalization, shared by ASR and TTS |
| `01_prepare_data.py` | Downloads FLEURS + Common Voice, adds my recordings, cleans text, saves the dataset |
| `02_eval_asr.py` | Computes WER and CER for any ASR model on any split |
| `03_finetune_whisper.py` | Fine-tunes Whisper on Mongolian |
| `04_transcribe.py` | Transcribes one audio file |
| `05_tts_baseline.py` | Mongolian TTS with Meta MMS (`facebook/mms-tts-mon`) |
| `06_make_tts_dataset.py` | Turns single-speaker recordings into a TTS dataset (optional) |
| `07_train_tts_vits.py` | Trains a custom VITS voice with Coqui TTS (optional) |
| `08_api_server.py` | Basic REST API: `/stt` and `/tts` |
| `09_demo.py` | Gradio demo page |
| `10_deploy_space.py` | Deploys the demo to a Hugging Face Space (optional) |
| `11_public_server.py` | Demo and REST API in one server, with API keys and limits |
| `12_build_lexicon.py`, `asr_postprocess.py`, `lexicon/` | Medical-term correction and its word lists |
| `13_eval_improved.py` | Evaluates decoding settings and correction |
| `14_eval_tts.py` | TTS intelligibility check |
| `15_voice_server.py` | TTS in your own voice, used by the demo |
| `start_demo.command` | Starts the voice and the demo together (Mac, double-click) |
| `train_mac.sh` | Trains and evaluates v3 on an 8 GB Mac |
| `notebooks/medical_speech_colab.ipynb` | Runs everything on Google Colab |
| **`my_data/`** | **My own medical speech data** |
| `my_data/sentences.csv` / `.txt` | The 701 sentences |
| `my_data/make_plan.py` | Assigns sentences to speakers, writes `recording_plan.csv` and `speaker_sheets/` |
| `my_data/recording_plan.csv` | File name, text and speaker for every planned recording |
| `my_data/speaker_sheets/spkXX.txt` | Printable sentence list per speaker (for phone recording) |
| `my_data/record_app.py` | Browser recording app (Gradio) |
| `my_data/check_data.py` | Quality check; writes `metadata.csv` and `qc_report.csv` |
| `my_data/metadata.csv` | `path,text` for every recording that passed (what training reads) |
| `my_data/qc_report.csv` | Status of every planned file: `ok`, `missing`, `too_short`, … |
| `my_data/speakers.csv` | Speaker info, no names |
| `my_data/wavs/` | The recordings (`spk01_0001.wav` …), 16 kHz mono. Not in git. |
| `my_data/tools/` | Generates fake test audio into `test_wavs/` to test the pipeline |

---

## 3. Setup

### Option A: Google Colab (recommended, free GPU)
1. Open `notebooks/medical_speech_colab.ipynb` in Colab.
2. Runtime → Change runtime type → **T4 GPU**.
3. On your Mac, zip the recordings (`my_data/wavs` → `wavs.zip`) and upload the zip to Google Drive at `MyDrive/medical-speech/wavs.zip`.
4. Run the cells from top to bottom. The notebook installs packages, unzips the wavs into `my_data/wavs`, runs the quality check, prepares data, evaluates the baseline, fine-tunes, and evaluates again. Datasets, checkpoints and the final model are saved to Google Drive, so a disconnect does not lose the work.

### Option B: your own machine (NVIDIA GPU with 16 GB+, or an Apple Silicon Mac with `train_mac.sh`)
```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
huggingface-cli login            # token from huggingface.co/settings/tokens
```
On macOS install ffmpeg with `brew install ffmpeg`; on Linux use `sudo apt install ffmpeg`.

### Accept the Common Voice terms
Open https://huggingface.co/datasets/mozilla-foundation/common_voice_17_0 while logged in and click **Agree**. Without this Common Voice is skipped; FLEURS still works.

---

## 4. How to record data

All commands in this section run inside `my_data/`:
```bash
cd my_data
pip install gradio soundfile numpy scipy
```

### Step 1: Check the sentences and make the plan
The sentences are in `sentences.csv`. Have a native speaker (ideally a medical professional) check them. Then create the plan:
```bash
python make_plan.py --speakers 10 --reads 2
```
Each speaker gets about 117 sentences; every non-shared sentence is read by 2 speakers. For more audio, use more speakers or `--reads 3`.

### Step 2: Consent
Print `consent_form.pdf`, have each speaker sign it, give them an ID (`spk01`, `spk02`, …) and fill in `speakers.csv` (gender, age group, region, device; no names).

### Step 3: Record
```bash
python record_app.py            # opens http://127.0.0.1:7860
python record_app.py --share    # temporary public link, so a speaker can record on their own phone or laptop
```
In the app:
1. Pick your speaker ID and press **Record**. The sentence appears.
2. Read it, press **Stop**, then press play and listen.
3. Good → **Save and next**. The file is saved as `wavs/spkXX_NNNN.wav` (16 kHz mono).
   Bad → **Delete and record again**.
4. **Previous** goes back to listen to or delete a saved sentence. Progress is saved, so you can stop and continue later.

Tips: quiet room, same microphone, 15–30 cm from the mouth, read the text exactly as written.

**Phone alternative:** record with any voice-recorder app using `speaker_sheets/spkXX.txt`, name each file exactly as in the sheet, convert to WAV and put it in `wavs/`.

### Step 4: Quality check
```bash
python check_data.py --listen 0.05
```
This checks every planned file (exists, 1–15 s, not silent, not clipped) and writes:
- `metadata.csv`: only the files that passed. Training reads this.
- `qc_report.csv`: status for every file.

Re-record anything marked `too_short`, `too_long`, `silent_or_very_quiet` or `clipped`. Listen to the files it lists (5% here) to make sure the audio matches the text. If a speaker said something different, fix the text in `recording_plan.csv` and run the check again.

### Testing without real recordings
```bash
python tools/make_dummy_wavs.py --n 30         # fake audio into test_wavs/
python check_data.py --wav_dir test_wavs
```
Delete `test_wavs/` afterwards and run `python check_data.py` again so `metadata.csv` only lists real recordings.

---

## 5. How to run the code

Run these from the project root (not `my_data/`). On Colab the notebook does steps 1–4 for you.

### Step 1: Test the text normalizer
```bash
python mn_text.py
```
Numbers and units should become Mongolian words, e.g. `5 мг` → `тав миллиграмм`.

### Step 2: Prepare the dataset (public data + my recordings)
```bash
python 01_prepare_data.py --out data/asr --custom_csv my_data/metadata.csv --custom_dir my_data/wavs
```
Creates the splits `train`, `validation`, `test` and `medical_test`.

### Step 3: Baseline (before training)
```bash
python 02_eval_asr.py --model openai/whisper-small --data data/asr --split test
python 02_eval_asr.py --model openai/whisper-small --data data/asr --split medical_test
```
Write down the WER and CER. The fine-tuned model has to beat these.

### Step 4: Fine-tune Whisper
```bash
python 03_finetune_whisper.py --data data/asr --out outputs/whisper-small-mn
```
- Default: 4000 steps, effective batch 16, learning rate 1e-5. Several hours on a T4.
- Progress: `tensorboard --logdir outputs/whisper-small-mn`
- Out of memory: `--batch 4 --accum 4`
- The final model is saved to `outputs/whisper-small-mn/final`.
- **To reproduce v3 on an Apple Silicon Mac**, run `./train_mac.sh` instead (400 steps, about 1 hour). It saves to `outputs/whisper-small-mn-med-mac/final` and runs the evaluation.

### Step 5: Evaluate and transcribe
```bash
python 02_eval_asr.py --model outputs/whisper-small-mn/final --data data/asr --split test
python 02_eval_asr.py --model outputs/whisper-small-mn/final --data data/asr --split medical_test
python 04_transcribe.py --model outputs/whisper-small-mn/final --audio my_data/wavs/spk01_0001.wav
```

### Step 6: Text-to-speech
```bash
python 05_tts_baseline.py --text "Өвчтөнд өдөрт 2 удаа 5 мг өгнө" --out hello.wav
```

### Step 7: API server
```bash
export ASR_MODEL=outputs/whisper-small-mn-med-mac/final
export TTS_MODEL=facebook/mms-tts-mon
uvicorn 08_api_server:app --host 0.0.0.0 --port 8000
```
Test it:
```bash
curl -F "file=@my_data/wavs/spk01_0001.wav" http://localhost:8000/stt
curl -X POST http://localhost:8000/tts -H "Content-Type: application/json" \
     -d '{"text":"Өдөрт 2 удаа 5 мг"}' --output out.wav
```
Interactive docs: http://localhost:8000/docs

### Step 8: Demo for presentations
```bash
python 09_demo.py        # open http://127.0.0.1:7860
```
Three tabs: **Speech → Text** (record or pick a medical test recording; shows the original and the fine-tuned Whisper side by side, with WER/CER), **Text → Speech** (type Mongolian medical text and listen), **Results** (the WER/CER table from `results/*.log`). The demo uses v3 when its folder exists; set `ASR_MODEL` to use another model. Write-up: [REPORT.md](REPORT.md).

### Your own voice in the demo (default when set up)
`15_voice_server.py` reads text in a voice copied from one 6–10 second recording ([OronTTS](https://huggingface.co/btsee/oron-tts), CC-BY-4.0). Try your voice first in `notebooks/my_voice_tts.ipynb`. Save the recording as `my_voice/ref.wav`, then on a Mac double-click `start_demo.command`: it installs everything the first time and starts the demo. By hand (setup is at the top of the script):
```bash
.venv-voice/bin/python 15_voice_server.py                                   # terminal 1
python 09_demo.py                                                           # terminal 2
```
Choose the voice in the **Listen** tab. **Fast** uses 12 steps instead of 32; sentences already made in best quality are reused. `my_voice/` is private and not in git. `PUBLIC=1 ./start_demo.command` makes a public link that also uses this voice: anyone with the link can make it say anything, so stop the demo when you are done.

### Optional: custom TTS voice
Needs 1+ hours from a single speaker. Put the recordings in `my_voice/raw/` with `my_voice/metadata.csv` (`path,text`), then:
```bash
python 06_make_tts_dataset.py --csv my_voice/metadata.csv --wav_dir my_voice/raw --out data/tts
pip install coqui-tts             # in a separate virtual environment
python 07_train_tts_vits.py --data data/tts --out outputs/vits-mn
```

---

## 6. How my recordings are used

| Step | Code | What happens to `my_data/wavs/` |
|---|---|---|
| Record | `my_data/record_app.py` | Saves each sentence as `wavs/spkXX_NNNN.wav` |
| Check | `my_data/check_data.py` | Checks every file; passed files go into `metadata.csv` |
| Prepare | `01_prepare_data.py`, `load_custom()` | The 11 files in `my_data/medical_test_files.txt` become **`medical_test`**; all recordings of **spk02** become **`new_speaker_test`** (a voice never heard in training); the rest go into **`train`** together with FLEURS (and Common Voice if you have access) |
| Train | `03_finetune_whisper.py` | Trains on the `train` split, which includes my recordings |
| Evaluate | `02_eval_asr.py --split medical_test` / `--split new_speaker_test` | Measures WER/CER on the held-out recordings, before and after fine-tuning |

Other recordings of the `medical_test` sentences are left out of `train`. `new_speaker_unseen` is the part of `new_speaker_test` whose sentences are not in `train` either: a new voice *and* new sentences, the fairest test. `--test_speakers spk02,spk03` holds out more voices. The recordings are **not** used for TTS: `06_make_tts_dataset.py` reads `my_voice/raw/` instead.

---

## 7. Next steps

1. Record more speakers, especially drug names and doses, and hold out 1–2 whole speakers for testing.
2. Measure errors in drug names, numbers and units separately.
3. Retrain the full `whisper-small` on Colab with all recordings.
4. Have a medical professional review the sentences.
5. TTS listening test (MOS).

---

## 8. Privacy

- Every speaker must sign the consent form before recording; `speakers.csv` has no names.
- `.gitignore` keeps `wavs/*.wav` and signed forms out of git. Never upload the recordings to GitHub or Hugging Face.
- No real patient data is used.
- The system is an aid; a human must check transcribed doses and diagnoses.

---

## 9. Troubleshooting

| Problem | Fix |
|---|---|
| `trust_remote_code` or dataset script error | Keep `datasets<4.0` (already in `requirements.txt`) |
| Common Voice 401/403 | `huggingface-cli login` and accept the dataset terms |
| CUDA out of memory | Lower `--batch`, raise `--accum` |
| Record app does not hear the mic | Allow microphone access in the browser; with `--share` use the https link |
| `check_data.py` says `missing` | That speaker has not recorded yet, or the file name does not match `recording_plan.csv` |
| Whisper repeats words / hallucinates | More data; remove silent or very short clips |
| mp3 cannot be read | Install ffmpeg |

The previous, longer guide is kept in `README_old.md`.
