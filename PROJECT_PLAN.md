# Project Plan: Mongolian Medical Speech Recognition and Synthesis

> How to set up and run the code: see [README.md](README.md).
> Every task below links to the file in this repository that does it.

**Status key:** ✅ Done · 🔧 Code ready, not run yet · ⬜ To do

## 1. Project overview

| Item | Description |
|---|---|
| **Project name** | Mongolian Medical Speech: ASR + TTS |
| **Goal** | Build a speech-to-text and text-to-speech system for Mongolian medical use, served as a REST API |
| **Base models** | OpenAI Whisper (ASR), Meta MMS-TTS `facebook/mms-tts-mon` (TTS) |
| **Data** | FLEURS and the project's own recordings (10 speakers planned, 2 recorded); Common Voice optional |
| **Compute** | Google Colab (free T4 GPU), see [notebooks/medical_speech_colab.ipynb](notebooks/medical_speech_colab.ipynb), and an 8 GB Apple Silicon Mac ([train_mac.sh](train_mac.sh)) |
| **Current status** | Pipeline, demo and API done. 2 of 10 speakers recorded (365 files, 23.6 min, all passed QC). Best model v3: WER 26.4%, CER 10.6% on a speaker never used in training. Open: slides, consent records, TTS listening test. |

## 2. Objectives

1. **ASR:** a fine-tuned Whisper model with lower WER/CER than the baseline on a medical test set.
2. **TTS:** clear Mongolian speech that reads medical text correctly, including numbers, doses and units.
3. **Dataset:** about 1.6 hours of checked, consented Mongolian medical speech.
4. **System:** a working API (`/stt`, `/tts`) and a demo.
5. **Report:** results, analysis and limitations.

## 3. Scope

**In scope**
- Mongolian (Khalkha Cyrillic) medical sentences: symptoms, doses, instructions
- Fine-tuning Whisper, using MMS-TTS as it is
- Text normalization (numbers, units, punctuation)
- REST API and demo interface

**Out of scope**
- Real patient data or clinical deployment
- Real-time streaming recognition
- Custom TTS voice (optional, stretch goal)
- Mobile app

## 4. Project files

How the files in this repository map to the work packages below.

```
mongolian-medical-speech/
├── README.md                     setup and run guide
├── PROJECT_PLAN.md               this plan
├── requirements.txt              WP1  Python packages
├── notebooks/
│   └── medical_speech_colab.ipynb WP1, WP3, WP4  runs the pipeline on Colab
├── my_data/                      WP2  own medical speech data
│   ├── sentences.csv / .txt          701 sentences (503 medical)
│   ├── make_plan.py                  assigns sentences to speakers
│   ├── recording_plan.csv            every planned recording (1750)
│   ├── speaker_sheets/spk01-10.txt   printable sheets per speaker
│   ├── consent_form.pdf / .md        consent form
│   ├── speakers.csv                  speaker info, no names
│   ├── record_app.py                 browser recording app
│   ├── check_data.py                 quality check
│   ├── metadata.csv                  recordings that passed QC
│   ├── qc_report.csv                 status of every planned file
│   ├── tools/                        fake audio for testing
│   └── wavs/                         recordings (not in git)
├── mn_text.py                    WP3, WP5  text normalizer
├── 01_prepare_data.py            WP3  builds the dataset
├── 02_eval_asr.py                WP4  WER / CER evaluation
├── 03_finetune_whisper.py        WP4  Whisper fine-tuning
├── 04_transcribe.py              WP4, WP6  transcribe one file
├── 05_tts_baseline.py            WP5  MMS-TTS
├── 06_make_tts_dataset.py        WP5  custom voice dataset (optional)
├── 07_train_tts_vits.py          WP5  custom VITS voice (optional)
├── 08_api_server.py              WP6  REST API /stt, /tts
├── 09_demo.py                    WP6  demo page
├── 10_deploy_space.py            WP6  Hugging Face Space (optional)
├── 11_public_server.py           WP6  demo + API with keys and limits
├── 12_build_lexicon.py           WP4  word list for correction
├── 13_eval_improved.py           WP4  decoding and correction evaluation
├── 14_eval_tts.py                WP5  TTS intelligibility check
├── asr_postprocess.py            WP4  medical-term correction
├── train_mac.sh                  WP4  trains v3 on a Mac
└── REPORT.md                     WP7  final report (draft)
```

Generated folders (not in git): `data/asr/` (dataset), `outputs/` (trained models).

## 5. Work breakdown structure (WBS)

### WP1: Project setup
| ID | Task | Files | Status |
|---|---|---|---|
| 1.1 | Use this repository as the single project folder | whole repo | ✅ |
| 1.2 | Python packages | [requirements.txt](requirements.txt) | ✅ |
| 1.3 | Colab environment and Hugging Face login | [notebooks/medical_speech_colab.ipynb](notebooks/medical_speech_colab.ipynb) | 🔧 |
| 1.4 | Accept the Common Voice terms on Hugging Face | (website) | ⬜ |

### WP2: Data collection
| ID | Task | Files | Status |
|---|---|---|---|
| 2.1 | Write the sentence set (503 medical + 198 conversation and everyday) | [my_data/sentences.csv](my_data/sentences.csv), [sentences.txt](my_data/sentences.txt) | ✅ |
| 2.2 | Medical professional reviews the sentences | [my_data/sentences.csv](my_data/sentences.csv) | ⬜ |
| 2.3 | Make the recording plan (10 speakers, 1750 files) | [my_data/make_plan.py](my_data/make_plan.py), [recording_plan.csv](my_data/recording_plan.csv), [speaker_sheets/](my_data/speaker_sheets/) | ✅ |
| 2.4 | Consent forms signed, speaker info filled in | [my_data/consent_form.pdf](my_data/consent_form.pdf), [speakers.csv](my_data/speakers.csv) | ⬜ To confirm for spk01 and spk02 (speakers.csv is empty) |
| 2.5 | Recording app | [my_data/record_app.py](my_data/record_app.py) | ✅ |
| 2.6 | Record spk01 (301 files, 19.2 min) | `my_data/wavs/` | ✅ |
| 2.7 | Record spk02–spk10 | `my_data/wavs/`, [speaker_sheets/](my_data/speaker_sheets/) | 🔧 spk02: 64 files, 4.4 min · ⬜ spk03–spk10 |
| 2.8 | Quality check and re-recording | [my_data/check_data.py](my_data/check_data.py) → [metadata.csv](my_data/metadata.csv), [qc_report.csv](my_data/qc_report.csv) | ✅ spk01, spk02 · ⬜ others |
| 2.9 | Listen to a 5% sample to confirm audio matches text | [my_data/check_data.py](my_data/check_data.py) `--listen 0.05` | ⬜ |

### WP3: Data preparation
| ID | Task | Files | Status |
|---|---|---|---|
| 3.1 | Text normalizer (numbers, units, punctuation) | [mn_text.py](mn_text.py) | ✅ |
| 3.2 | Merge FLEURS and own data (Common Voice optional) | [01_prepare_data.py](01_prepare_data.py) → `data/asr_v2/` | ✅ 3264 train, 405 validation, 949 test, plus own test sets |
| 3.3 | Hold out whole speakers for testing | [01_prepare_data.py](01_prepare_data.py), `load_custom()` | ✅ spk02 held out (`new_speaker_test`); more speakers needed |

### WP4: ASR model
| ID | Task | Files | Status |
|---|---|---|---|
| 4.1 | Baseline evaluation (original whisper-base) | [02_eval_asr.py](02_eval_asr.py) → `results/baseline_*` | ✅ Original Whisper writes Latin letters or repeats words; see results |
| 4.2 | First fine-tune (spk01 data) | [03_finetune_whisper.py](03_finetune_whisper.py) → `outputs/whisper-small-mn/` | ✅ whisper-base, 1000 steps on Mac (`outputs/whisper-base-mn/final`): val WER 64.1%, CER 21.8%. Colab T4 200-step whisper-small test: WER 67.1%, CER 24.1% |
| 4.3 | Fine-tune whisper-small with own recordings | [03_finetune_whisper.py](03_finetune_whisper.py), [train_mac.sh](train_mac.sh) | ✅ v2 (Colab, 106 own recordings) and v3 (Mac, 290 own recordings) · ⬜ with all 10 speakers |
| 4.4 | Try whisper-medium (if GPU allows) | [03_finetune_whisper.py](03_finetune_whisper.py) | ⬜ |
| 4.5 | Error analysis (drug names, numbers, units) | [02_eval_asr.py](02_eval_asr.py) → `results/*.csv`, [REPORT.md](REPORT.md#5-findings) | 🔧 Drug names hardest; v3 also makes dose errors (500 mg → 5 mg). Not yet measured separately |
| 4.6 | Add more sentences and retrain | [my_data/sentences.csv](my_data/sentences.csv), [extend_plan.py](my_data/extend_plan.py) | ✅ 198 conversation and everyday sentences, v3 · ⬜ more drug names |
| 4.7 | Medical-term correction | [asr_postprocess.py](asr_postprocess.py), [13_eval_improved.py](13_eval_improved.py) | ✅ v2 `medical_test` WER 61.2% → 50.7% |

### WP5: TTS
| ID | Task | Files | Status |
|---|---|---|---|
| 5.1 | MMS-TTS baseline with the normalizer | [05_tts_baseline.py](05_tts_baseline.py), [mn_text.py](mn_text.py) (`tts_text`) | ✅ `facebook/mms-tts-mon`; ө→ѳ and ш→щ mapped (missing from its alphabet) |
| 5.2 | Listening test (MOS, 5–10 listeners, 20 sentences) | (new: MOS sheet) | ⬜ |
| 5.3 | Custom VITS voice (optional) | [06_make_tts_dataset.py](06_make_tts_dataset.py), [07_train_tts_vits.py](07_train_tts_vits.py) | ⬜ Skipped: needs 1+ hour from one speaker |
| 5.4 | Automatic intelligibility check | [14_eval_tts.py](14_eval_tts.py) | ✅ WER 53.8% → 47.9% with slower, steadier settings |
| 5.5 | Natural voice in the demo (OronTTS, own voice) | [15_voice_server.py](15_voice_server.py), [notebooks/my_voice_tts.ipynb](notebooks/my_voice_tts.ipynb) | ✅ Works on the Mac; no listening test yet |

### WP6: System integration
| ID | Task | Files | Status |
|---|---|---|---|
| 6.1 | API with baseline models | [08_api_server.py](08_api_server.py) | ✅ |
| 6.2 | Switch in the fine-tuned ASR model | [08_api_server.py](08_api_server.py) (`ASR_MODEL`) | ✅ `/stt` and `/tts` tested with `outputs/whisper-base-mn/final`; set `ASR_MODEL` to v3 for the final demo |
| 6.3 | Gradio demo page | [09_demo.py](09_demo.py) | ✅ STT (original vs fine-tuned), TTS, results tabs |
| 6.4 | Test with sample medical audio | [04_transcribe.py](04_transcribe.py), [08_api_server.py](08_api_server.py), [09_demo.py](09_demo.py) | ✅ |

### WP7: Documentation and report
| ID | Task | Files | Status |
|---|---|---|---|
| 7.1 | Setup and run guide | [README.md](README.md) | ✅ |
| 7.2 | Fill in the results table | [PROJECT_PLAN.md](#results), [REPORT.md](REPORT.md#4-results) | ✅ v1, v2 and v3 |
| 7.3 | Write the final report | [REPORT.md](REPORT.md) | 🔧 Draft written |
| 7.4 | Prepare the presentation and demo | [09_demo.py](09_demo.py) | 🔧 Demo ready, slides to do |

## 6. Milestones

| # | Milestone | Done when | Status |
|---|---|---|---|
| M1 | **Setup complete** | One project folder, Colab runs | ✅ |
| M2 | **Baseline ready** | Baseline WER/CER recorded, API runs with stock models | ✅ |
| M3 | **Pipeline proven** | First fine-tune finishes end to end | ✅ |
| M4 | **Data collected** | 10 speakers recorded and checked (~1.6 h) | 🔧 2 of 10 speakers, 23.6 min |
| M5 | **Main model trained** | Fine-tuned model beats the baseline on a held-out speaker test | ✅ v3: 26.4% WER on spk02, starting model 49.4% |
| M6 | **TTS evaluated** | MOS score recorded | ⬜ |
| M7 | **System delivered** | Final API and demo work | 🔧 Works; check it once with v3 |
| M8 | **Project closed** | Report and presentation done | 🔧 Report draft + demo done |

**Order of work:** M1 → M2 → M3 → (M4 runs alongside) → M5 → M6 → M7 → M8

## 7. Deliverables

| Deliverable | Format | Files |
|---|---|---|
| Medical speech dataset (private) | WAV + CSV | `my_data/wavs/`, [my_data/metadata.csv](my_data/metadata.csv) |
| Fine-tuned Whisper model | Model files | `outputs/whisper-small-mn-med-mac/final` (v3) |
| Text normalizer | Python | [mn_text.py](mn_text.py) |
| REST API | Python (FastAPI) | [08_api_server.py](08_api_server.py) |
| Demo | Gradio app | [09_demo.py](09_demo.py) |
| Evaluation results | WER/CER table, MOS score | [section 8](#results) |
| Final report | PDF/DOCX | [REPORT.md](REPORT.md) (draft) |

## 8. Success criteria (KPIs)

| Metric | Target | Measured with |
|---|---|---|
| WER on `medical_test` | Clearly lower than the baseline | [02_eval_asr.py](02_eval_asr.py) |
| CER on `medical_test` | Clearly lower than the baseline | [02_eval_asr.py](02_eval_asr.py) |
| Numbers and doses recognized correctly | Measured in the error analysis | [04_transcribe.py](04_transcribe.py) |
| TTS MOS | ≥ 3.5 out of 5 | Listening test |
| Recorded data | ≥ 1.5 hours, 10 speakers, all with consent | [my_data/qc_report.csv](my_data/qc_report.csv), [speakers.csv](my_data/speakers.csv) |
| API | Both endpoints respond correctly | [08_api_server.py](08_api_server.py) |

### Results

WER / CER, lower is better. v2 and v3 use greedy decoding and medical-term correction.

| Model | `medical_test` (11) | `new_speaker_test` (64) | FLEURS test |
|---|---|---|---|
| whisper-base (original) | 2064.2% / 1837.4% | – | 651.9% / 483.8% (100 sentences) |
| v1: whisper-base fine-tuned | 71.6% / 30.1% | – | 63.4% / 22.0% (100 sentences) |
| v2: `whisper-small-mn-med` | 50.7% / 22.6% | 39.7% / 16.1% | 16.2% / 6.0% (50 sentences) |
| **v3: `whisper-small-mn-med-mac`** | **40.3% / 20.5%** | **26.4% / 10.6%** | 17.2% / 6.8% (50 sentences) |

Over 100% = the original model invents repeated text; 54 of 100 of its outputs were in Latin letters.
`medical_test` is very small, so `new_speaker_test` is the better guide. Details: [REPORT.md](REPORT.md#4-results).

**Validation during the first runs (spk01, first 117 recordings):**

| Model | Where | Steps | WER `validation` | CER `validation` |
|---|---|---|---|---|
| whisper-small (quick test) | Colab T4 | 200 | 67.1% | 24.1% |
| whisper-base fine-tuned | Mac (MPS) | 250 | 71.4% | 24.7% |
| whisper-base fine-tuned | Mac (MPS) | 500 | 68.0% | 23.3% |
| whisper-base fine-tuned | Mac (MPS) | 750 | 65.2% | 22.9% |
| whisper-base fine-tuned | Mac (MPS) | 1000 | **64.1%** | **21.8%** |

## 9. Risks and mitigation

| Risk | Impact | Likelihood | Mitigation |
|---|---|---|---|
| Not enough speakers recorded | High | Medium | `record_app.py --share` for remote recording, phone sheets in `speaker_sheets/` |
| Colab disconnects or runs out of GPU | Medium | High | Save checkpoints to Drive, use `--batch 4 --accum 4`, Kaggle as a backup |
| Small test set gives noisy results | Medium | High | Hold out whole speakers (task 3.3), report CER too |
| Common Voice access fails | Low | Low | FLEURS still works |
| Whisper hallucinates on short clips | Medium | Medium | `check_data.py` removes clips that are too short or silent |
| Custom TTS takes too long | Low | High | Keep it optional, use MMS as the main TTS |
| Privacy leak of recordings | High | Low | No names, [.gitignore](.gitignore) excludes `my_data/wavs/`, never upload to public repos |

## 10. Resources

| Resource | Purpose |
|---|---|
| Google Colab T4 GPU | Training and evaluation |
| Google Drive | Storing data, checkpoints and models |
| Hugging Face account | Datasets and pretrained models |
| 10 volunteer speakers | Recordings |
| Medical professional | Reviewing sentences |
| 5–10 listeners | TTS MOS test |

## 11. Ethics and privacy

- Every speaker must sign [the consent form](my_data/consent_form.pdf), and [speakers.csv](my_data/speakers.csv) stores no names.
- No real patient data is used.
- Recordings are never uploaded to public platforms ([.gitignore](.gitignore) keeps them out of git).
- The system is only an aid: a person must check every transcribed dose and diagnosis.
