# Mongolian Medical Speech Recognition and Synthesis — Internship Report (draft)

> Internship: 2026-10-25 to 2026-12-25 · Code: this repository · Plan: [PROJECT_PLAN.md](PROJECT_PLAN.md)

## 1. Goal

Build a prototype that (1) turns Mongolian medical speech into text and (2) reads Mongolian
medical text aloud, served through a REST API and a demo web page.

## 2. Data

| Source | Use | Size |
|---|---|---|
| Google FLEURS (Mongolian) | general speech, train / validation / test | ~2,970 train, 405 validation, 949 test clips |
| Own recordings, speaker spk01 | medical vocabulary, doctor-patient conversation, everyday speech | 301 clips: 290 train (v3), 11 held-out `medical_test` |
| Recordings, speaker spk02 (second person) | test only, never trained | 64 clips |
| Sentence list | text for recordings | 701 sentences: 503 medical + 198 conversation/everyday ([my_data/sentences.csv](my_data/sentences.csv)) |

All own recordings passed the quality check ([my_data/check_data.py](my_data/check_data.py)) and were
recorded with signed consent. Recordings are **not** published (privacy).
The 11 `medical_test` sentences were never seen in training.

**Text normalization** ([mn_text.py](mn_text.py)): lowercase, numbers and units written out in Mongolian
words (`5 мг` → `тав миллиграмм`), punctuation removed. Used for training targets, scoring and TTS input.

## 3. Method

**Speech-to-text (ASR).** Fine-tuned OpenAI Whisper on the data above
([03_finetune_whisper.py](03_finetune_whisper.py)).

| Setting | Value |
|---|---|
| Model | `openai/whisper-base` (74M parameters) |
| Hardware | Apple Silicon Mac (MPS GPU) |
| Steps | 1000, batch 2 × gradient accumulation 8 (effective batch 16) |
| Learning rate | 1e-5, warmup 100 steps |
| Language / task | Mongolian, transcribe |

A larger `whisper-small` run was tested on Google Colab (T4 GPU, 200 steps) and is the next step.

**Text-to-speech (TTS).** Meta MMS-TTS for Mongolian (`facebook/mms-tts-mon`, VITS), used as is
([05_tts_baseline.py](05_tts_baseline.py)). Finding: its alphabet writes **ө** as the look-alike
letter **ѳ** and has no **ш**; without a fix these letters were silently dropped from the speech.
`mn_text.tts_text()` maps them before synthesis.

**System.** FastAPI server with `/stt` and `/tts` ([08_api_server.py](08_api_server.py)) and a
Gradio demo ([09_demo.py](09_demo.py)) that compares the original and fine-tuned model side by side.

## 4. Results

Evaluation with [02_eval_asr.py](02_eval_asr.py): WER (word error rate) and CER (character error rate),
lower is better. All outputs saved in `results/*.csv`.

| Model | Test set | Sentences | WER ↓ | CER ↓ | Outputs in Latin letters |
|---|---|---|---|---|---|
| Original `whisper-base` | FLEURS test (general) | 100 | 651.9% | 483.8% | 54 / 100 |
| **Fine-tuned `whisper-base` (ours)** | FLEURS test (general) | 100 | **63.4%** | **22.0%** | 0 / 100 |
| Original `whisper-base` | `medical_test` (own recordings) | 11 | 2064.2% | 1837.4% | 3 / 11 |
| **Fine-tuned `whisper-base` (ours)** | `medical_test` (own recordings) | 11 | **71.6%** | **30.1%** | 0 / 11 |

WER/CER above 100% happen when the model invents more text than the sentence has (it gets stuck repeating
a word). Medical sentences are harder than general speech because of drug names and lab terms.

**Training progress (validation set):**

| Step | 250 | 500 | 750 | 1000 |
|---|---|---|---|---|
| WER | 71.4% | 68.0% | 65.2% | 64.1% |
| CER | 24.7% | 23.3% | 22.9% | 21.8% |

**Example** (medical test, `spk01_0034.wav`):

| | Text |
|---|---|
| Correct | метформин тав зуу миллиграмм өдөрт нэг удаа хоолны дараа ууна |
| Original Whisper | Mithafri'in taun chom chom chom chom chom … (repeats) |
| Fine-tuned (ours) | мэтфрээн тав зуу миллиграмм өдөрт нэг удаа хоол нь тараава |

**All 11 medical test sentences (fine-tuned model):**

| Correct | Fine-tuned output |
|---|---|
| тав хоног халуурч байна | тав хүнэг халуурч байна |
| метформин тав зуу миллиграмм өдөрт нэг удаа хоолны дараа ууна | мэтфрээн тав зуу миллиграмм өдөрт нэг удаа хоол нь тараава |
| сальбутамолын ингалятороор амьсгал давчдах үед хоёр удаа амьсгална | сэлбут таамулын энгээлээ турор амьсгал тав ч дахь үед хоёр удаа амьсгална |
| цефтриаксон хоёр грамм судсаар өдөрт нэг удаа хийнэ | цептракт нь хоёр гамс цацар өдөрт нэг өдөө хийно |
| дексаметазон дөрөв миллиграмм булчинд тарина | дэгссан метод төрөв миллиграмм холчин таринэ |
| нас баралтын тэргүүлэх шалтгаан нь зүрх судасны өвчин юм | нас бралтын зэргүүлэг шалтгааны нь зөрөгсөөд зөнөөгчин юм |

(Full list: `results/finetuned_medical_test.csv`.)

### 4.2 Second model: `whisper-small-mn-med` (Colab T4)

Started from the public Mongolian model `Blgn94/whisper-small-mn-v3` and fine-tuned 300 steps on the same
training data, with our own medical recordings repeated 5 times (`--repeat_custom 5`).

| Model | `medical_test` WER / CER | FLEURS test WER / CER |
|---|---|---|
| `Blgn94/whisper-small-mn-v3` (start) | 62.7% / 32.7% | 6.5% / 2.6% * |
| **`whisper-small-mn-med` (ours)** | **61.2% / 24.4%** | 14.4% / 5.2% |

\* Blgn94 likely saw FLEURS test sentences during its training: it copies an unusual spelling from the
reference exactly ("дару и бадя"). Its FLEURS score is therefore too optimistic.

### 4.3 Better output without retraining ([13_eval_improved.py](13_eval_improved.py))

| Setting | `medical_test` WER / CER | FLEURS (50) WER / CER |
|---|---|---|
| Greedy decoding (default) | 61.2% / 24.4% | 15.8% / 5.9% |
| Beam search (5) | 62.7% / 24.2% | 21.0% / 7.4% |
| Beam search + medical word prompt | 67.2% / 25.6% | 23.9% / 8.1% |
| **Greedy + medical-term correction** | **50.7% / 22.6%** | 16.2% / 6.0% |

Medical-term correction ([asr_postprocess.py](asr_postprocess.py)) re-joins drug names and units that
Whisper splits ("миль грамм" → "миллиграмм") and fixes ones a few letters off ("сальбутамалын" →
"сальбутамолын"), using `lexicon/medical_terms.txt`. A first version also corrected everyday words with
a general word list, but Mongolian has so many word endings that it broke correct words (FLEURS WER
15.8% → 24.1%), so only medical terms are corrected now. Beam search and prompting did not help.
The demo and API use greedy + correction. `medical_test` has only 11 sentences, so differences of a
few percent are within noise.

### 4.4 A new voice: speaker spk02 (never used for training)

A second person recorded 64 sentences. None of them is used for training (`new_speaker_test`);
26 of their sentences are not in the training data either (`new_speaker_unseen`).

| Model (greedy + medical-term correction) | `new_speaker_test` (64) WER / CER | `new_speaker_unseen` (26) WER / CER |
|---|---|---|
| `Blgn94/whisper-small-mn-v3` | 49.4% / 20.2% | 45.0% / 17.6% |
| **`whisper-small-mn-med` (ours)** | **39.7% / 16.1%** | **42.0% / 16.0%** |

Our model also works better than the starting model for a voice it has never heard.

### 4.5 TTS: automatic intelligibility check ([14_eval_tts.py](14_eval_tts.py))

Each of 80 sentences is spoken by MMS-TTS and transcribed back by `Blgn94/whisper-small-mn-v3`
(a recognizer not trained on our sentences); the difference shows words that are hard to understand.

| TTS setting | WER | CER |
|---|---|---|
| Default (speaking rate 1.0, noise 0.667) | 53.8% | 19.7% |
| **10% slower, steadier voice (rate 0.9, noise 0.3)** | **47.9%** | **17.2%** |

Chosen on 40 sentences and confirmed on all 80; the demo and API use it. Hardest for the TTS: drug names
(креатинин, ципрофлоксацин, амлодипин), "миллиграмм" and decimals ("таслал"). Instructions and symptoms
are clearest (CER about 10%). The recognizer makes its own mistakes, so these numbers are a relative
comparison, not a listener score.

### 4.6 Third model: `whisper-small-mn-med-mac` (trained on the Mac, more data)

Trained on the 8 GB Mac (decoder only, [train_mac.sh](train_mac.sh)) from `Blgn94/whisper-small-mn-v3`,
with 290 own recordings instead of 106, now including doctor-patient conversation and everyday sentences.
Best validation score at step 400 (FLEURS WER 15.7%); a longer run ran out of memory after ~650 steps.

| Model (greedy + medical-term correction) | `medical_test` (11) | `new_speaker_test` (64) | `new_speaker_unseen` (18) | FLEURS (50) |
|---|---|---|---|---|
| `whisper-small-mn-med` (v2) | 50.7% / 22.6% | 39.7% / 16.1% | 42.5% / 14.7% | 16.2% / 6.0% |
| **`whisper-small-mn-med-mac` (v3)** | **40.3% / 20.5%** | **26.4% / 10.6%** | **27.4% / 9.0%** | 17.2% / 6.8% |

WER / CER. More recordings helped most for the second speaker's voice (WER 39.7% → 26.4%), also on
sentences that were never in training (42.5% → 27.4%), so the model learned more than the training sentences.
General speech (FLEURS) stays about the same. The demo now uses v3.

## 5. Findings

1. **The original Whisper cannot write Mongolian.** It answers in Latin letters or gets stuck repeating
   a word (WER above 100% means it invented more words than the sentence has).
2. **Fine-tuning fixes the script and most of the words.** After 1000 steps on a laptop the model writes
   Cyrillic, gets numbers and units right ("тав зуу миллиграмм", "нэг удаа"), and most remaining errors
   are single letters inside words (CER far lower than WER).
3. **Drug names are the hardest part** (метформин → мэтфрээн): they are rare in general speech data.
   More medical recordings with drug names are the most direct fix.
4. **TTS works for medical text** once numbers/units are written out and two letters are mapped.

## 6. Limitations

- Only one speaker recorded (117 clips, ~10 minutes); the plan was 10 speakers. `medical_test` uses the
  same speaker, so results on new voices will be worse.
- Small model (`whisper-base`) trained for 1000 steps; `whisper-small` should do better.
- TTS voice was not fine-tuned and was not rated by listeners (MOS not measured).
- Prototype only, not for clinical use.

## 7. Next steps

1. Train `whisper-small` on Colab (2000 steps, ~3 h on a T4).
2. Record more speakers, especially drug names and doses.
3. Listening test (MOS) for TTS.
4. Connect the API to a health information system test page.

## 8. How to run the demo

```bash
source .venv/bin/activate
python 09_demo.py        # open http://127.0.0.1:7860
```
