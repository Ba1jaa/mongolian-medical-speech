# Mongolian Medical Speech Recognition and Synthesis — Internship Report (draft)

> Internship: 2026-10-25 to 2026-12-25 · Code: this repository · Plan: [PROJECT_PLAN.md](PROJECT_PLAN.md)

## 1. Goal

Build a prototype that (1) turns Mongolian medical speech into text and (2) reads Mongolian
medical text aloud, served through a REST API and a demo web page.

**Main result.** The best model (v3, `whisper-small-mn-med-mac`) reaches 26.4% WER / 10.6% CER on 64 clips from
a second speaker whose voice was never used in training. It still makes errors in drug names and doses, so a
person must check every transcript.

## 2. Data

| Source | Use | Size |
|---|---|---|
| Google FLEURS (Mongolian) | general speech, train / validation / test | ~2,970 train, 405 validation, 949 test clips |
| Own recordings, speaker spk01 | medical vocabulary, doctor-patient conversation, everyday speech | 301 clips: 290 train (v3), 11 held-out `medical_test` |
| Recordings, speaker spk02 (second person) | test only, never trained | 64 clips |
| Sentence list | text for recordings | 701 sentences: 503 medical + 198 conversation/everyday ([my_data/sentences.csv](my_data/sentences.csv)) |

The own recordings are 19.2 minutes from spk01 and 4.4 minutes from spk02. All of them passed the quality check
([my_data/check_data.py](my_data/check_data.py)). A bilingual consent form was prepared for speakers
([my_data/consent_form.pdf](my_data/consent_form.pdf)). Recordings are **not** published (privacy).
The 11 `medical_test` sentences were never seen in training. Common Voice is supported by the code but was
not part of the v3 training data.

**Text normalization** ([mn_text.py](mn_text.py)): lowercase, numbers and units written out in Mongolian
words (`5 мг` → `тав миллиграмм`), punctuation removed. Used for training targets, scoring and TTS input.

## 3. Method

**Speech-to-text (ASR).** Fine-tuned OpenAI Whisper on the data above
([03_finetune_whisper.py](03_finetune_whisper.py)).

Three models were trained, each one building on what the previous one showed:

| Setting | v1 `whisper-base-mn` | v2 `whisper-small-mn-med` | v3 `whisper-small-mn-med-mac` (best) |
|---|---|---|---|
| Starting model | `openai/whisper-base` (74M parameters) | `Blgn94/whisper-small-mn-v3` (242M) | `Blgn94/whisper-small-mn-v3` (242M) |
| Hardware | Apple Silicon Mac (MPS) | Google Colab (T4 GPU) | Apple Silicon Mac, 8 GB (MPS) |
| Trained part | whole model | whole model | decoder only (154M parameters) |
| Own recordings in training | 106 | 106, repeated 5 times | 290, repeated 5 times with augmentation |
| Steps | 1000 | 300 | best checkpoint at step 400 |
| Effective batch | 16 (2 × 8) | not logged | 8 (1 × 8) |
| Learning rate | 1e-5 | not logged | 1e-5 |

Augmentation means random speed (0.9–1.1×), volume and background noise. Language and task are Mongolian,
transcribe, for all three.

**Text-to-speech (TTS).** Meta MMS-TTS for Mongolian (`facebook/mms-tts-mon`, VITS), used as is
([05_tts_baseline.py](05_tts_baseline.py)). Finding: its alphabet writes **ө** as the look-alike
letter **ѳ** and has no **ш**; without a fix these letters were silently dropped from the speech.
`mn_text.tts_text()` maps them before synthesis.

**System.** FastAPI server with `/stt` and `/tts` ([08_api_server.py](08_api_server.py)) and a
Gradio demo ([09_demo.py](09_demo.py)) that compares the original and fine-tuned model side by side.

## 4. Results

Evaluation with [02_eval_asr.py](02_eval_asr.py): WER (word error rate) and CER (character error rate),
lower is better. All outputs saved in `results/*.csv`.

### 4.1 First model (v1): `whisper-base`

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

**More medical test sentences (v1):**

| Correct | Fine-tuned output |
|---|---|
| тав хоног халуурч байна | тав хүнэг халуурч байна |
| метформин тав зуу миллиграмм өдөрт нэг удаа хоолны дараа ууна | мэтфрээн тав зуу миллиграмм өдөрт нэг удаа хоол нь тараава |
| сальбутамолын ингалятороор амьсгал давчдах үед хоёр удаа амьсгална | сэлбут таамулын энгээлээ турор амьсгал тав ч дахь үед хоёр удаа амьсгална |
| цефтриаксон хоёр грамм судсаар өдөрт нэг удаа хийнэ | цептракт нь хоёр гамс цацар өдөрт нэг өдөө хийно |
| дексаметазон дөрөв миллиграмм булчинд тарина | дэгссан метод төрөв миллиграмм холчин таринэ |
| нас баралтын тэргүүлэх шалтгаан нь зүрх судасны өвчин юм | нас бралтын зэргүүлэг шалтгааны нь зөрөгсөөд зөнөөгчин юм |

(Full list: `results/finetuned_medical_test.csv`.)

### 4.2 Second model (v2): `whisper-small-mn-med` (Colab T4)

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
The demo and the public server ([11_public_server.py](11_public_server.py)) use greedy + correction; the basic
API ([08_api_server.py](08_api_server.py)) returns the uncorrected text. `medical_test` has only 11 sentences, so differences of a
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

### 4.6 Third and best model (v3): `whisper-small-mn-med-mac` (trained on the Mac, more data)

Trained on the 8 GB Mac (decoder only, [train_mac.sh](train_mac.sh)) from `Blgn94/whisper-small-mn-v3`,
with 290 own recordings instead of 106, now including doctor-patient conversation and everyday sentences.
Best validation score at step 400 (FLEURS WER 15.7%); a longer run ran out of memory after ~650 steps.

| Model (greedy + medical-term correction) | `medical_test` (11) | `new_speaker_test` (64) | `new_speaker_unseen` (18) | FLEURS (50) |
|---|---|---|---|---|
| `whisper-small-mn-med` (v2) | 50.7% / 22.6% | 39.7% / 16.1% | 42.5% / 14.7% | 16.2% / 6.0% |
| **`whisper-small-mn-med-mac` (v3)** | **40.3% / 20.5%** | **26.4% / 10.6%** | **27.4% / 9.0%** | 17.2% / 6.8% |

WER / CER. More recordings helped most for the second speaker's voice (WER 39.7% → 26.4%), also on
sentences that were never in training (42.5% → 27.4%), so the model learned more than the training sentences.
General speech (FLEURS) is slightly worse (16.2% → 17.2%). `new_speaker_unseen` has 18 sentences here instead of
26 because 8 of them were added to the training sentences for v3. To run the demo with v3, see [section 8](#8-how-to-run-the-demo).

The correction step matters less for v3. Without it, WER is 47.8% on `medical_test` (40.3% with it) and
26.4% on `new_speaker_test` (the same with it).

**Examples from v3** (`medical_test`, after correction):

| Correct | v3 output | Error |
|---|---|---|
| тав хоног халуурч байна | тав хоног халуурч байна | none |
| дексаметазон дөрөв миллиграмм булчинд тарина | дексаметод дөрөв миллиграмм булчинд тарина | drug name |
| метформин тав зуу миллиграмм өдөрт нэг удаа хоолны дараа ууна | метапхирин тав миллиграмм өдөрт нэг удаа хоолны дараа ууна | drug name, and **500 mg became 5 mg** |
| гемоглобин нэг зуун дөчин зургаа грамм л байна | гемоглобинд оршин зургаа кг л байна | value and unit |

### 4.7 A natural voice for the demo ([15_voice_server.py](15_voice_server.py))

MMS-TTS is easy to run but sounds artificial. The demo therefore uses OronTTS (`btsee/oron-tts`, an F5-TTS model
trained for Mongolian), which copies a voice from one short recording, here 6 seconds of the author's own voice.
No model was trained for this. Numbers are written in the spoken form before a noun ("таван миллиграмм", not
"тав миллиграмм"), and punctuation is kept so that the speech has pauses.

The voice sounded clearly more natural to the author, but no listening test was done, so there is no score to
compare with MMS-TTS. It is much slower than MMS-TTS on the 8 GB Mac, so finished sentences are saved and reused.
The recording is private, and the public demo link and API use only MMS-TTS. The voice is labelled as an AI copy in the demo.

## 5. Findings

1. **The original Whisper cannot write Mongolian.** It answers in Latin letters or gets stuck repeating
   a word (WER above 100% means it invented more words than the sentence has).
2. **Starting from a Mongolian model and adding own recordings works best.** On `new_speaker_test`, WER fell
   from 49.4% (starting model) to 39.7% (v2, 106 recordings) and 26.4% (v3, 290 recordings). v3 also changed
   the training setup (augmentation, decoder only), so the gain may not come from the extra data alone.
3. **Drug names are still the hardest part** (цефтриаксон → цепатрикус нь). They are rare in general speech
   data. More recordings with drug names are the most direct fix.
4. **Doses can be wrong even when the sentence reads well.** v3 wrote 500 mg of metformin as 5 mg.
   WER counts this as one missing word, but it would be a serious error in practice.
5. **TTS works for medical text** once numbers and units are written out and two letters are mapped.
   Slower, steadier settings made it easier to recognize (WER 53.8% → 47.9% in the round-trip check).

## 6. Limitations

- **Few speakers.** Two people were recorded; the plan was 10. Only spk01 (290 clips) is used for training,
  and the new-voice result comes from one person (spk02).
- **Small test sets.** `medical_test` has 11 sentences and `new_speaker_unseen` has 18, so differences of a few
  percent are within noise. 46 of the 64 `new_speaker_test` sentences also appear in training, read by spk01.
- **Correction list.** `lexicon/medical_terms.txt` contains drug names that also occur in the test sentences,
  so the corrected scores may be too optimistic for drugs outside the list.
- **Dose and number errors** are not measured separately.
- **Sentences** have not been reviewed by a medical professional.
- **TTS** was not fine-tuned, and neither voice was rated by listeners (MOS not measured).
- **Prototype only, not for clinical use.** A person must check every transcribed dose and diagnosis.

## 7. Next steps

1. Record more speakers, especially drug names and doses, and hold out 1–2 whole speakers for testing.
2. Measure errors in drug names, numbers and units separately from WER.
3. Train the full `whisper-small` model on Colab with all recordings (v3 trained only the decoder).
4. Have a medical professional review the sentences.
5. Run a listening test (MOS) that compares the two TTS voices.
6. Connect the API to a health information system test page.

## 8. How to run the demo

```bash
source .venv/bin/activate
python 09_demo.py   # v3; open http://127.0.0.1:7860
```
