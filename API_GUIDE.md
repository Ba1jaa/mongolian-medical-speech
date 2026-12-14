# Mongolian Medical Speech API — guide for app developers

Speech-to-text and text-to-speech for Mongolian (Cyrillic), tuned for medical language.
Internship prototype — **not for clinical use**.

- **Base URL:** `https://<server>.sslip.io` (ask the project owner for the address)
- **Interactive docs (try it in the browser):** `https://<server>.sslip.io/docs`
- **Web demo:** `https://<server>.sslip.io/`

## Authentication

Every API call needs your key in a header:

```
X-API-Key: <your-key>
```

Ask the project owner for a key. Keep it out of public code (see "Calling from a website" below).

## Limits

| Limit | Value |
|---|---|
| Requests | 20 per minute per key |
| Audio length | 60 seconds |
| Upload size | 10 MB |
| Text length (TTS) | 500 characters |

Errors come back as JSON `{"detail": "..."}` with status `401` (bad key), `413` (too long/large),
`429` (too many requests) or `400` (unreadable input).

## Endpoints

### `GET /api/health`
```json
{"status": "ok", "asr_model": "Blgn94/whisper-small-mn-v3", "tts_model": "facebook/mms-tts-mon", "api_key_required": true}
```

### `POST /api/stt` — speech to text
Send the audio as `multipart/form-data` in a field named `file` (wav, mp3, m4a, ogg, webm).

```bash
curl -H "X-API-Key: $KEY" -F "file=@recording.wav" https://<server>.sslip.io/api/stt
```
```json
{"text": "Өвчтөнд өдөрт хоёр удаа тав милиграмм өгнө.", "normalized": "өвчтөнд өдөрт хоёр удаа тав милиграмм өгнө", "corrected": "өвчтөнд өдөрт хоёр удаа тав миллиграмм өгнө"}
```
- `text`: what the model heard, with punctuation.
- `normalized`: lowercase, without punctuation, numbers written as words.
- `corrected`: **use this one.** `normalized` with misspelled and split words fixed against a Mongolian + medical word list (fewer word errors: 61% → 51% on our medical test).

### `POST /api/tts` — text to speech
Send JSON, get back a WAV file (16 kHz, mono). Numbers and units are read out (`5 мг` → "тав миллиграмм").

```bash
curl -H "X-API-Key: $KEY" -H "Content-Type: application/json" \
     -d '{"text":"Өдөрт 2 удаа 5 мг уух"}' \
     https://<server>.sslip.io/api/tts --output speech.wav
```

## Examples

### Python
```python
import requests

BASE = "https://<server>.sslip.io"
HEADERS = {"X-API-Key": "<your-key>"}

with open("recording.wav", "rb") as f:
    r = requests.post(f"{BASE}/api/stt", headers=HEADERS, files={"file": f})
print(r.json()["text"])

r = requests.post(f"{BASE}/api/tts", headers=HEADERS, json={"text": "Толгой өвдөж байна."})
open("speech.wav", "wb").write(r.content)
```

### JavaScript (browser or Node 18+)
```js
const BASE = "https://<server>.sslip.io";
const KEY = "<your-key>";

// Speech to text: `blob` from a file input or MediaRecorder
async function transcribe(blob) {
  const form = new FormData();
  form.append("file", blob, "audio.webm");
  const r = await fetch(`${BASE}/api/stt`, { method: "POST", headers: { "X-API-Key": KEY }, body: form });
  if (!r.ok) throw new Error((await r.json()).detail);
  return (await r.json()).text;
}

// Text to speech: play the answer
async function speak(text) {
  const r = await fetch(`${BASE}/api/tts`, {
    method: "POST",
    headers: { "X-API-Key": KEY, "Content-Type": "application/json" },
    body: JSON.stringify({ text }),
  });
  new Audio(URL.createObjectURL(await r.blob())).play();
}
```

### Record from the microphone in a web page
```js
const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
const rec = new MediaRecorder(stream);
const chunks = [];
rec.ondataavailable = (e) => chunks.push(e.data);
rec.onstop = async () => console.log(await transcribe(new Blob(chunks, { type: "audio/webm" })));
rec.start();
setTimeout(() => rec.stop(), 5000); // record 5 seconds
```

### Mobile apps (Flutter / React Native / Swift / Kotlin)
Same two calls: a multipart upload with field `file` for `/api/stt`, and a JSON POST for `/api/tts`
that returns WAV bytes. Add the `X-API-Key` header to both.

## Calling from a website

A key placed in browser JavaScript can be read by anyone who opens the page. For a public website,
call the API from your own backend and keep the key there. For a quick prototype or a class demo,
calling it directly from the browser is fine (CORS is open), and the project owner can replace the
key at any time.

## Privacy

Audio and text are not kept: API uploads are deleted right after processing, web-demo uploads within about an hour. Do not send real patient data to this prototype.
