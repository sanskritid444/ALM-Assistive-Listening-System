# ALM backend (FastAPI)

What works now: `GET /health`, the `/ws/session` WebSocket (connect, ping/pong, errors), `POST /api/audio/process` for uploaded audio and three-second Live Assist microphone chunks when Whisper is available, three-second Sound Awareness chunks through the YAMNet analysis route, and the sign prediction/text-to-sign APIs when Member 2's runtime dependencies load. YAMNet scores are experimental, uncalibrated predictions; they are not verified alarms.

## Run it (Python 3.11 or 3.12)
```
cd backend
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env            # optional
uvicorn app.main:app --reload --port 8000
```
Open http://localhost:8000/docs for the interactive API contract. Run the tests with `python -m pytest -q`.
The frontend dev server already proxies `/api` and `/ws` to port 8000 (see `frontend/vite.config.js`).

## Audio transcription (Member 1)

The fine-tuned Whisper files belong in `app/audio/models/whisper/` (staged in this project). Use Python 3.11 and install the audio dependencies in the same environment as FastAPI:

```
python3.11 -m pip install -r requirements.txt -r requirements-audio.txt
```

For live speaker diarization, also install `python3.11 -m pip install -r requirements-audio-pipeline.txt` and make sure the Hugging Face token for pyannote is available to the same user account that runs the backend.

The backend loads Whisper once at startup. If model loading fails, the backend still starts and `/health` reports `audio_transcription: false` with a reason. `POST /api/audio/process` accepts one audio file up to 25 MB and deletes the temporary upload after processing. Live Assist starts a streaming session at `/api/audio/live/start`, submits three-second WAV chunks to `/api/audio/live/chunk`, and polls `/api/audio/live/events`. Speaker diarization is optional and off by default to keep CPU and memory use lower; when enabled, it runs behind transcription priority and less often, then applies anonymous speaker labels that may arrive later or remain unknown. Solo mode constrains pyannote to one speaker. Install `requirements-audio-pipeline.txt` and ensure the accepted Hugging Face token is available to the backend process for pyannote model loading. The diarization model is released when the labeled session stops. Raw live chunks are kept in memory only; `/api/audio/live/stop` drains the pipeline and returns its final events. Voice sensitivity remains configurable in Settings; higher sensitivity may admit more background noise. VAD and diarization can still make mistakes, so check uncertain transcript and speaker labels against what you hear.

## Live environmental sound analysis

Sound Awareness submits three-second microphone chunks to the same YAMNet analysis route used for saved recordings. The model runs independently of VAD and Whisper. Only mapped classes such as alarms, sirens, horns, glass breaking, doorbells and knocking are shown. All outputs are labeled possible/experimental because YAMNet scores are uncalibrated. Critical predictions play an acknowledgeable browser alarm; optional location email requires explicit opt-in and a configured Resend sender. YAMNet output is not a verified emergency signal.

## Member 2 ISL module
The runtime files are in `backend/isl/`. Install dependencies with `pip install -r requirements-ml.txt`.
The adapted predictor accepts camera frame batches and resolves MediaPipe assets from that folder. `GET /health` reports the sign capabilities and any load errors. The React Sign Language page sends local camera frames to `POST /api/sign/predict` in batches and calls `/api/sign/reverse` for text-to-sign lookup. Sign clips are served by the frontend (`frontend/public/`).

## Member 1 environmental sound analysis
The source modules from the latest handoff are staged in `backend/member1_runtime/`. The Sound Awareness page can submit a saved WAV, FLAC, OGG, or MP3 recording to `POST /api/sound/analyze` (up to 25 MB and 10 minutes). This is experimental file analysis, not live monitoring. For this feature alone, install `requirements-yamnet.txt`; the first request needs internet access to download the model from TensorFlow Hub. To prepare the other Member 1 stages as well, see `requirements-audio-pipeline.txt`. Scores are raw and uncalibrated, so they must not be treated as reliable emergency alerts.

The Communication page also offers **Analyze recording**, which sends WAV, FLAC, OGG, or MP3 files to `POST /api/audio/analyze` (up to 25 MB and 10 minutes). It runs Member 1's offline pipeline and returns per-stage statuses; missing optional dependencies or models appear as failed stages while available stages still return results. The existing `/api/audio/process` transcription action is unchanged. Install optional stages from `requirements-audio-pipeline.txt` only after checking platform compatibility; pyannote diarization may also need Hugging Face model access/credentials. Uploads, run logs, and enhanced audio are kept in a temporary directory and removed after the response.

Emergency location emails use Resend's `POST /emails` API via `POST /api/emergency/email-location`; the API key stays on the backend. Copy `.env.example` to `.env`, set `RESEND_API_KEY` and `ALM_EMERGENCY_EMAIL_FROM` to a sender accepted by Resend, add an email to the selected emergency contact, and explicitly enable automatic emails in Settings. Only unacknowledged critical predictions from live microphone YAMNet monitoring can request location, and YAMNet predictions can be wrong. Never commit `.env` or paste the API key into chat.

## Layout
`app/api` REST routes, `app/websocket` the session socket, `app/vision` the ISL adapter, `app/schemas` event shapes, `app/core` config and errors.
`app/audio` contains Member 1's Whisper loader, model assets, and upload-transcription adapter. `app/integration`, `app/communication`, and `app/database` remain placeholders for later phases.

## Rules this API follows
Errors always look like `{"error": {"code", "message"}}`. Nothing is stored or recorded. Emergency words only produce a suggestion (`emergency_suggested`), never an automatic action.
