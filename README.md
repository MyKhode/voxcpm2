# VoxCPM FastAPI Server

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Run API

```bash
.venv/bin/uvicorn api.server:app --host 127.0.0.1 --port 8810
```

Open API docs:

```text
http://127.0.0.1:8810/docs
```

The model loads when the queue worker processes a job. Jobs run one at a time.

## Create TTS Job

```bash
curl -X POST http://127.0.0.1:8810/jobs/tts \
  -H 'Content-Type: application/json' \
  -d '{
    "text":"Hello, welcome to VoxCPM2.",
    "voice_description":"Young female voice, warm and gentle, slightly smiling",
    "cfg_value":2.0,
    "inference_timesteps":10
  }'
```

Response:

```json
{
  "job_id": "JOB_ID",
  "status": "queued",
  "position": 1,
  "left_before": 0,
  "message": "0 job(s) before your turn."
}
```

## Create Clone Job

```bash
curl -X POST http://127.0.0.1:8810/jobs/clone \
  -F 'text=This is a queued voice cloning demo.' \
  -F 'voice_description=slightly faster, cheerful tone' \
  -F 'reference_audio=@path/to/voice.wav' \
  -F 'cfg_value=2.0' \
  -F 'inference_timesteps=10'
```

## Get Job Status

```bash
curl http://127.0.0.1:8810/jobs/JOB_ID
```

Queued response includes queue position and how many jobs are before your turn.

Completed response:

```json
{
  "job_id": "JOB_ID",
  "status": "completed",
  "download_url": "/jobs/JOB_ID/download"
}
```

## List All Jobs

```bash
curl http://127.0.0.1:8810/jobs
```

## Download Output

The output WAV filename is the job ID.

```bash
curl http://127.0.0.1:8810/jobs/JOB_ID/download --output JOB_ID.wav
```

## Cancel Waiting Jobs

Cancel one queued job:

```bash
curl -X DELETE http://127.0.0.1:8810/jobs/JOB_ID
```

Cancel all queued jobs. A job already processing is reported but not killed mid-generation.

```bash
curl -X DELETE http://127.0.0.1:8810/jobs
```

## Health

```bash
curl http://127.0.0.1:8810/health
```

Optional environment variables:

- `VOXCPM_MODEL`: model id or local model path, default `openbmb/VoxCPM2`
- `VOXCPM_LOAD_DENOISER`: set to `true` to enable denoiser loading
- `VOXCPM_OPTIMIZE`: set to `true` to enable `torch.compile`; default `false`
- `VOXCPM_UNLOAD_AFTER_GENERATE`: unload model after each job; default `true`
- `VOXCPM_OUTPUT_DIR`: output WAV directory, default `outputs`
