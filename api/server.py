import gc
import os
import time
import tempfile
import threading
import uuid
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np
import soundfile as sf
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field


MODEL_ID = os.getenv("VOXCPM_MODEL", "openbmb/VoxCPM2")
LOAD_DENOISER = os.getenv("VOXCPM_LOAD_DENOISER", "false").lower() in {"1", "true", "yes"}
OPTIMIZE = os.getenv("VOXCPM_OPTIMIZE", "false").lower() in {"1", "true", "yes"}
UNLOAD_AFTER_GENERATE = os.getenv("VOXCPM_UNLOAD_AFTER_GENERATE", "true").lower() in {"1", "true", "yes"}
OUTPUT_DIR = Path(os.getenv("VOXCPM_OUTPUT_DIR", "outputs"))
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="VoxCPM TTS API", version="1.0.0")

_model = None
_model_lock = threading.Lock()
_queue_lock = threading.Lock()
_queue_event = threading.Event()
_queue: deque[str] = deque()
_jobs: dict[str, "Job"] = {}
_worker_started = False


@dataclass
class Job:
    id: str
    kind: str
    payload: dict[str, Any]
    status: str = "queued"
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    started_at: Optional[str] = None
    finished_at: Optional[str] = None
    result_path: Optional[str] = None
    error: Optional[str] = None


class TTSRequest(BaseModel):
    text: str = Field(..., min_length=1)
    voice_description: Optional[str] = None
    cfg_value: float = 2.0
    inference_timesteps: int = 10
    seed: Optional[int] = None


class QueuedTTSRequest(TTSRequest):
    pass


def get_model():
    global _model
    if _model is None:
        with _model_lock:
            if _model is None:
                from voxcpm import VoxCPM

                _model = VoxCPM.from_pretrained(
                    MODEL_ID,
                    load_denoiser=LOAD_DENOISER,
                    optimize=OPTIMIZE,
                )
    return _model


def unload_model():
    global _model
    if not UNLOAD_AFTER_GENERATE:
        return
    with _model_lock:
        _model = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()
        except Exception:
            pass


def build_text(text: str, voice_description: Optional[str] = None) -> str:
    text = text.strip()
    if voice_description and voice_description.strip():
        return f"({voice_description.strip()}){text}"
    return text


def write_wav(wav: np.ndarray, sample_rate: int) -> Path:
    handle = tempfile.NamedTemporaryFile(
        prefix="voxcpm_",
        suffix=".wav",
        dir=OUTPUT_DIR,
        delete=False,
    )
    handle.close()
    path = Path(handle.name)
    sf.write(path, wav, sample_rate)
    return path


def write_job_wav(job_id: str, wav: np.ndarray, sample_rate: int) -> Path:
    path = OUTPUT_DIR / f"{job_id}.wav"
    sf.write(path, wav, sample_rate)
    return path


def wav_response(path: Path) -> FileResponse:
    return FileResponse(
        path,
        media_type="audio/wav",
        filename=path.name,
    )


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def queue_position(job_id: str) -> Optional[int]:
    try:
        return list(_queue).index(job_id) + 1
    except ValueError:
        return None


def job_public(job: Job) -> dict[str, Any]:
    with _queue_lock:
        position = queue_position(job.id) if job.status == "queued" else None
        queued_left = len(_queue)
        if position is not None:
            left_before = position - 1
            left_total = max(queued_left - position, 0)
        else:
            left_before = None
            left_total = queued_left

    return {
        "id": job.id,
        "kind": job.kind,
        "status": job.status,
        "position": position,
        "left_before": left_before,
        "left_total": left_total,
        "created_at": job.created_at,
        "started_at": job.started_at,
        "finished_at": job.finished_at,
        "download_url": f"/queue/{job.id}/download" if job.status == "done" else None,
        "error": job.error,
    }


def job_status_name(job: Job) -> str:
    if job.status == "done":
        return "completed"
    if job.status == "running":
        return "processing"
    return job.status


def job_response(job: Job) -> dict[str, Any]:
    with _queue_lock:
        position = queue_position(job.id) if job.status == "queued" else None

    if job.status == "done":
        return {
            "job_id": job.id,
            "status": "completed",
            "download_url": f"/jobs/{job.id}/download",
        }
    if job.status == "failed":
        return {
            "job_id": job.id,
            "status": "failed",
            "error": job.error,
        }
    if job.status == "canceled":
        return {
            "job_id": job.id,
            "status": "canceled",
        }
    if job.status == "running":
        return {
            "job_id": job.id,
            "status": "processing",
            "position": 0,
            "left_before": 0,
            "message": "Your job is running now.",
        }

    left_before = (position - 1) if position is not None else None
    return {
        "job_id": job.id,
        "status": "queued",
        "position": position,
        "left_before": left_before,
        "message": f"{left_before} job(s) before your turn." if left_before is not None else None,
    }


def job_list_item(job: Job) -> dict[str, Any]:
    item = job_response(job)
    item.update(
        {
            "kind": job.kind,
            "created_at": job.created_at,
            "started_at": job.started_at,
            "finished_at": job.finished_at,
        }
    )
    return item


def enqueue_job(kind: str, payload: dict[str, Any]) -> Job:
    start_queue_worker()
    job = Job(id=uuid.uuid4().hex, kind=kind, payload=payload)
    with _queue_lock:
        _jobs[job.id] = job
        _queue.append(job.id)
    _queue_event.set()
    return job


def generate_job(job: Job) -> Path:
    model = get_model()
    payload = job.payload
    try:
        if payload.get("seed") is not None:
            np.random.seed(payload["seed"])

        kwargs = {
            "text": build_text(payload["text"], payload.get("voice_description")),
            "cfg_value": payload.get("cfg_value", 2.0),
            "inference_timesteps": payload.get("inference_timesteps", 10),
        }
        if job.kind == "clone":
            kwargs["reference_wav_path"] = payload["reference_wav_path"]
        elif job.kind == "ultimate_clone":
            kwargs["prompt_wav_path"] = payload["prompt_wav_path"]
            kwargs["prompt_text"] = payload["prompt_text"]
            if payload.get("reference_wav_path"):
                kwargs["reference_wav_path"] = payload["reference_wav_path"]

        wav = model.generate(**kwargs)
        return write_job_wav(job.id, wav, model.tts_model.sample_rate)
    finally:
        unload_model()
        for key in ("reference_wav_path", "prompt_wav_path"):
            if payload.get(key):
                Path(payload[key]).unlink(missing_ok=True)


def queue_worker():
    while True:
        _queue_event.wait()
        while True:
            with _queue_lock:
                if not _queue:
                    _queue_event.clear()
                    break
                job_id = _queue.popleft()
                job = _jobs.get(job_id)
                if job is None or job.status == "canceled":
                    continue
                job.status = "running"
                job.started_at = utc_now()

            try:
                result_path = generate_job(job)
                with _queue_lock:
                    job.result_path = str(result_path)
                    job.status = "done"
                    job.finished_at = utc_now()
            except Exception as exc:
                with _queue_lock:
                    job.status = "failed"
                    job.error = str(exc)
                    job.finished_at = utc_now()


def start_queue_worker():
    global _worker_started
    if _worker_started:
        return
    with _queue_lock:
        if _worker_started:
            return
        thread = threading.Thread(target=queue_worker, name="voxcpm-queue-worker", daemon=True)
        thread.start()
        _worker_started = True


@app.on_event("startup")
def startup():
    start_queue_worker()


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model": MODEL_ID,
        "model_loaded": _model is not None,
        "load_denoiser": LOAD_DENOISER,
    }


@app.post("/jobs/tts")
def create_tts_job(request: QueuedTTSRequest):
    job = enqueue_job(
        "tts",
        {
            "text": request.text,
            "voice_description": request.voice_description,
            "cfg_value": request.cfg_value,
            "inference_timesteps": request.inference_timesteps,
            "seed": request.seed,
        },
    )
    return job_response(job)


@app.post("/jobs/clone")
async def create_clone_job(
    text: str = Form(...),
    voice_description: Optional[str] = Form(None),
    reference_audio: UploadFile = File(...),
    cfg_value: float = Form(2.0),
    inference_timesteps: int = Form(10),
):
    suffix = Path(reference_audio.filename or "reference.wav").suffix or ".wav"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as ref:
        ref.write(await reference_audio.read())
        reference_path = ref.name

    job = enqueue_job(
        "clone",
        {
            "text": text,
            "voice_description": voice_description,
            "reference_wav_path": reference_path,
            "cfg_value": cfg_value,
            "inference_timesteps": inference_timesteps,
        },
    )
    return job_response(job)


@app.get("/jobs")
def list_jobs():
    with _queue_lock:
        jobs = list(_jobs.values())
    jobs.sort(key=lambda job: job.created_at)
    return {
        "total": len(jobs),
        "queued_count": sum(1 for job in jobs if job.status == "queued"),
        "processing_count": sum(1 for job in jobs if job.status == "running"),
        "completed_count": sum(1 for job in jobs if job.status == "done"),
        "failed_count": sum(1 for job in jobs if job.status == "failed"),
        "jobs": [job_list_item(job) for job in jobs],
    }


@app.get("/jobs/{job_id}")
def get_job_status(job_id: str):
    with _queue_lock:
        job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return job_response(job)


@app.get("/jobs/{job_id}/download")
def download_job_output(job_id: str):
    with _queue_lock:
        job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    if job.status != "done":
        raise HTTPException(status_code=409, detail=f"Job is {job_status_name(job)}, not completed")
    path = OUTPUT_DIR / f"{job.id}.wav"
    if not path.exists():
        raise HTTPException(status_code=404, detail="Generated audio file not found")
    return FileResponse(path, media_type="audio/wav", filename=f"{job.id}.wav")


@app.delete("/jobs/{job_id}")
def cancel_job(job_id: str):
    with _queue_lock:
        job = _jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found")
        if job.status != "queued":
            raise HTTPException(status_code=409, detail=f"Cannot cancel job with status {job_status_name(job)}")
        job.status = "canceled"
        job.finished_at = utc_now()
        try:
            _queue.remove(job_id)
        except ValueError:
            pass
    return job_response(job)


@app.delete("/jobs")
def cancel_all_jobs():
    canceled_jobs = []
    running_jobs = []
    with _queue_lock:
        queued_ids = list(_queue)
        _queue.clear()
        for job_id in queued_ids:
            job = _jobs.get(job_id)
            if job is None or job.status != "queued":
                continue
            job.status = "canceled"
            job.finished_at = utc_now()
            canceled_jobs.append(job)

        running_jobs = [job for job in _jobs.values() if job.status == "running"]
        if not _queue:
            _queue_event.clear()

    return {
        "canceled_count": len(canceled_jobs),
        "processing_count": len(running_jobs),
        "canceled_jobs": [job_response(job) for job in canceled_jobs],
        "processing_jobs": [job_response(job) for job in running_jobs],
    }


@app.post("/queue/tts", include_in_schema=False)
def queue_text_to_speech(request: QueuedTTSRequest):
    job = enqueue_job(
        "tts",
        {
            "text": request.text,
            "voice_description": request.voice_description,
            "cfg_value": request.cfg_value,
            "inference_timesteps": request.inference_timesteps,
            "seed": request.seed,
        },
    )
    return job_public(job)


@app.post("/queue/clone", include_in_schema=False)
async def queue_clone_voice(
    text: str = Form(...),
    voice_description: Optional[str] = Form(None),
    reference_audio: UploadFile = File(...),
    cfg_value: float = Form(2.0),
    inference_timesteps: int = Form(10),
):
    suffix = Path(reference_audio.filename or "reference.wav").suffix or ".wav"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as ref:
        ref.write(await reference_audio.read())
        reference_path = ref.name

    job = enqueue_job(
        "clone",
        {
            "text": text,
            "voice_description": voice_description,
            "reference_wav_path": reference_path,
            "cfg_value": cfg_value,
            "inference_timesteps": inference_timesteps,
        },
    )
    return job_public(job)


@app.post("/queue/ultimate-clone", include_in_schema=False)
async def queue_ultimate_clone(
    text: str = Form(...),
    voice_description: Optional[str] = Form(None),
    prompt_text: str = Form(...),
    prompt_audio: UploadFile = File(...),
    reference_audio: Optional[UploadFile] = File(None),
    cfg_value: float = Form(2.0),
    inference_timesteps: int = Form(10),
):
    prompt_suffix = Path(prompt_audio.filename or "prompt.wav").suffix or ".wav"
    with tempfile.NamedTemporaryFile(suffix=prompt_suffix, delete=False) as prompt:
        prompt.write(await prompt_audio.read())
        prompt_path = prompt.name

    reference_path = None
    if reference_audio is not None:
        reference_suffix = Path(reference_audio.filename or "reference.wav").suffix or ".wav"
        with tempfile.NamedTemporaryFile(suffix=reference_suffix, delete=False) as reference:
            reference.write(await reference_audio.read())
            reference_path = reference.name

    job = enqueue_job(
        "ultimate_clone",
        {
            "text": text,
            "voice_description": voice_description,
            "prompt_text": prompt_text,
            "prompt_wav_path": prompt_path,
            "reference_wav_path": reference_path,
            "cfg_value": cfg_value,
            "inference_timesteps": inference_timesteps,
        },
    )
    return job_public(job)


@app.get("/queue", include_in_schema=False)
def list_queue(include_finished: bool = False):
    with _queue_lock:
        jobs = list(_jobs.values())
    if not include_finished:
        jobs = [job for job in jobs if job.status in {"queued", "running"}]
    jobs.sort(key=lambda job: job.created_at)
    return {
        "queued_count": sum(1 for job in jobs if job.status == "queued"),
        "running_count": sum(1 for job in jobs if job.status == "running"),
        "jobs": [job_public(job) for job in jobs],
    }


@app.get("/queue/{job_id}", include_in_schema=False)
def get_queue_job(job_id: str):
    with _queue_lock:
        job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return job_public(job)


@app.get("/queue/{job_id}/wait", include_in_schema=False)
def wait_queue_job(job_id: str, timeout: float = 30.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        with _queue_lock:
            job = _jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found")
        if job.status in {"done", "failed", "canceled"}:
            return job_public(job)
        time.sleep(0.5)
    return job_public(job)


@app.get("/queue/{job_id}/download", include_in_schema=False)
def download_queue_job(job_id: str):
    with _queue_lock:
        job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    if job.status != "done" or not job.result_path:
        raise HTTPException(status_code=409, detail=f"Job is {job.status}, not ready for download")
    path = Path(job.result_path)
    if not path.exists():
        raise HTTPException(status_code=404, detail="Generated audio file not found")
    return wav_response(path)


@app.delete("/queue/{job_id}", include_in_schema=False)
def cancel_queue_job(job_id: str):
    with _queue_lock:
        job = _jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found")
        if job.status != "queued":
            raise HTTPException(status_code=409, detail=f"Cannot cancel job with status {job.status}")
        job.status = "canceled"
        job.finished_at = utc_now()
        try:
            _queue.remove(job_id)
        except ValueError:
            pass
    return job_public(job)


@app.delete("/queue", include_in_schema=False)
def cancel_all_queued_jobs():
    canceled_jobs = []
    running_jobs = []
    with _queue_lock:
        queued_ids = list(_queue)
        _queue.clear()
        for job_id in queued_ids:
            job = _jobs.get(job_id)
            if job is None or job.status != "queued":
                continue
            job.status = "canceled"
            job.finished_at = utc_now()
            canceled_jobs.append(job)

        running_jobs = [job for job in _jobs.values() if job.status == "running"]
        if not _queue:
            _queue_event.clear()

    return {
        "canceled_count": len(canceled_jobs),
        "running_count": len(running_jobs),
        "canceled_jobs": [job_public(job) for job in canceled_jobs],
        "running_jobs": [job_public(job) for job in running_jobs],
    }


@app.post("/tts", include_in_schema=False)
def text_to_speech(request: TTSRequest):
    model = get_model()
    try:
        if request.seed is not None:
            np.random.seed(request.seed)
        wav = model.generate(
            text=build_text(request.text, request.voice_description),
            cfg_value=request.cfg_value,
            inference_timesteps=request.inference_timesteps,
        )
        path = write_wav(wav, model.tts_model.sample_rate)
        return wav_response(path)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        unload_model()


@app.post("/stream", include_in_schema=False)
def stream_text_to_speech(request: TTSRequest):
    model = get_model()

    def audio_chunks():
        for chunk in model.generate_streaming(text=build_text(request.text, request.voice_description)):
            yield np.asarray(chunk, dtype=np.float32).tobytes()

    return StreamingResponse(
        audio_chunks(),
        media_type="application/octet-stream",
        headers={
            "X-Audio-Format": "f32le",
            "X-Sample-Rate": str(model.tts_model.sample_rate),
        },
    )


@app.post("/clone", include_in_schema=False)
async def clone_voice(
    text: str = Form(...),
    voice_description: Optional[str] = Form(None),
    reference_audio: UploadFile = File(...),
    cfg_value: float = Form(2.0),
    inference_timesteps: int = Form(10),
):
    model = get_model()
    suffix = Path(reference_audio.filename or "reference.wav").suffix or ".wav"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as ref:
        ref.write(await reference_audio.read())
        reference_path = ref.name

    try:
        wav = model.generate(
            text=build_text(text, voice_description),
            reference_wav_path=reference_path,
            cfg_value=cfg_value,
            inference_timesteps=inference_timesteps,
        )
        path = write_wav(wav, model.tts_model.sample_rate)
        return wav_response(path)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        unload_model()
        Path(reference_path).unlink(missing_ok=True)


@app.post("/ultimate-clone", include_in_schema=False)
async def ultimate_clone(
    text: str = Form(...),
    voice_description: Optional[str] = Form(None),
    prompt_text: str = Form(...),
    prompt_audio: UploadFile = File(...),
    reference_audio: Optional[UploadFile] = File(None),
    cfg_value: float = Form(2.0),
    inference_timesteps: int = Form(10),
):
    model = get_model()
    prompt_suffix = Path(prompt_audio.filename or "prompt.wav").suffix or ".wav"
    with tempfile.NamedTemporaryFile(suffix=prompt_suffix, delete=False) as prompt:
        prompt.write(await prompt_audio.read())
        prompt_path = prompt.name

    reference_path = None
    if reference_audio is not None:
        reference_suffix = Path(reference_audio.filename or "reference.wav").suffix or ".wav"
        with tempfile.NamedTemporaryFile(suffix=reference_suffix, delete=False) as reference:
            reference.write(await reference_audio.read())
            reference_path = reference.name

    try:
        kwargs = {
            "text": build_text(text, voice_description),
            "prompt_wav_path": prompt_path,
            "prompt_text": prompt_text,
            "cfg_value": cfg_value,
            "inference_timesteps": inference_timesteps,
        }
        if reference_path is not None:
            kwargs["reference_wav_path"] = reference_path

        wav = model.generate(**kwargs)
        path = write_wav(wav, model.tts_model.sample_rate)
        return wav_response(path)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        unload_model()
        Path(prompt_path).unlink(missing_ok=True)
        if reference_path is not None:
            Path(reference_path).unlink(missing_ok=True)
