import argparse
import gc
import os
import tempfile
import threading
from pathlib import Path

import gradio as gr
import soundfile as sf


MODEL_ID = os.getenv("VOXCPM_MODEL", "openbmb/VoxCPM2")
LOAD_DENOISER = os.getenv("VOXCPM_LOAD_DENOISER", "false").lower() in {"1", "true", "yes"}
OPTIMIZE = os.getenv("VOXCPM_OPTIMIZE", "false").lower() in {"1", "true", "yes"}
UNLOAD_AFTER_GENERATE = os.getenv("VOXCPM_UNLOAD_AFTER_GENERATE", "true").lower() in {"1", "true", "yes"}
OUTPUT_DIR = Path(os.getenv("VOXCPM_OUTPUT_DIR", "outputs"))
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

_model = None
_model_lock = threading.Lock()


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


def build_text(text, voice_description):
    text = text.strip()
    voice_description = voice_description.strip()
    if voice_description:
        return f"({voice_description}){text}"
    return text


def synthesize(
    mode,
    text,
    voice_description,
    reference_audio,
    prompt_audio,
    prompt_text,
    cfg_value,
    inference_timesteps,
):
    if not text or not text.strip():
        raise gr.Error("Text is required.")

    model = get_model()
    final_text = build_text(text, voice_description)
    kwargs = {
        "text": final_text,
        "cfg_value": cfg_value,
        "inference_timesteps": int(inference_timesteps),
    }

    if mode == "Clone":
        if not reference_audio:
            raise gr.Error("Reference audio is required for Clone mode.")
        kwargs["reference_wav_path"] = reference_audio
    elif mode == "Ultimate Clone":
        if not prompt_audio or not prompt_text.strip():
            raise gr.Error("Prompt audio and prompt text are required for Ultimate Clone mode.")
        kwargs["prompt_wav_path"] = prompt_audio
        kwargs["prompt_text"] = prompt_text.strip()
        if reference_audio:
            kwargs["reference_wav_path"] = reference_audio

    try:
        wav = model.generate(**kwargs)
        sample_rate = model.tts_model.sample_rate
        handle = tempfile.NamedTemporaryFile(
            prefix="voxcpm_web_",
            suffix=".wav",
            dir=OUTPUT_DIR,
            delete=False,
        )
        handle.close()
        sf.write(handle.name, wav, sample_rate)
        return handle.name
    finally:
        unload_model()


def create_demo():
    with gr.Blocks(title="VoxCPM2 Web Demo") as demo:
        gr.Markdown("# VoxCPM2 Web Demo")
        gr.Markdown("Generate TTS, voice design, voice cloning, or ultimate cloning.")

        with gr.Row():
            with gr.Column():
                mode = gr.Radio(
                    ["TTS / Voice Design", "Clone", "Ultimate Clone"],
                    value="TTS / Voice Design",
                    label="Mode",
                )
                text = gr.Textbox(
                    label="Text to synthesize",
                    value="VoxCPM2 is running from the local web demo.",
                    lines=4,
                )
                voice_description = gr.Textbox(
                    label="Voice description, optional",
                    placeholder="Young female voice, warm and gentle, slightly smiling",
                )
                reference_audio = gr.Audio(
                    label="Reference audio for Clone, optional for Ultimate Clone",
                    type="filepath",
                )
                prompt_audio = gr.Audio(
                    label="Prompt audio for Ultimate Clone",
                    type="filepath",
                )
                prompt_text = gr.Textbox(
                    label="Prompt transcript for Ultimate Clone",
                    placeholder="Exact transcript of the prompt audio",
                    lines=2,
                )
                cfg_value = gr.Slider(0.5, 5.0, value=2.0, step=0.1, label="CFG value")
                inference_timesteps = gr.Slider(1, 50, value=10, step=1, label="Inference timesteps")
                generate = gr.Button("Generate", variant="primary")

            with gr.Column():
                output = gr.Audio(label="Generated audio", type="filepath")

        generate.click(
            synthesize,
            inputs=[
                mode,
                text,
                voice_description,
                reference_audio,
                prompt_audio,
                prompt_text,
                cfg_value,
                inference_timesteps,
            ],
            outputs=output,
        )

    return demo


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8808)
    args = parser.parse_args()

    demo = create_demo()
    demo.queue().launch(server_name=args.host, server_port=args.port)


if __name__ == "__main__":
    main()
