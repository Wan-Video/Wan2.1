import os
import tempfile
import threading

import gradio as gr
import torch
from diffusers import AnimateDiffPipeline, EulerDiscreteScheduler, MotionAdapter
from diffusers.utils import export_to_video
from huggingface_hub import hf_hub_download
from PIL import Image
from safetensors.torch import load_file


BASE_MODEL = "stable-diffusion-v1-5/stable-diffusion-v1-5"
MOTION_MODEL = "ByteDance/AnimateDiff-Lightning"
MOTION_WEIGHTS = "animatediff_lightning_4step_diffusers.safetensors"
QUALITY_PRESETS = {
    "128x128 (Smoke Test - GTX 980M)": (128, 128),
    "256x256 (Fast Preview)": (256, 256),
    "320x320": (320, 320),
    "384x256 (Tiny Widescreen)": (384, 256),
    "384x384": (384, 384),
}
pipeline = None
pipeline_lock = threading.Lock()
MIN_FREE_VRAM = 2300 * 1024 * 1024


def load_pipeline(progress):
    global pipeline
    if pipeline is not None:
        return pipeline

    with pipeline_lock:
        if pipeline is not None:
            return pipeline
        if not torch.cuda.is_available():
            raise RuntimeError(
                "The lightweight local model requires an NVIDIA CUDA GPU.")
        free_vram, _ = torch.cuda.mem_get_info(0)
        if free_vram < MIN_FREE_VRAM:
            raise gr.Error(
                "Not enough free GPU memory. Close other GPU-heavy apps and "
                "retry with at least 2.3 GB of free VRAM.")

        progress(0.05, desc="Downloading the motion adapter (first run only)")
        weights_path = hf_hub_download(
            repo_id=MOTION_MODEL,
            filename=MOTION_WEIGHTS,
        )
        adapter = MotionAdapter()
        adapter.load_state_dict(load_file(weights_path, device="cpu"))

        progress(0.2, desc="Loading Stable Diffusion 1.5 (first run only)")
        loaded_pipeline = AnimateDiffPipeline.from_pretrained(
            BASE_MODEL,
            motion_adapter=adapter,
            torch_dtype=torch.float16,
            variant="fp16",
            use_safetensors=True,
        )
        loaded_pipeline.scheduler = EulerDiscreteScheduler.from_config(
            loaded_pipeline.scheduler.config,
            timestep_spacing="trailing",
            beta_schedule="linear",
        )
        loaded_pipeline.enable_vae_slicing()
        loaded_pipeline.enable_attention_slicing("max")
        loaded_pipeline.enable_sequential_cpu_offload(gpu_id=0)
        pipeline = loaded_pipeline
        return loaded_pipeline


def generate_video(
    prompt,
    resolution,
    frames,
    vae_mode,
    spatial_upscale,
    seed,
    progress=gr.Progress(),
):
    if not prompt or not prompt.strip():
        raise gr.Error("Enter a prompt describing the video.")

    width, height = QUALITY_PRESETS[resolution]
    try:
        pipe = load_pipeline(progress)
        if vae_mode == "Tiling (lower VRAM)":
            pipe.disable_vae_slicing()
            pipe.enable_vae_tiling()
        else:
            pipe.disable_vae_tiling()
            pipe.enable_vae_slicing()
        progress(0.4, desc="Generating a short low-resolution clip")
        generator = torch.Generator(device="cpu").manual_seed(int(seed))
        result = pipe(
            prompt=prompt.strip(),
            width=width,
            height=height,
            num_frames=int(frames),
            num_inference_steps=4,
            guidance_scale=1.0,
            generator=generator,
            output_type="pil",
        )
    except torch.cuda.OutOfMemoryError as error:
        torch.cuda.empty_cache()
        raise gr.Error(
            "The GPU ran out of memory. Close GPU-heavy applications and "
            "try 256x256 with 8 frames.") from error

    frames_out = result.frames[0]
    if spatial_upscale == "Lanczos 2x":
        frames_out = [
            frame.resize(
                (frame.width * 2, frame.height * 2),
                resample=Image.Resampling.LANCZOS,
            ) for frame in frames_out
        ]

    output = tempfile.NamedTemporaryFile(
        prefix="animatediff_", suffix=".mp4", delete=False)
    output.close()
    try:
        export_to_video(frames_out, output.name, fps=8)
    except Exception:
        os.unlink(output.name)
        raise
    progress(1.0, desc="Video ready")
    return output.name


def build_interface():
    with gr.Blocks(title="Lightweight Text-to-Video") as demo:
        gr.Markdown(
            "# Lightweight Text-to-Video\n"
            "This PC uses AnimateDiff-Lightning with FP16, 4 sampling steps, "
            "and sequential CPU offload. The first generation downloads the "
            "model files. Server access is local-only."
        )
        prompt = gr.Textbox(
            label="Prompt",
            placeholder="Describe the video you want to generate",
            lines=3,
        )
        with gr.Accordion("Advanced Settings", open=False):
            gr.Markdown(
                "Memory profile: LowRAM_LowVRAM. Precision, inference steps, "
                "offload, and local-only access are fixed for this GPU."
            )
            with gr.Row():
                resolution = gr.Dropdown(
                    choices=list(QUALITY_PRESETS),
                    value="256x256 (Fast Preview)",
                    label="Resolution",
                )
                frames = gr.Dropdown(
                    [8, 12, 16],
                    value=8,
                    label="Frames",
                )
            with gr.Row():
                vae_mode = gr.Radio(
                    ["Slicing (default)", "Tiling (lower VRAM)"],
                    value="Slicing (default)",
                    label="VAE Decode Memory Mode",
                )
                spatial_upscale = gr.Radio(
                    ["None", "Lanczos 2x"],
                    value="None",
                    label="Spatial Upsampling",
                )
            seed = gr.Number(value=42, precision=0, label="Seed")
        generate = gr.Button("Generate short video", variant="primary")
        video = gr.Video(label="Generated clip")
        generate.click(
            fn=generate_video,
            inputs=[
                prompt, resolution, frames, vae_mode, spatial_upscale, seed
            ],
            outputs=video,
        )
    return demo


if __name__ == "__main__":
    build_interface().queue().launch(
        server_name="127.0.0.1",
        share=False,
        server_port=7860,
    )
