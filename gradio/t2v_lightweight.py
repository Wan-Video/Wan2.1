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

from app_updates import (
    UPDATE_RELEASES_URL,
    check_for_updates,
    install_latest_update,
)


BASE_MODEL = "stable-diffusion-v1-5/stable-diffusion-v1-5"
MOTION_MODEL = "ByteDance/AnimateDiff-Lightning"
MOTION_WEIGHTS = "animatediff_lightning_4step_diffusers.safetensors"
DEFAULT_PROMPT = (
    "Photorealistic cinematic 3D depiction of Odin, the Norse Allfather. "
    "Authentic Viking clothing with textured leather, weathered fur, woven "
    "linen, and intricate metal details. Powerful, anatomically accurate "
    "hands, realistic fingers, weathered skin, expressive facial features, "
    "natural eyes, and a detailed flowing beard. Physically realistic lighting, "
    "shadows, skin pores, fabric movement, and natural body motion. Stable "
    "cinematic camera, smooth movement, lifelike proportions, ultra-detailed "
    "realistic rendering."
)
DEFAULT_NEGATIVE_PROMPT = (
    "VR, cartoon, stylized graphics, plastic skin, distorted faces, extra "
    "fingers, deformed hands, jittery motion, camera shake, flickering, blurry "
    "textures, unnatural movement."
)
QUALITY_PRESETS = {
    "128x128 (Smoke Test - GTX 980M)": (128, 128),
    "256x256 (Fast Preview)": (256, 256),
    "384x256 (Tiny Widescreen)": (384, 256),
    "512x288 (Low Widescreen)": (512, 288),
    "512x512 (Square)": (512, 512),
    "640x360 (360p)": (640, 360),
    "768x432 (432p)": (768, 432),
    "832x480 (480p - Wan2.1 Default)": (832, 480),
    "854x480 (480p Standard)": (854, 480),
    "960x540 (540p qHD)": (960, 540),
    "1024x576 (576p)": (1024, 576),
    "1280x704 (704p - LTX Default)": (1280, 704),
    "1280x720 (720p HD)": (1280, 720),
    "1600x900 (900p HD+)": (1600, 900),
    "1920x1080 (1080p Full HD)": (1920, 1080),
}
SAFE_RESOLUTION = "128x128 (Smoke Test - GTX 980M)"
SAFE_FRAME_COUNT = 8
pipeline = None
pipeline_lock = threading.Lock()
MIN_FREE_VRAM = 2300 * 1024 * 1024


def resolution_warning(resolution, frames=SAFE_FRAME_COUNT):
    width, height = QUALITY_PRESETS[resolution]
    if width * height >= 1280 * 720:
        return (
            f"**Extreme load ({width}x{height}):** 720p and larger are "
            "unlikely to run on a 4 GB GTX 980M and may exhaust system memory."
        )
    if width * height > 128 * 128 or int(frames) > SAFE_FRAME_COUNT:
        return (
            f"**High timeout risk ({width}x{height}, {frames} frames):** "
            "larger settings can make the Windows NVIDIA driver terminate "
            "CUDA work on a GTX 980M. Start with 128x128 and 8 frames; "
            "restart the app after a CUDA launch-timeout error."
        )
    return (
        "Recommended smoke-test settings for this GTX 980M: "
        f"{width}x{height}, {frames} frames."
    )


def refresh_update_status():
    status, update_available = check_for_updates()
    return status, gr.update(visible=update_available)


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
    negative_prompt,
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
    generation_width = (width + 7) // 8 * 8
    generation_height = (height + 7) // 8 * 8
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
            negative_prompt=negative_prompt.strip() or None,
            width=generation_width,
            height=generation_height,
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
            "try 128x128 with 8 frames.") from error
    except RuntimeError as error:
        if "launch timed out" in str(error).lower():
            raise gr.Error(
                "Windows' NVIDIA driver timed out and reset the CUDA GPU. "
                "Close and restart the app to reset CUDA, then use 128x128 "
                "with 8 frames. Larger settings can trigger this on a GTX "
                "980M.") from error
        raise

    frames_out = result.frames[0]
    if (generation_width, generation_height) != (width, height):
        frames_out = [
            frame.crop((0, 0, width, height)) for frame in frames_out
        ]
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
            "and sequential CPU offload. For the GTX 980M, start at "
            "128x128 and 8 frames to reduce Windows CUDA driver timeouts. "
            "The first generation downloads the model files. "
            "Server access is local-only."
        )
        prompt = gr.Textbox(
            label="Positive Prompt",
            value=DEFAULT_PROMPT,
            placeholder="Describe the video you want to generate",
            lines=5,
        )
        gr.Markdown(
            "Edit both prompts freely. Stable Diffusion 1.5 has a short text "
            "encoder and may truncate long prompts."
        )
        negative_prompt = gr.Textbox(
            label="Negative Prompt",
            value=DEFAULT_NEGATIVE_PROMPT,
            placeholder="Describe what should not appear",
            lines=3,
        )
        with gr.Accordion("Advanced Settings", open=False):
            gr.Markdown(
                "Memory profile: LowRAM_LowVRAM. Windows shared GPU memory "
                "is system RAM, not extra CUDA VRAM; this app already uses "
                "sequential CPU offload to use system RAM. It cannot prevent "
                "Windows GPU timeouts at high native resolutions. Precision, "
                "inference steps, offload, and local-only access are fixed."
            )
            with gr.Row():
                resolution = gr.Dropdown(
                    choices=list(QUALITY_PRESETS),
                    value=SAFE_RESOLUTION,
                    label="Resolution",
                )
                frames = gr.Dropdown(
                    [8, 12, 16],
                    value=SAFE_FRAME_COUNT,
                    label="Frames",
                )
            resolution_info = gr.Markdown(
                resolution_warning(SAFE_RESOLUTION, SAFE_FRAME_COUNT))
            resolution.change(
                fn=resolution_warning,
                inputs=[resolution, frames],
                outputs=resolution_info,
            )
            frames.change(
                fn=resolution_warning,
                inputs=[resolution, frames],
                outputs=resolution_info,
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
        with gr.Accordion("App Updates and Official Links", open=False):
            gr.Markdown(
                "[Official Wan website](https://wanxai.com) · "
                "[Official Wan2.1 repository]"
                "(https://github.com/Wan-Video/Wan2.1) · "
                f"[App updates]({UPDATE_RELEASES_URL})"
            )
            update_status = gr.Textbox(
                label="Update status",
                interactive=False,
                lines=2,
                value="Checking for app updates…",
            )
            with gr.Row():
                check_updates = gr.Button("Search for Updates")
                install_update = gr.Button(
                    "Download and Install Update",
                    visible=False,
                    variant="primary",
                )
            check_updates.click(
                fn=refresh_update_status,
                outputs=[update_status, install_update],
                queue=False,
            )
            install_update.click(
                fn=install_latest_update,
                outputs=update_status,
                queue=False,
            )
        generate = gr.Button("Generate short video", variant="primary")
        video = gr.Video(label="Generated clip")
        generate.click(
            fn=generate_video,
            inputs=[
                prompt,
                negative_prompt,
                resolution,
                frames,
                vae_mode,
                spatial_upscale,
                seed,
            ],
            outputs=video,
        )
        demo.load(
            fn=refresh_update_status,
            outputs=[update_status, install_update],
            queue=False,
        )
    return demo


if __name__ == "__main__":
    build_interface().queue().launch(
        server_name="127.0.0.1",
        share=False,
        server_port=7860,
        show_error=True,
    )
