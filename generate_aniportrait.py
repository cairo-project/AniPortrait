"""
AniPortrait: Audio-driven portrait animation.

Public API:
  load_models(args)  -> dict   – load all model weights onto GPU
  generate_video(models, ref_image_path, audio_path, save_path, **kwargs) -> str
                               – synthesise one video from an image + audio pair
  generate(args)     -> str    – convenience: load_models + generate_video in one call

CLI:
  python generate_aniportrait.py --ref_image face.jpg --audio speech.wav [options]
"""

import argparse
import os
os.environ.setdefault("EGL_PLATFORM", "surfaceless")  # mediapipe EGL init on headless servers
import random
import tempfile
from datetime import datetime
from pathlib import Path

import cv2
import ffmpeg
import numpy as np
import torch
from tqdm import tqdm
from diffusers import AutoencoderKL, DDIMScheduler
from einops import repeat
from omegaconf import OmegaConf
from PIL import Image
from torchvision import transforms
from transformers import CLIPVisionModelWithProjection

from src.models.pose_guider import PoseGuider
from src.models.unet_2d_condition import UNet2DConditionModel
from src.models.unet_3d import UNet3DConditionModel
from src.pipelines.pipeline_pose2vid_long import Pose2VideoPipeline
from src.utils.util import save_videos_grid
from src.audio_models.model import Audio2MeshModel
from src.audio_models.pose_model import Audio2PoseModel
from src.utils.audio_util import prepare_audio_feature
from src.utils.mp_utils import LMKExtractor
from src.utils.draw_util import FaceMeshVisualizer
from src.utils.pose_util import project_points, smooth_pose_seq
from src.utils.frame_interpolation import batch_images_interpolation_tool

_DEFAULT_MODEL_DIR = "/fsx/shared/users/landz/models/Aniportrait"

# Inlined from configs/inference/inference_v2.yaml so the library is self-contained.
_INFER_CONFIG = OmegaConf.create({
    "unet_additional_kwargs": {
        "use_inflated_groupnorm": True,
        "unet_use_cross_frame_attention": False,
        "unet_use_temporal_attention": False,
        "use_motion_module": True,
        "motion_module_resolutions": [1, 2, 4, 8],
        "motion_module_mid_block": True,
        "motion_module_decoder_only": False,
        "motion_module_type": "Vanilla",
        "motion_module_kwargs": {
            "num_attention_heads": 8,
            "num_transformer_block": 1,
            "attention_block_types": ["Temporal_Self", "Temporal_Self"],
            "temporal_position_encoding": True,
            "temporal_position_encoding_max_len": 32,
            "temporal_attention_dim_div": 1,
        },
    },
    "noise_scheduler_kwargs": {
        "beta_start": 0.00085,
        "beta_end": 0.012,
        "beta_schedule": "linear",
        "clip_sample": False,
        "steps_offset": 1,
        "prediction_type": "v_prediction",
        "rescale_betas_zero_snr": True,
        "timestep_spacing": "trailing",
    },
})


def _validate_args(args) -> None:
    """Fill in default model paths using model_dir and validate required fields."""
    model_dir = getattr(args, "model_dir", None) or _DEFAULT_MODEL_DIR

    def _default(attr: str, rel: str) -> None:
        if not getattr(args, attr, None):
            setattr(args, attr, os.path.join(model_dir, rel))

    _default("pretrained_base_model_path", "stable-diffusion-v1-5")
    _default("pretrained_vae_path", "sd-vae-ft-mse")
    _default("image_encoder_path", "image_encoder")
    _default("denoising_unet_path", "denoising_unet.pth")
    _default("reference_unet_path", "reference_unet.pth")
    _default("pose_guider_path", "pose_guider.pth")
    _default("motion_module_path", "motion_module.pth")
    _default("a2m_ckpt", "audio2mesh.pt")
    _default("a2p_ckpt", "audio2pose.pt")
    _default("wav2vec_path", "wav2vec2-base-960h")
    _default("film_net_path", "film_net_fp16.pt")

    if not getattr(args, "weight_dtype", None):
        args.weight_dtype = "fp16"
    if not getattr(args, "W", None):
        args.W = 512
    if not getattr(args, "H", None):
        args.H = 512
    if not hasattr(args, "L"):
        args.L = None
    if not getattr(args, "seed", None):
        args.seed = 42
    if not getattr(args, "cfg", None):
        args.cfg = 3.5
    if not getattr(args, "steps", None):
        args.steps = 25
    if not getattr(args, "fps", None):
        args.fps = 30
    if not hasattr(args, "accelerate"):
        args.accelerate = False
    if not hasattr(args, "cpu_offload"):
        args.cpu_offload = False
    if not getattr(args, "fi_step", None):
        args.fi_step = 3


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="AniPortrait: audio-driven portrait animation."
    )

    # Model directory (shorthand for all model paths)
    parser.add_argument(
        "--model_dir",
        type=str,
        default=None,
        help=f"Base directory containing all model weights (default: {_DEFAULT_MODEL_DIR}).",
    )

    # Individual model path overrides
    parser.add_argument("--pretrained_base_model_path", type=str, default=None)
    parser.add_argument("--pretrained_vae_path", type=str, default=None)
    parser.add_argument("--image_encoder_path", type=str, default=None)
    parser.add_argument("--denoising_unet_path", type=str, default=None)
    parser.add_argument("--reference_unet_path", type=str, default=None)
    parser.add_argument("--pose_guider_path", type=str, default=None)
    parser.add_argument("--motion_module_path", type=str, default=None)
    parser.add_argument("--a2m_ckpt", type=str, default=None)
    parser.add_argument("--a2p_ckpt", type=str, default=None)
    parser.add_argument("--wav2vec_path", type=str, default=None)
    parser.add_argument("--film_net_path", type=str, default=None)

    # Inputs
    parser.add_argument(
        "--ref_image", type=str, required=True, help="Reference portrait image path."
    )
    parser.add_argument(
        "--audio", type=str, required=True, help="Driving audio path (.wav)."
    )
    parser.add_argument("--save_file", type=str, default=None, help="Output .mp4 path.")

    # Generation hyperparameters
    parser.add_argument("-W", type=int, default=512, help="Output width.")
    parser.add_argument("-H", type=int, default=512, help="Output height.")
    parser.add_argument(
        "-L", type=int, default=None, help="Max frames (default: full audio)."
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cfg", type=float, default=3.5, help="Guidance scale.")
    parser.add_argument("--steps", type=int, default=25, help="DDIM inference steps.")
    parser.add_argument("--fps", type=int, default=30, help="Output frame rate.")
    parser.add_argument(
        "-acc", "--accelerate", action="store_true", help="Enable frame interpolation."
    )
    parser.add_argument(
        "--cpu_offload",
        action="store_true",
        help="Offload models to CPU between steps (reduces VRAM, slower).",
    )
    parser.add_argument(
        "--fi_step", type=int, default=3, help="Frame interpolation step."
    )
    parser.add_argument(
        "--weight_dtype", type=str, default="fp16", choices=["fp16", "fp32"]
    )

    args = parser.parse_args()
    _validate_args(args)
    return args


# ---------------------------------------------------------------------------
# Modular functions (callable externally)
# ---------------------------------------------------------------------------


def load_models(args) -> dict:
    """Load all AniPortrait models onto GPU.

    Args:
        args: argparse.Namespace (or any object) with model-path attributes.
              Call _validate_args(args) first to fill in defaults.

    Returns:
        dict with keys:
            pipe            – Pose2VideoPipeline (on CUDA)
            a2m_model       – Audio2MeshModel (on CUDA)
            a2p_model       – Audio2PoseModel (on CUDA)
            lmk_extractor   – LMKExtractor
            vis             – FaceMeshVisualizer
            frame_inter_model – interpolation model or None
            wav2vec_path    – path to wav2vec2 directory
    """
    _validate_args(args)

    weight_dtype = torch.float16 if args.weight_dtype == "fp16" else torch.float32

    a2m_cfg = OmegaConf.create({
        "out_dim": 1404,
        "latent_dim": 512,
        "model_path": args.wav2vec_path,
        "only_last_fetures": True,
        "from_pretrained": True,
    })
    a2p_cfg = OmegaConf.create({
        "out_dim": 6,
        "latent_dim": 512,
        "model_path": args.wav2vec_path,
        "only_last_fetures": True,
        "from_pretrained": True,
    })

    def _load(label, fn):
        print(f"Loading {label}...", flush=True)
        return fn()

    a2m_model = Audio2MeshModel(a2m_cfg)
    a2m_model.load_state_dict(
        torch.load(args.a2m_ckpt, weights_only=False), strict=False
    )
    a2m_model.cuda().eval()
    print("Loaded audio2mesh.", flush=True)

    a2p_model = Audio2PoseModel(a2p_cfg)
    a2p_model.load_state_dict(
        torch.load(args.a2p_ckpt, weights_only=False), strict=False
    )
    a2p_model.cuda().eval()
    print("Loaded audio2pose.", flush=True)

    vae = _load(
        "VAE",
        lambda: AutoencoderKL.from_pretrained(args.pretrained_vae_path).to(
            "cuda", dtype=weight_dtype
        ),
    )

    reference_unet = _load(
        "reference UNet",
        lambda: UNet2DConditionModel.from_pretrained(
            args.pretrained_base_model_path, subfolder="unet"
        ).to(dtype=weight_dtype, device="cuda"),
    )

    denoising_unet = _load(
        "denoising UNet (slow ~30s)",
        lambda: UNet3DConditionModel.from_pretrained_2d(
            args.pretrained_base_model_path,
            args.motion_module_path,
            subfolder="unet",
            unet_additional_kwargs=_INFER_CONFIG.unet_additional_kwargs,
        ).to(dtype=weight_dtype, device="cuda"),
    )

    pose_guider = _load(
        "pose guider",
        lambda: PoseGuider(noise_latent_channels=320, use_ca=True).to(
            device="cuda", dtype=weight_dtype
        ),
    )

    image_enc = _load(
        "image encoder",
        lambda: CLIPVisionModelWithProjection.from_pretrained(
            args.image_encoder_path
        ).to(dtype=weight_dtype, device="cuda"),
    )

    scheduler = DDIMScheduler(
        **OmegaConf.to_container(_INFER_CONFIG.noise_scheduler_kwargs)
    )

    _load(
        "denoising UNet weights",
        lambda: denoising_unet.load_state_dict(
            torch.load(
                args.denoising_unet_path, map_location="cuda", weights_only=False
            ),
            strict=False,
        ),
    )
    _load(
        "reference UNet weights",
        lambda: reference_unet.load_state_dict(
            torch.load(
                args.reference_unet_path, map_location="cuda", weights_only=False
            )
        ),
    )
    _load(
        "pose guider weights",
        lambda: pose_guider.load_state_dict(
            torch.load(args.pose_guider_path, map_location="cuda", weights_only=False)
        ),
    )

    pipe = _load(
        "pipeline",
        lambda: Pose2VideoPipeline(
            vae=vae,
            image_encoder=image_enc,
            reference_unet=reference_unet,
            denoising_unet=denoising_unet,
            pose_guider=pose_guider,
            scheduler=scheduler,
        ),
    )

    pipe.enable_attention_slicing()
    print("Models loaded.", flush=True)

    if getattr(args, "cpu_offload", False):
        pipe.enable_model_cpu_offload()

    lmk_extractor = _load("landmark extractor", lambda: LMKExtractor())

    vis = FaceMeshVisualizer(forehead_edge=False)

    frame_inter_model = None
    if getattr(args, "accelerate", False):
        model = torch.jit.load(args.film_net_path, map_location="cpu")
        model.eval()
        frame_inter_model = model.half().cuda()

    return {
        "pipe": pipe,
        "a2m_model": a2m_model,
        "a2p_model": a2p_model,
        "lmk_extractor": lmk_extractor,
        "vis": vis,
        "frame_inter_model": frame_inter_model,
        "wav2vec_path": args.wav2vec_path,
    }


def generate_video(
    models: dict,
    ref_image_path: str,
    audio_path: str,
    save_path: str,
    *,
    width: int = 512,
    height: int = 512,
    num_frames: int | None = None,
    num_inference_steps: int = 25,
    guidance_scale: float = 3.5,
    fps: int = 30,
    seed: int = 42,
    accelerate: bool = False,
    fi_step: int = 3,
    pose_temp: str | None = None,
) -> str:
    """Generate an audio-driven portrait video for one image + audio pair.

    Args:
        models: dict returned by load_models().
        ref_image_path: path to the reference portrait image.
        audio_path: path to the driving audio (.wav).
        save_path: output path; .mp4 extension is appended if missing.
        width: output width in pixels.
        height: output height in pixels.
        num_frames: number of frames to generate (None = full audio length).
        num_inference_steps: number of DDIM denoising steps.
        guidance_scale: classifier-free guidance scale.
        fps: output frame rate.
        seed: random seed for reproducibility.
        accelerate: use frame interpolation to generate smoother video.
        fi_step: frame interpolation stride (only used when accelerate=True).
        pose_temp: optional path to a .npy head-pose template.

    Returns:
        Absolute path to the saved .mp4 file.
    """
    pipe = models["pipe"]
    a2m_model = models["a2m_model"]
    a2p_model = models["a2p_model"]
    lmk_extractor = models["lmk_extractor"]
    vis = models["vis"]
    frame_inter_model = models.get("frame_inter_model")
    wav2vec_path = models["wav2vec_path"]

    generator = torch.manual_seed(seed)

    # Load and preprocess reference image
    ref_image_pil = Image.open(ref_image_path).convert("RGB")
    ref_image_np = cv2.cvtColor(np.array(ref_image_pil), cv2.COLOR_RGB2BGR)
    ref_image_np = cv2.resize(ref_image_np, (width, height))

    face_result = lmk_extractor(ref_image_np)
    assert face_result is not None, f"No face detected in {ref_image_path}."
    lmks = face_result["lmks"].astype(np.float32)
    ref_pose = vis.draw_landmarks(
        (ref_image_np.shape[1], ref_image_np.shape[0]), lmks, normed=True
    )

    # Extract audio features and infer 3D mesh
    print("Extracting audio features...")
    sample = prepare_audio_feature(audio_path, wav2vec_model_path=wav2vec_path)
    audio_feature = (
        torch.from_numpy(sample["audio_feature"]).float().cuda().unsqueeze(0)
    )

    print(f"Inferring 3D mesh ({sample['seq_len']} frames)...")
    pred = a2m_model.infer(audio_feature, sample["seq_len"])
    pred = pred.squeeze().detach().cpu().numpy()
    pred = pred.reshape(pred.shape[0], -1, 3) + face_result["lmks3d"]

    # Generate head pose sequence
    if pose_temp is not None:
        pose_seq = np.load(pose_temp)
        mirrored = np.concatenate((pose_seq, pose_seq[-2:0:-1]), axis=0)
        pose_seq = np.tile(mirrored, (sample["seq_len"] // len(mirrored) + 1, 1))[
            : sample["seq_len"]
        ]
    else:
        id_seed = torch.LongTensor([random.randint(0, 99)]).cuda()
        chunk_duration = 5  # seconds
        sr = 16000
        chunk_size = sr * chunk_duration

        audio_chunks = list(audio_feature.split(chunk_size, dim=1))
        seq_len_list = [chunk_duration * fps] * (len(audio_chunks) - 1) + [
            sample["seq_len"] % (chunk_duration * fps)
        ]
        # Merge last two chunks to avoid a very short tail
        audio_chunks[-2] = torch.cat((audio_chunks[-2], audio_chunks[-1]), dim=1)
        seq_len_list[-2] += seq_len_list[-1]
        del audio_chunks[-1], seq_len_list[-1]

        print(f"Inferring head pose ({len(audio_chunks)} chunk(s))...")
        pose_seq = []
        for chunk_audio, seq_len in tqdm(
            zip(audio_chunks, seq_len_list), total=len(audio_chunks), desc="Pose chunks"
        ):
            chunk = a2p_model.infer(chunk_audio, seq_len, id_seed)
            chunk = chunk.squeeze().detach().cpu().numpy()
            chunk[:, :3] *= 0.5
            pose_seq.append(chunk)
        pose_seq = smooth_pose_seq(np.concatenate(pose_seq, axis=0), 7)

    # Project 3D mesh onto 2D landmark images
    print("Projecting landmarks...")
    projected_vertices = project_points(
        pred, face_result["trans_mat"], pose_seq, [height, width]
    )
    pose_images = [
        vis.draw_landmarks((width, height), verts, normed=False)
        for verts in tqdm(projected_vertices, desc="Drawing landmarks")
    ]

    # Build pose tensors
    pose_transform = transforms.Compose([
        transforms.Resize((height, width)),
        transforms.ToTensor(),
    ])
    max_frames = len(pose_images) if num_frames is None else num_frames
    sub_step = fi_step if accelerate else 1

    pose_tensor_list = [
        pose_transform(Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
        for img in pose_images[:max_frames]
    ]
    pose_list = np.array([
        cv2.resize(img, (width, height)) for img in pose_images[:max_frames:sub_step]
    ])

    pose_tensor = torch.stack(pose_tensor_list, dim=0).transpose(0, 1).unsqueeze(0)

    # Diffusion inference
    print(
        f"Running diffusion ({len(pose_list)} frames, {num_inference_steps} steps)..."
    )
    video = pipe(
        ref_image_pil,
        pose_list,
        ref_pose,
        width,
        height,
        len(pose_list),
        num_inference_steps,
        guidance_scale,
        generator=generator,
    ).videos

    if accelerate and frame_inter_model is not None:
        video = batch_images_interpolation_tool(
            video, frame_inter_model, inter_frames=fi_step - 1
        )

    # Compose side-by-side grid: reference | pose | generated
    ref_tensor = pose_transform(ref_image_pil).unsqueeze(1).unsqueeze(0)
    ref_tensor = repeat(
        ref_tensor, "b c f h w -> b c (repeat f) h w", repeat=video.shape[2]
    )
    video = torch.cat([ref_tensor, pose_tensor[:, :, : video.shape[2]], video], dim=0)

    # Save video with audio track
    save_path = str(save_path)
    if not save_path.endswith(".mp4"):
        save_path += ".mp4"
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)

    noaudio_path = save_path.replace(".mp4", "_noaudio.mp4")
    save_videos_grid(video, noaudio_path, n_rows=3, fps=fps)

    (
        ffmpeg.output(
            ffmpeg.input(noaudio_path).video,
            ffmpeg.input(audio_path).audio,
            save_path,
            vcodec="copy",
            acodec="aac",
            shortest=None,
        ).run(overwrite_output=True)
    )
    os.remove(noaudio_path)

    return os.path.abspath(save_path)


def generate(args) -> str:
    """Load models and generate one video.

    Convenience entry point that calls load_models followed by generate_video.
    Prefer calling load_models + generate_video separately when processing
    multiple inputs to avoid reloading weights for each file.

    Args:
        args: argparse.Namespace with ref_image, audio, and optional save_file.

    Returns:
        Absolute path to the saved .mp4 file.
    """
    _validate_args(args)
    models = load_models(args)

    save_path = getattr(args, "save_file", None)
    if save_path is None:
        ref_name = Path(args.ref_image).stem
        audio_name = Path(args.audio).stem
        date_str = datetime.now().strftime("%Y%m%d_%H%M")
        save_path = f"output/{date_str}_{ref_name}_{audio_name}_{args.H}x{args.W}.mp4"

    return generate_video(
        models,
        args.ref_image,
        args.audio,
        save_path,
        width=args.W,
        height=args.H,
        num_frames=args.L,
        num_inference_steps=args.steps,
        guidance_scale=args.cfg,
        fps=args.fps,
        seed=args.seed,
        accelerate=args.accelerate,
        fi_step=args.fi_step,
    )


def main() -> None:
    args = _parse_args()
    output = generate(args)
    print(f"Saved to: {output}")


if __name__ == "__main__":
    main()
