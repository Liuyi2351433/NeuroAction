#!/usr/bin/env python3
"""Decode every FBM code once; render with the existing training visualizer.

Run from the T2M directory:
    python visualize_fbm_codebook_units.py

Defaults follow run_nips_06_fbm.log / run_nips_10_fbm.log. Each code yields
four motion frames, not a repeated-code sequence. GIF FPS defaults to 30,
matching utils.eval_trans; the motion itself was sampled at 20 Hz.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace


CONFIG = dict(
    dataname="t2m", quantizer="ema_reset", mu=0.99,
    nb_code=32, code_dim=512, output_emb_width=512,
    down_t=2, stride_t=2, width=512, depth=3,
    dilation_growth_rate=3, vq_act="relu", vq_norm=None,
)
DEFAULT_CKPT = "/content/drive/MyDrive/last_vqvae/net_last_32_3.pth"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, help="T2M directory containing models/ and utils/")
    parser.add_argument("--visualizer-dir", type=Path,
                        help="Directory containing training's visualize_npy_joints.py")
    parser.add_argument("--ckpt", type=Path, default=Path(DEFAULT_CKPT))
    parser.add_argument("--meta-dir", type=Path, default=Path("/content/FBM_meta"))
    parser.add_argument("--out-dir", type=Path, default=Path("/content/fbm_codebook_units"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--fps", type=float, default=30.0,
                        help="GIF playback FPS; training visualization uses 30 (motion sampling: 20)")
    parser.add_argument("--code-ids", nargs="+", type=int, help="Optional subset; default: all 32 codes")
    return parser.parse_args()


def find_repo_root(explicit):
    if explicit is not None:
        candidates = [explicit.resolve()]
    else:
        candidates = []
        for base in (Path.cwd(), Path(__file__).resolve().parent):
            for parent in (base, *base.parents):
                candidates.extend((parent, parent / "T2M"))
    for candidate in candidates:
        if ((candidate / "models/vqvae.py").is_file()
                and (candidate / "utils/motion_process.py").is_file()):
            return candidate
    raise FileNotFoundError("Cannot find T2M. Run there, or pass --repo-root /path/to/T2M")


def load_training_visualizer(repo_root, explicit):
    # Use the same visualizer as T2M.utils.eval_trans.
    if explicit is not None:
        candidates = [explicit.resolve()]
    else:
        candidates = [repo_root / "visualization", repo_root, Path.cwd()]
    for directory in candidates:
        module_path = directory / "visualize_npy_joints.py"
        if module_path.is_file():
            sys.path.insert(0, str(directory))
            spec = importlib.util.spec_from_file_location("fbm_training_visualizer", module_path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            return module.visualize_npy_joints, module_path
    raise FileNotFoundError(
        "Training visualizer visualize_npy_joints.py not found. "
        "Pass --visualizer-dir /path/to/T2M/visualization; no substitute renderer is used."
    )


@contextmanager
def capture_animation_pngs(directory):
    """Keep source frames before Pillow's GIF writer can merge identical images."""
    from matplotlib.animation import PillowWriter
    original = PillowWriter.grab_frame
    captured = []

    def grab_frame(writer, **savefig_kwargs):
        result = original(writer, **savefig_kwargs)
        path = directory / f"frame_{len(captured):03d}.png"
        # This is the very figure/frame rendered by the training interface.
        options = dict(savefig_kwargs)
        options.pop("format", None)
        options.pop("dpi", None)
        writer.fig.savefig(path, format="png", dpi=writer.dpi, **options)
        captured.append(path)
        return result

    PillowWriter.grab_frame = grab_frame
    try:
        yield captured
    finally:
        PillowWriter.grab_frame = original


def export_gif_pngs(gif_path, directory, expected_frames):
    """Fallback for renderers not using matplotlib's PillowWriter."""
    from PIL import Image, ImageSequence
    with Image.open(gif_path) as animation:
        frames, durations = [], []
        for frame in ImageSequence.Iterator(animation):
            frames.append(frame.convert("RGB").copy())
            durations.append(max(1, int(frame.info.get("duration", 1))))
    if not frames or len(frames) > expected_frames:
        raise RuntimeError(f"Unexpected GIF frame count {len(frames)}; expected {expected_frames}")
    repeats = [1] * len(frames)
    if len(frames) < expected_frames:
        # GIF optimizers merge consecutive identical source frames and add durations.
        quotas = [d * expected_frames / sum(durations) for d in durations]
        repeats = [max(1, int(q)) for q in quotas]
        while sum(repeats) < expected_frames:
            index = max(range(len(frames)), key=lambda i: quotas[i] - repeats[i])
            repeats[index] += 1
        while sum(repeats) > expected_frames:
            eligible = [i for i in range(len(frames)) if repeats[i] > 1]
            index = max(eligible, key=lambda i: repeats[i] - quotas[i])
            repeats[index] -= 1
    paths = []
    for frame, repeat in zip(frames, repeats):
        for _ in range(repeat):
            path = directory / f"frame_{len(paths):03d}.png"
            frame.save(path)
            paths.append(path)
    return paths


def render_code(visualizer, motion_path, directory, frame_count, fps):
    import matplotlib.pyplot as plt
    before = {p: p.stat().st_mtime_ns for p in directory.rglob("*.gif")}
    try:
        with capture_animation_pngs(directory) as captured:
            # Exactly the interface used in FBM training's evaluation_vqvae().
            visualizer(str(motion_path), output_dir=str(directory), fps=fps)
        gifs = [p for p in directory.rglob("*.gif")
                if p not in before or p.stat().st_mtime_ns != before[p]]
        if len(gifs) != 1:
            raise RuntimeError(f"Training visualizer produced {len(gifs)} updated GIFs in {directory}")
        gif_path = directory / "motion.gif"
        if gifs[0] != gif_path:
            gifs[0].replace(gif_path)
        if len(captured) == frame_count:
            png_paths = captured
        else:
            for path in captured:
                path.unlink()
            png_paths = export_gif_pngs(gif_path, directory, frame_count)
        return gif_path, png_paths
    finally:
        plt.close("all")


def main():
    args = parse_args()
    if args.fps <= 0:
        raise ValueError("--fps must be positive")
    repo_root = find_repo_root(args.repo_root)
    sys.path.insert(0, str(repo_root.parent))

    import numpy as np
    import torch
    import matplotlib
    matplotlib.use("Agg")
    from T2M.models.vqvae import HumanVQVAE
    from T2M.utils.motion_process import recover_from_ric

    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("Use a CUDA runtime: the existing EMA quantizer initializes its codebook with .cuda().")
    if not args.ckpt.is_file():
        raise FileNotFoundError(f"VQ-VAE checkpoint not found: {args.ckpt}")
    visualizer, visualizer_path = load_training_visualizer(repo_root, args.visualizer_dir)
    mean = np.load(args.meta_dir / "mean.npy").astype(np.float32).reshape(-1)
    std = np.load(args.meta_dir / "std.npy").astype(np.float32).reshape(-1)
    if mean.shape != (263,) or std.shape != (263,):
        raise ValueError(f"Expected 263-D FBM normalization; got {mean.shape}, {std.shape}")
    if not np.isfinite(mean).all() or not np.isfinite(std).all():
        raise ValueError("Non-finite FBM normalization values")

    options = SimpleNamespace(**CONFIG)
    with torch.cuda.device(device):
        net = HumanVQVAE(
            options, options.nb_code, options.code_dim, options.output_emb_width,
            options.down_t, options.stride_t, options.width, options.depth,
            options.dilation_growth_rate, options.vq_act, options.vq_norm,
        )
    # Same checkpoint key and strict loading as FBM training.
    try:
        checkpoint = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    except TypeError:
        checkpoint = torch.load(args.ckpt, map_location="cpu")
    net.load_state_dict(checkpoint["net"], strict=True)
    net.to(device).eval()
    for parameter in net.parameters():
        parameter.requires_grad_(False)
    del checkpoint

    codebook = net.vqvae.quantizer.codebook
    if tuple(codebook.shape) != (options.nb_code, options.code_dim):
        raise ValueError(f"Unexpected codebook shape: {tuple(codebook.shape)}")
    ids = list(range(options.nb_code)) if args.code_ids is None else list(dict.fromkeys(args.code_ids))
    if any(code < 0 or code >= options.nb_code for code in ids):
        raise ValueError(f"Code IDs must lie in [0, {options.nb_code - 1}]")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    records = []
    expected_frames = 2 ** options.down_t
    for code_id in ids:
        directory = args.out_dir / f"code_{code_id:03d}"
        directory.mkdir(parents=True, exist_ok=True)
        with torch.inference_mode():
            # Do not batch code IDs through forward_decoder(): its implementation
            # flattens input IDs into one sequence. Each call below contains ONE code.
            token = torch.tensor([[code_id]], dtype=torch.long, device=device)
            normalized = net.forward_decoder(token)[0].float().cpu().numpy()
            if normalized.shape != (expected_frames, 263):
                raise RuntimeError(f"Code {code_id}: unexpected decoder output {normalized.shape}")
            denormalized = normalized * std + mean
            joints = recover_from_ric(torch.from_numpy(denormalized), 22).numpy()
        if not np.isfinite(joints).all():
            raise RuntimeError(f"Code {code_id}: non-finite decoded joints")
        motion_path = directory / "motion.npy"
        np.save(motion_path, joints)  # [4, 22, 3], exactly the training renderer input.
        np.save(directory / "motion_263d.npy", denormalized)
        gif_path, png_paths = render_code(visualizer, motion_path, directory, expected_frames, args.fps)
        records.append(dict(code_id=code_id, frames=expected_frames,
                            gif=str(gif_path.resolve()),
                            pngs=[str(p.resolve()) for p in png_paths]))
        print(f"code {code_id:03d}: {expected_frames} frames | {gif_path}", flush=True)

    manifest = dict(
        checkpoint=str(args.ckpt.resolve()), config=CONFIG,
        source_logs=["run_nips_06_fbm.log", "run_nips_10_fbm.log"],
        meta_dir=str(args.meta_dir.resolve()), visualizer=str(visualizer_path.resolve()),
        motion_sampling_fps=20, gif_playback_fps=args.fps,
        decoding="single code, zero-padded convolution boundaries; no token repetition",
        codes=records,
    )
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Done: {len(records)} codes, {len(records) * expected_frames} PNGs -> {args.out_dir}")


if __name__ == "__main__":
    main()
