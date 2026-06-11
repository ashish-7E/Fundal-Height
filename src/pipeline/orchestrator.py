"""
Main orchestrator for the Fundal/Belly Pipeline.

This file is a lightweight wrapper around `src/pipeline/belly_orchestrator.py`.
It keeps only the fundal/belly workflow and removes legacy leg-specific stages
and AMB3R-only clinical measurement branches.
"""

import os
import sys
import argparse

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(os.path.dirname(SCRIPT_DIR))
SRC_DIR = os.path.join(PROJECT_DIR, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from pipeline.belly_orchestrator import run_belly_pipeline


def main():
    parser = argparse.ArgumentParser(description="Fundal/Belly Analysis Pipeline")
    src_group = parser.add_mutually_exclusive_group(required=True)
    src_group.add_argument("--image_dir", help="Directory of input images")
    src_group.add_argument("--video", help="Path to video file (frames extracted automatically)")
    parser.add_argument("--n_frames", type=int, default=30,
                        help="Frames to extract from video (default 30). Must match the picker.)")
    parser.add_argument("--recon_max_frames", type=int, default=20,
                        help="Cap on frames used for 3D reconstruction (default 20).")
    parser.add_argument("--output_dir", required=True,
                        help="Directory to save pipeline outputs")
    parser.add_argument("--scale_calibration", default=None,
                        help="Path to scale_calibration.json (required for metric volume)")
    parser.add_argument("--recon_model", default="vggt", choices=["amb3r", "vggt"],
                        help="3D reconstruction model: vggt (default) or amb3r")
    parser.add_argument("--subject", default="pregnant",
                        choices=["pregnant", "balloon", "balloon_held"],
                        help="Subject type for SAM3 prompts and pose behavior")
    parser.add_argument("--sam_prompt", default=None,
                        help="SAM3 primary text prompt (default derived from subject)")
    parser.add_argument("--sam_fallback_prompts", default=None,
                        help="Comma-separated fallback prompts for SAM3.")
    parser.add_argument("--sam_confidence", type=float, default=0.25,
                        help="SAM3 confidence threshold")
    parser.add_argument("--seed_points", default=None,
                        help="Path to belly_seed.json for SAM3 seed prompts")
    parser.add_argument("--use_seed_points", dest="use_seed_points", action="store_true",
                        default=None,
                        help="Force-enable SAM3 seed-point prompts")
    parser.add_argument("--no_seed_points", dest="use_seed_points", action="store_false",
                        help="Force-disable SAM3 seed-point prompts")
    parser.add_argument("--low_memory", action="store_true", default=False,
                        help="Use VGGT per-frame low-memory mode")
    parser.add_argument("--poisson_depth", type=int, default=8,
                        help="Poisson octree depth for mesh reconstruction")
    parser.add_argument("--conf_pct_keep", type=int, default=75,
                        help="Top X%% of confidence points to keep")
    parser.add_argument("--skip_3d", action="store_true",
                        help="Skip 3D reconstruction")

    args = parser.parse_args()

    run_belly_pipeline(
        image_dir=args.image_dir,
        video=args.video,
        n_frames=args.n_frames,
        recon_max_frames=args.recon_max_frames,
        output_dir=args.output_dir,
        scale_calibration=args.scale_calibration,
        recon_model=args.recon_model,
        subject=args.subject,
        sam_prompt=args.sam_prompt,
        sam_fallback_prompts=(
            tuple(s.strip() for s in args.sam_fallback_prompts.split(",") if s.strip())
            if args.sam_fallback_prompts else None
        ),
        seed_points=args.seed_points,
        use_seed_points=args.use_seed_points,
        low_memory=args.low_memory,
        sam_confidence=args.sam_confidence,
        poisson_depth=args.poisson_depth,
        conf_pct_keep=args.conf_pct_keep,
        skip_3d=args.skip_3d,
    )


if __name__ == "__main__":
    main()
