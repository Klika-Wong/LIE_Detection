"""Configuration shared by the offline preview and the existing Optuna entry point."""

import argparse
import sys


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def parse_options(argv=None):
    parser = argparse.ArgumentParser(description="Configure the multimodal experiment.")
    parser.add_argument("--dry-run", action="store_true",
                        help="print settings only, without dependencies, device probes, data or training")
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto",
                        help="auto prefers CUDA, then MPS, then CPU")
    parser.add_argument("--low-memory", action=argparse.BooleanOptionalAction,
                        default=sys.platform == "darwin",
                        help="default to batch 1, 0 workers, 4 frames and 1 trial/epoch on macOS")
    parser.add_argument("--batch-size", type=positive)
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--max-video-len", type=positive, help="frames per video, at most 16")
    parser.add_argument("--trials", type=positive)
    parser.add_argument("--epochs", type=positive)
    parser.add_argument("--data-list-path", default="samples.json")
    args = parser.parse_args(argv)
    if args.num_workers is not None and args.num_workers < 0:
        parser.error("--num-workers must be non-negative")
    if args.max_video_len is not None and args.max_video_len > 16:
        parser.error("--max-video-len exceeds the 16-frame positional embedding")
    if args.num_workers is None:
        args.num_workers = 0 if args.low_memory else 4
    if args.low_memory and args.batch_size is None:
        args.batch_size = 1
    args.max_video_len = args.max_video_len or (4 if args.low_memory else 16)
    args.trials = args.trials or (1 if args.low_memory else 20)
    args.epochs = args.epochs or (1 if args.low_memory else 20)
    return args


def resolve_device(request, torch):
    if request == "cpu":
        return "cpu"
    if request in ("auto", "cuda") and torch.cuda.is_available():
        return "cuda"
    mps = getattr(torch.backends, "mps", None)
    if request in ("auto", "mps") and mps is not None and mps.is_available():
        return "mps"
    if request == "auto":
        return "cpu"
    raise ValueError(f"Requested device {request!r} is unavailable. Try --device cpu.")


def batch_sizes(args):
    return [args.batch_size] if args.batch_size is not None else [16, 32]


def preview(args):
    # Just the stacked float32 RGB input, excluding copies, other modalities and models.
    frame_bytes = 3 * 224 * 224 * 4
    return {
        **vars(args),
        "device_checked": False,
        "batch_sizes": batch_sizes(args),
        "video_input_bytes_per_batch": [
            batch * args.max_video_len * frame_bytes for batch in batch_sizes(args)
        ],
    }
