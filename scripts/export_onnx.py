import argparse
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export project models to ONNX.")
    parser.add_argument(
        "--model",
        type=str,
        default="optic_disc",
        choices=["optic_disc"],
        help="Model family to export.",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=str(ROOT / "checkpoints" / "best_model.pth"),
        help="Path to PyTorch checkpoint (.pth).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(ROOT / "exports" / "optic_disc_unet.onnx"),
        help="Output ONNX path.",
    )
    parser.add_argument("--img_size", type=int, default=256, help="Input image size.")
    parser.add_argument("--opset", type=int, default=17, help="ONNX opset.")
    return parser.parse_args()


def export_optic_disc(args: argparse.Namespace) -> int:
    try:
        import torch
    except Exception as exc:
        print(f"Error: torch is required for ONNX export: {exc}")
        return 1

    from Optic_Disc_Detection.src.model import UNet

    checkpoint = Path(args.checkpoint)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    model = UNet(n_channels=3, n_classes=1)
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu")
        model.load_state_dict(state)
        print(f"Loaded checkpoint: {checkpoint}")
    else:
        print(f"Warning: checkpoint not found ({checkpoint}). Exporting randomly initialized model.")

    model.eval()
    dummy = torch.randn(1, 3, args.img_size, args.img_size, dtype=torch.float32)

    torch.onnx.export(
        model,
        dummy,
        str(output),
        export_params=True,
        opset_version=int(args.opset),
        do_constant_folding=True,
        input_names=["input"],
        output_names=["mask"],
        dynamic_axes={"input": {0: "batch"}, "mask": {0: "batch"}},
    )
    print(f"ONNX export complete: {output}")
    return 0


def main(args: argparse.Namespace) -> int:
    if args.model == "optic_disc":
        return export_optic_disc(args)
    print(f"Unknown model target: {args.model}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main(parse_args()))
