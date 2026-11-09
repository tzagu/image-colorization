"""CNN colourization training with best-validation checkpoint.

Run from the repository root with: python -m src.training.train_cnn_final ...
"""

import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader

from src.data.dataset import ColorizationDataset
from src.data.preprocess import lab_to_rgb
from src.models.cnn import ColorizationCNN


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def find_images(directory: Path) -> list[Path]:
    if not directory.is_dir():
        raise ValueError(f"Image directory does not exist: {directory}")
    paths = sorted(
        path for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    if not paths:
        raise ValueError(f"No images found in: {directory}")
    return paths


def mean_loss(model, loader, criterion, device, optimizer=None) -> float:
    is_training = optimizer is not None
    model.train(is_training)
    total_loss = 0.0
    total_images = 0

    with torch.set_grad_enabled(is_training):
        for lightness, target_ab in loader:
            lightness = lightness.to(device)
            target_ab = target_ab.to(device)
            prediction = model(lightness)
            loss = criterion(prediction, target_ab)

            if is_training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

            batch_size = lightness.size(0)
            total_loss += loss.item() * batch_size
            total_images += batch_size

    return total_loss / total_images


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-dir", type=Path, required=True)
    parser.add_argument("--val-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()

    if args.epochs <= 0 or args.batch_size <= 0:
        parser.error("--epochs and --batch-size must be positive")
    if args.image_size <= 0 or args.image_size % 4 != 0:
        parser.error("--image-size must be positive and divisible by 4")
    if args.learning_rate <= 0:
        parser.error("--learning-rate must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is not available")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.device == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    train_paths = find_images(args.train_dir)
    val_paths = find_images(args.val_dir)
    if set(p.resolve() for p in train_paths) & set(p.resolve() for p in val_paths):
        parser.error("The train and validation paths must not overlap")

    train_ds = ColorizationDataset(train_paths, image_size=args.image_size)
    val_ds = ColorizationDataset(val_paths, image_size=args.image_size)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        generator=torch.Generator().manual_seed(args.seed),
    )
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    device = torch.device(args.device)
    model = ColorizationCNN().to(device)
    criterion = nn.L1Loss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    args.output.mkdir(parents=True, exist_ok=True)

    settings = {
        "train_dir": str(args.train_dir.resolve()),
        "val_dir": str(args.val_dir.resolve()),
        "train_images": len(train_paths),
        "val_images": len(val_paths),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "image_size": args.image_size,
        "learning_rate": args.learning_rate,
        "seed": args.seed,
        "device": args.device,
    }
    (args.output / "run_config.json").write_text(
        json.dumps(settings, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"Device: {device}; training images: {len(train_ds)}; "
        f"validation images: {len(val_ds)}; batch size: {args.batch_size}",
        flush=True,
    )

    history = []
    best_val_loss = float("inf")
    for epoch in range(1, args.epochs + 1):
        train_loss = mean_loss(model, train_loader, criterion, device, optimizer)
        val_loss = mean_loss(model, val_loader, criterion, device)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "val_loss": val_loss,
                    "config": settings,
                },
                args.output / "best_cnn.pt",
            )
        print(
            f"Epoch {epoch}/{args.epochs}: "
            f"train_loss={train_loss:.6f} val_loss={val_loss:.6f}",
            flush=True,
        )

    with (args.output / "losses.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["epoch", "train_loss", "val_loss"])
        writer.writeheader()
        writer.writerows(history)

    torch.save(
        {
            "epoch": args.epochs,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "train_loss": history[-1]["train_loss"],
            "val_loss": history[-1]["val_loss"],
            "config": settings,
        },
        args.output / "checkpoint.pt",
    )

    # Save one consistent held-out validation example for visual inspection.
    model.eval()
    val_lightness, val_ab = val_ds[0]
    with torch.no_grad():
        predicted_ab = model(val_lightness.unsqueeze(0).to(device))
    predicted_ab = predicted_ab[0].cpu().numpy()
    Image.fromarray(lab_to_rgb(val_lightness.numpy(), predicted_ab)).save(
        args.output / "prediction.png"
    )
    Image.fromarray(lab_to_rgb(val_lightness.numpy(), val_ab.numpy())).save(
        args.output / "reference.png"
    )
    print(f"Best validation L1: {best_val_loss:.6f}; saved best_cnn.pt", flush=True)
    print(f"Saved results to: {args.output}", flush=True)


if __name__ == "__main__":
    main()
