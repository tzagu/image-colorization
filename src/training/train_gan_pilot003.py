"""Pilot 003: conditional GAN colourization training on a small image subset.

Run from repository root: python -m src.training.train_gan_pilot003 --help
Uses the existing CNN generator, preprocessing and ColorizationDataset.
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
from src.models.gan import ColorizationDiscriminator


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def find_images(directory: Path) -> list[Path]:
    if not directory.is_dir():
        raise ValueError(f"Image directory does not exist: {directory}")
    paths = sorted(p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
    if not paths:
        raise ValueError(f"No image files found in {directory}")
    return paths


def evaluate_l1(generator, loader, device, max_batches: int = 0) -> float:
    generator.eval()
    total_loss, total_images = 0.0, 0
    with torch.no_grad():
        for idx, (lightness, target_ab) in enumerate(loader):
            if max_batches and idx >= max_batches:
                break
            lightness, target_ab = lightness.to(device), target_ab.to(device)
            loss = nn.functional.l1_loss(generator(lightness), target_ab)
            n = lightness.size(0)
            total_loss += float(loss.item()) * n
            total_images += n
    return total_loss / total_images


def train_epoch(generator, discriminator, loader, optimizer_g, optimizer_d,
                bce, l1, device, lambda_l1: float, max_batches: int = 0) -> dict[str, float]:
    generator.train()
    discriminator.train()
    total = {"g_total": 0.0, "g_adv": 0.0, "g_l1": 0.0, "d_loss": 0.0}
    total_images = 0

    for idx, (lightness, target_ab) in enumerate(loader):
        if max_batches and idx >= max_batches:
            break
        lightness, target_ab = lightness.to(device), target_ab.to(device)

        # Step A: train D to distinguish true ab from G's detached predictions.
        for parameter in discriminator.parameters():
            parameter.requires_grad_(True)
        optimizer_d.zero_grad(set_to_none=True)
        real_logits = discriminator(lightness, target_ab)
        fake_ab = generator(lightness).detach()
        fake_logits = discriminator(lightness, fake_ab)
        loss_real = bce(real_logits, torch.ones_like(real_logits))
        loss_fake = bce(fake_logits, torch.zeros_like(fake_logits))
        d_loss = 0.5 * (loss_real + loss_fake)
        if not torch.isfinite(d_loss).item():
            raise RuntimeError("Non-finite discriminator loss")
        d_loss.backward()
        optimizer_d.step()

        # Step B: train G to fool D while staying close to ground-truth ab.
        for parameter in discriminator.parameters():
            parameter.requires_grad_(False)
        optimizer_g.zero_grad(set_to_none=True)
        predicted_ab = generator(lightness)  # NOT detached: gradients must reach G.
        fake_logits = discriminator(lightness, predicted_ab)
        g_adv = bce(fake_logits, torch.ones_like(fake_logits))
        g_l1 = l1(predicted_ab, target_ab)
        g_total = g_adv + lambda_l1 * g_l1
        if not torch.isfinite(g_total).item():
            raise RuntimeError("Non-finite generator loss")
        g_total.backward()
        optimizer_g.step()

        n = lightness.size(0)
        total_images += n
        for name, value in (("g_total", g_total), ("g_adv", g_adv),
                            ("g_l1", g_l1), ("d_loss", d_loss)):
            total[name] += float(value.item()) * n

    if total_images == 0:
        raise RuntimeError("No training batches were processed")
    return {name: value / total_images for name, value in total.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-dir", type=Path, required=True)
    parser.add_argument("--val-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--lr-g", type=float, default=2e-4)
    parser.add_argument("--lr-d", type=float, default=2e-4)
    parser.add_argument("--lambda-l1", type=float, default=100.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--max-train-batches", type=int, default=0,
                        help="Limit batches for quick local smoke testing; 0 means all")
    parser.add_argument("--max-val-batches", type=int, default=0,
                        help="Limit validation batches for quick local testing; 0 means all")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.image_size < 32 or args.image_size % 4:
        parser.error("Positive epochs/batch size and image size >=32 divisible by 4 are required")
    if min(args.lr_g, args.lr_d, args.lambda_l1) <= 0:
        parser.error("Learning rates and L1 weight must be positive")
    if args.max_train_batches < 0 or args.max_val_batches < 0:
        parser.error("Batch limits cannot be negative")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.device == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    train_paths, val_paths = find_images(args.train_dir), find_images(args.val_dir)
    if {p.resolve() for p in train_paths} & {p.resolve() for p in val_paths}:
        parser.error("Train and validation paths overlap")

    train_ds = ColorizationDataset(train_paths, image_size=args.image_size)
    val_ds = ColorizationDataset(val_paths, image_size=args.image_size)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=0, generator=torch.Generator().manual_seed(args.seed))
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    device = torch.device(args.device)
    generator = ColorizationCNN().to(device)
    discriminator = ColorizationDiscriminator().to(device)
    bce, l1 = nn.BCEWithLogitsLoss(), nn.L1Loss()
    optimizer_g = torch.optim.Adam(generator.parameters(), lr=args.lr_g, betas=(0.5, 0.999))
    optimizer_d = torch.optim.Adam(discriminator.parameters(), lr=args.lr_d, betas=(0.5, 0.999))
    args.output.mkdir(parents=True, exist_ok=True)
    settings = {
        "train_dir": str(args.train_dir.resolve()), "val_dir": str(args.val_dir.resolve()),
        "train_images": len(train_ds), "val_images": len(val_ds), "epochs": args.epochs,
        "batch_size": args.batch_size, "image_size": args.image_size, "lr_g": args.lr_g,
        "lr_d": args.lr_d, "lambda_l1": args.lambda_l1, "seed": args.seed,
        "device": args.device, "max_train_batches": args.max_train_batches,
        "max_val_batches": args.max_val_batches,
        "generator": "ColorizationCNN", "discriminator": "ColorizationDiscriminator",
    }
    (args.output / "run_config.json").write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    print(f"Device: {device}; train images: {len(train_ds)}; validation images: {len(val_ds)}; "
          f"batch size: {args.batch_size}", flush=True)

    history = []
    best_val_l1 = float("inf")
    for epoch in range(1, args.epochs + 1):
        train = train_epoch(generator, discriminator, train_loader, optimizer_g, optimizer_d,
                            bce, l1, device, args.lambda_l1, args.max_train_batches)
        val_l1 = evaluate_l1(generator, val_loader, device, args.max_val_batches)
        record = {"epoch": epoch, **train, "val_l1": val_l1}
        history.append(record)
        if val_l1 < best_val_l1:
            best_val_l1 = val_l1
            torch.save({"epoch": epoch, "generator_state_dict": generator.state_dict(),
                        "val_l1": val_l1, "config": settings}, args.output / "best_generator.pt")
        print(f"Epoch {epoch}/{args.epochs}: D={train['d_loss']:.6f} "
              f"G_adv={train['g_adv']:.6f} G_L1={train['g_l1']:.6f} "
              f"val_L1={val_l1:.6f}", flush=True)

    with (args.output / "losses.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)

    # Save the final states separately from the best validation generator.
    torch.save({
        "epoch": args.epochs, "generator_state_dict": generator.state_dict(),
        "discriminator_state_dict": discriminator.state_dict(),
        "optimizer_g_state_dict": optimizer_g.state_dict(),
        "optimizer_d_state_dict": optimizer_d.state_dict(),
        "config": settings, "history": history,
    }, args.output / "checkpoint.pt")

    generator.eval()
    val_lightness, val_ab = val_ds[0]
    with torch.no_grad():
        predicted_ab = generator(val_lightness.unsqueeze(0).to(device))[0].cpu().numpy()
    Image.fromarray(lab_to_rgb(val_lightness.numpy(), predicted_ab)).save(
        args.output / "prediction.png")
    Image.fromarray(lab_to_rgb(val_lightness.numpy(), val_ab.numpy())).save(
        args.output / "reference.png")
    print(f"Saved results to: {args.output}", flush=True)


if __name__ == "__main__":
    main()
