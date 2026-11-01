
import argparse
import csv
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader

from src.data.dataset import ColorizationDataset
from src.data.preprocess import lab_to_rgb
from src.models.cnn import ColorizationCNN


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--output", type=Path, default=Path("outputs/pilot001"))
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()

    if not args.image.is_file():
        parser.error("Input image does not exist")
    if args.epochs < 1:
        parser.error("Epochs must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")

    torch.manual_seed(42)
    args.output.mkdir(parents=True, exist_ok=True)

    dataset = ColorizationDataset([args.image], image_size=128)
    loader = DataLoader(dataset, batch_size=1)

    device = torch.device(args.device)
    model = ColorizationCNN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = torch.nn.L1Loss()

    losses = []

    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0

        for L, ab in loader:
            L, ab = L.to(device), ab.to(device)

            optimizer.zero_grad(set_to_none=True)
            predicted_ab = model(L)
            loss = criterion(predicted_ab, ab)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        average_loss = total_loss / len(loader)
        losses.append([epoch + 1, average_loss])
        print(f"Epoch {epoch + 1}: loss = {average_loss:.6f}")

    # Save model checkpoint
    torch.save({
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "epochs": args.epochs,
    }, args.output / "checkpoint.pt")

    # Save loss history
    with (args.output / "losses.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "training_loss"])
        writer.writerows(losses)

    # Generate a sample prediction
    model.eval()
    with torch.no_grad():
        L, ab = dataset[0]
        prediction = model(L.unsqueeze(0).to(device))
        predicted_ab = prediction.squeeze(0).cpu().numpy()

    Image.fromarray(
        lab_to_rgb(L.numpy(), predicted_ab)
    ).save(args.output / "prediction.png")

    Image.fromarray(
        lab_to_rgb(L.numpy(), ab.numpy())
    ).save(args.output / "reference.png")

    print(f"Saved results to: {args.output}")


if __name__ == "__main__":
    main()

