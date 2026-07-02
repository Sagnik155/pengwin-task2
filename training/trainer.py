import os
import torch
from torch.utils.data import DataLoader, random_split
from monai.losses import DiceCELoss
from torch.optim import AdamW
from tqdm import tqdm

from datasets.pengwin_dataset import PengwinDataset
from models.unet3d import PengwinUNet


# --------------------------------------------------
# Device
# --------------------------------------------------
if torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")

print(f"\nUsing Device : {device}\n")


# --------------------------------------------------
# Dataset
# --------------------------------------------------
dataset = PengwinDataset(
    data_dir="data/raw",
    click_dir="data/clicks",
    click_strategy="uniformly_sampled",
    patch_size=96,
    max_cases=10          # Remove or increase for full training
)

train_size = int(0.9 * len(dataset))
val_size = len(dataset) - train_size

train_dataset, val_dataset = random_split(
    dataset,
    [train_size, val_size],
    generator=torch.Generator().manual_seed(42)
)

train_loader = DataLoader(
    train_dataset,
    batch_size=1,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=1,
    shuffle=False,
    num_workers=0
)

print(f"Training Cases   : {len(train_dataset)}")
print(f"Validation Cases : {len(val_dataset)}")


# --------------------------------------------------
# Model
# --------------------------------------------------
model = PengwinUNet().to(device)


# --------------------------------------------------
# Loss
# --------------------------------------------------
criterion = DiceCELoss(
    to_onehot_y=True,
    softmax=True
)


# --------------------------------------------------
# Optimizer
# --------------------------------------------------
optimizer = AdamW(
    model.parameters(),
    lr=1e-4
)


# --------------------------------------------------
# Output Folder
# --------------------------------------------------
os.makedirs(
    "outputs/checkpoints",
    exist_ok=True
)


# --------------------------------------------------
# Training Config
# --------------------------------------------------
epochs = 2

best_val_score = 0.0


# ==================================================
# Training Loop
# ==================================================
for epoch in range(epochs):

    print("\n" + "=" * 60)
    print(f"Epoch {epoch+1}/{epochs}")
    print("=" * 60)

    # -----------------------------
    # Training
    # -----------------------------
    model.train()

    running_loss = 0.0

    progress = tqdm(train_loader)

    for batch in progress:

        image = batch["image"].to(device)

        heatmaps = batch["heatmaps"].to(device)

        label = batch["label"].to(device)

        optimizer.zero_grad()

        prediction = model(
            image,
            heatmaps
        )

        loss = criterion(
            prediction,
            label.unsqueeze(1)
        )

        loss.backward()

        optimizer.step()

        running_loss += loss.item()

        progress.set_postfix(
            loss=f"{loss.item():.4f}"
        )

    train_loss = running_loss / len(train_loader)

    # -----------------------------
    # Validation
    # -----------------------------
    model.eval()

    val_loss = 0.0
    val_accuracy = 0.0

    with torch.no_grad():

        for batch in val_loader:

            image = batch["image"].to(device)

            heatmaps = batch["heatmaps"].to(device)

            label = batch["label"].to(device)

            prediction = model(
                image,
                heatmaps
            )

            loss = criterion(
                prediction,
                label.unsqueeze(1)
            )

            val_loss += loss.item()

            pred = torch.argmax(
                prediction,
                dim=1
            )

            accuracy = (
                pred == label
            ).float().mean().item()

            val_accuracy += accuracy

    val_loss /= len(val_loader)
    val_accuracy /= len(val_loader)

    # -----------------------------
    # Logging
    # -----------------------------
    print(f"\nTraining Loss   : {train_loss:.4f}")
    print(f"Validation Loss : {val_loss:.4f}")
    print(f"Validation Score: {val_accuracy:.4f}")

    # -----------------------------
    # Save Latest
    # -----------------------------
    torch.save(
        model.state_dict(),
        "outputs/checkpoints/latest_model.pth"
    )

    # -----------------------------
    # Save Best
    # -----------------------------
    if val_accuracy > best_val_score:

        best_val_score = val_accuracy

        torch.save(
            model.state_dict(),
            "outputs/checkpoints/best_model.pth"
        )

        print("✓ Best Model Updated")


print("\n" + "=" * 60)
print("Training Completed Successfully")
print("=" * 60)