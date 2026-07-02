import time
import numpy as np
import torch

from datasets.pengwin_dataset import PengwinDataset
from models.unet3d import PengwinUNet

from evaluation.metrics import (
    dice_score,
    iou_score,
    pixel_accuracy,
)

# ------------------------------------
# Device
# ------------------------------------
device = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)

print(f"\nUsing Device : {device}")

# ------------------------------------
# Dataset
# ------------------------------------
dataset = PengwinDataset(
    data_dir="data/raw",
    click_dir="data/clicks",
    click_strategy="uniformly_sampled",
    patch_size=96,
    max_cases=20      # Increase later
)

print(f"\nTesting {len(dataset)} cases\n")

# ------------------------------------
# Model
# ------------------------------------
model = PengwinUNet()

model.load_state_dict(
    torch.load(
        "outputs/checkpoints/best_model.pth",
        map_location=device
    )
)

model.to(device)
model.eval()

dice_list = []
iou_list = []
acc_list = []
time_list = []

print("=" * 70)

with torch.no_grad():

    for idx in range(len(dataset)):

        sample = dataset[idx]

        image = sample["image"].unsqueeze(0).to(device)
        heatmaps = sample["heatmaps"].unsqueeze(0).to(device)

        label = sample["label"].numpy()

        start = time.time()

        prediction = model(
            image,
            heatmaps
        )

        prediction = torch.argmax(
            prediction,
            dim=1
        )

        prediction = prediction.squeeze().cpu().numpy()

        end = time.time()

        dice = dice_score(prediction, label)
        iou = iou_score(prediction, label)
        acc = pixel_accuracy(prediction, label)

        inference_time = end - start

        dice_list.append(dice)
        iou_list.append(iou)
        acc_list.append(acc)
        time_list.append(inference_time)

        print(
            f"Case {idx+1:03d} | "
            f"Dice: {dice:.4f} | "
            f"IoU: {iou:.4f} | "
            f"Accuracy: {acc:.4f} | "
            f"Time: {inference_time:.3f}s"
        )

print("=" * 70)

print("\nFINAL RESULTS\n")

print(f"Average Dice     : {np.mean(dice_list):.4f}")
print(f"Average IoU      : {np.mean(iou_list):.4f}")
print(f"Average Accuracy : {np.mean(acc_list):.4f}")
print(f"Average Time     : {np.mean(time_list):.3f} sec")

print(f"\nBest Dice  : {np.max(dice_list):.4f}")
print(f"Worst Dice : {np.min(dice_list):.4f}")

print("\n✓ Evaluation Complete")