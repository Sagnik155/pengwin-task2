import os
import time
import torch
import numpy as np

from utils.save_prediction import save_prediction
from preprocessing.loader import PengwinLoader

from datasets.pengwin_dataset import PengwinDataset
from models.unet3d import PengwinUNet
from inference.predictor import Predictor

from utils.visualize_prediction import visualize_prediction

from evaluation.metrics import (
    dice_score,
    iou_score,
    pixel_accuracy,
)

# -------------------------------------------------
# Device
# -------------------------------------------------
device = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)

print(f"\nUsing Device : {device}")

# -------------------------------------------------
# Load Dataset
# -------------------------------------------------
dataset = PengwinDataset(
    data_dir="data/raw",
    click_dir="data/clicks",
    click_strategy="uniformly_sampled",
    patch_size=96
)

sample = dataset[0]

loader = PengwinLoader("data/raw")

_, _, metadata = loader.load_case(0)

image = sample["image"].unsqueeze(0).to(device)
heatmaps = sample["heatmaps"].unsqueeze(0).to(device)
label = sample["label"].numpy()

print("\n✓ Dataset Loaded")

print("Image Shape    :", image.shape)
print("Heatmaps Shape :", heatmaps.shape)

# -------------------------------------------------
# Load Model
# -------------------------------------------------
print("\nLoading Model...")

model = PengwinUNet()

model.load_state_dict(
    torch.load(
        "outputs/checkpoints/model_epoch_2.pth",
        map_location=device
    )
)

model.to(device)

predictor = Predictor(model)

print("✓ Model Loaded")

# -------------------------------------------------
# Inference
# -------------------------------------------------
print("\nRunning Inference...")

start = time.time()

prediction = predictor.predict(
    image,
    heatmaps
)

end = time.time()

prediction = prediction.squeeze().cpu().numpy()

print(f"Inference Time : {end-start:.3f} sec")

# -------------------------------------------------
# Metrics
# -------------------------------------------------
dice = dice_score(prediction, label)
iou = iou_score(prediction, label)
accuracy = pixel_accuracy(prediction, label)

print("\nEvaluation")
print("-"*30)

print(f"Dice Score     : {dice:.4f}")
print(f"IoU Score      : {iou:.4f}")
print(f"Pixel Accuracy : {accuracy:.4f}")

# -------------------------------------------------
# Visualization
# -------------------------------------------------
slice_sums = label.sum(axis=(1, 2))
slice_id = int(np.argmax(slice_sums))

os.makedirs(
    "outputs/predictions",
    exist_ok=True
)

visualize_prediction(

    image.squeeze().cpu().numpy(),

    label,

    prediction,

    slice_id,

    save_path="outputs/predictions/demo_prediction.png"

)

print("\n✓ Visualization Saved")

save_prediction(
    prediction,
    metadata,
    "outputs/predictions/case001_prediction.mha"
)

print("\nDemo Complete!")