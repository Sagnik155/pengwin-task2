import torch

from datasets.pengwin_dataset import PengwinDataset
from models.unet3d import PengwinUNet


def main():

    print("=" * 60)
    print("FORWARD PASS TEST")
    print("=" * 60)

    dataset = PengwinDataset(
        data_dir="data/raw",
        click_dir="data/clicks",
        click_strategy="uniformly_sampled",
        patch_size=96,
    )

    sample = dataset[0]

    image = sample["image"].unsqueeze(0)
    heatmaps = sample["heatmaps"].unsqueeze(0)

    print("\nInput Shapes")
    print("-----------------------------")
    print("Image     :", image.shape)
    print("Heatmaps  :", heatmaps.shape)

    model = PengwinUNet()
    model.eval()

    with torch.no_grad():
        output = model(image, heatmaps)

    print("\nOutput Shape")
    print("-----------------------------")
    print(output.shape)

    print("\nOutput Statistics")
    print("-----------------------------")
    print("Min :", output.min().item())
    print("Max :", output.max().item())
    print("Mean:", output.mean().item())

    assert output.shape == (1, 4, 96, 96, 96)

    print()
    print("✓ Forward Pass Successful")


if __name__ == "__main__":
    main()