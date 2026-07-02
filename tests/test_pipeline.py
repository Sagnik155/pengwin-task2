from datasets.pengwin_dataset import PengwinDataset


def main():

    print("=" * 60)
    print("PENGWIN TASK 2 PIPELINE TEST")
    print("=" * 60)

    dataset = PengwinDataset(
        data_dir="data/raw",
        click_dir="data/clicks",
        click_strategy="uniformly_sampled",
        patch_size=96
    )

    sample = dataset[0]

    # -------------------------------------------------
    # Dataset Information
    # -------------------------------------------------

    print("\nCase ID")
    print(sample["metadata"]["case_id"])

    print("\nCrop Origin")
    print(sample["crop_origin"])

    print("\nImage Shape")
    print(sample["image"].shape)

    print("\nLabel Shape")
    print(sample["label"].shape)

    # -------------------------------------------------
    # Click Verification
    # -------------------------------------------------

    print("\nClicks inside Patch")
    print(len(sample["clicks"]))
    print()

    for click in sample["clicks"]:

        print(click)

        x, y, z = click["point"]

        assert 0 <= x < 96
        assert 0 <= y < 96
        assert 0 <= z < 96

    print()
    print("✓ Click Transformation Passed")

    # -------------------------------------------------
    # Heatmap Verification
    # -------------------------------------------------

    print("\nHeatmap Shape")
    print(sample["heatmaps"].shape)

    assert sample["heatmaps"].shape == (
        24,
        96,
        96,
        96
    )

    print()

    print("Maximum Value")
    print(sample["heatmaps"].max().item())

    print()

    print("Minimum Value")
    print(sample["heatmaps"].min().item())

    assert sample["heatmaps"].max().item() <= 1.0
    assert sample["heatmaps"].min().item() >= 0.0

    print()

    print("✓ Heatmap Generation Passed")

    # -------------------------------------------------
    # Final Status
    # -------------------------------------------------

    print()
    print("=" * 60)
    print("MODULE 2 COMPLETED SUCCESSFULLY")
    print("=" * 60)


if __name__ == "__main__":
    main()