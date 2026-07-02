import os
import random
import numpy as np
import torch
from torch.utils.data import Dataset
from preprocessing.heatmap import GaussianHeatmapGenerator

from preprocessing.loader import PengwinLoader
from preprocessing.preprocess import preprocess
from preprocessing.click_parser import ClickParser
from preprocessing.validator import ClickValidator
from preprocessing.click_transform import ClickTransformer


class PengwinDataset(Dataset):

    def __init__(
            self,
            data_dir,
            click_dir,
            click_strategy="uniformly_sampled",
            patch_size=96,
            max_cases=None):

        self.data_dir = data_dir
        self.click_dir = click_dir
        self.click_strategy = click_strategy

        self.loader = PengwinLoader(data_dir)

        self.patch_size = patch_size
        self.max_cases = max_cases
        self.heatmap_generator = GaussianHeatmapGenerator(
        patch_size=patch_size,
        sigma=5,
        max_channels=24
)

    def __len__(self):

        if self.max_cases is None:
            return len(self.loader)

        return min(self.max_cases, len(self.loader))

    def random_crop(self, image, label, clicks):

        D, H, W = image.shape
        p = self.patch_size

        strategy = random.random()

    # --------------------------------------------------
    # 60% Click-Centered Sampling
    # --------------------------------------------------
        if len(clicks) > 0 and strategy < 0.60:

            click = random.choice(clicks)

            x, y, z = click["point"]

            z = int(max(0, min(z - p // 2, D - p)))
            y = int(max(0, min(y - p // 2, H - p)))
            x = int(max(0, min(x - p // 2, W - p)))

    # --------------------------------------------------
    # 20% Foreground Sampling
    # --------------------------------------------------
        elif strategy < 0.80:

            foreground = np.argwhere(label > 0)

            if len(foreground) > 0:

                z, y, x = foreground[
                    random.randint(0, len(foreground) - 1)
                ]

                z = int(max(0, min(z - p // 2, D - p)))
                y = int(max(0, min(y - p // 2, H - p)))
                x = int(max(0, min(x - p // 2, W - p)))

            else:

                z = random.randint(0, D - p)
                y = random.randint(0, H - p)
                x = random.randint(0, W - p)

    # --------------------------------------------------
    # 20% Random Sampling
    # --------------------------------------------------
        else:

            z = random.randint(0, D - p)
            y = random.randint(0, H - p)
            x = random.randint(0, W - p)

        image_patch = image[
            z:z+p,
            y:y+p,
            x:x+p
    ]

        label_patch = label[
            z:z+p,
            y:y+p,
            x:x+p
    ]

        crop_origin = (x, y, z)

        return image_patch, label_patch, crop_origin

    def __getitem__(self, idx):

        image, label, metadata = self.loader.load_case(idx)

        case_id = metadata["case_id"]

        click_file = os.path.join(
            self.click_dir,
            self.click_strategy,
            case_id,
            "peripelvic-fragment-clicks.json"
        )

        parser = ClickParser(click_file)
        clicks = parser.load()

        image_shape = (
            image.shape[2],
            image.shape[1],
            image.shape[0]
        )

        print("\n-------------------------------")
        print(f"Case ID      : {case_id}")
        print(f"Image Shape  : {image.shape}")
        print(f"Image Shape (W,H,D): {image_shape}")

        for click in clicks:
            print(click)

        clicks = ClickValidator.validate(
            clicks,
            image_shape
)

        image, label = preprocess(image, label)

        image, label, crop_origin = self.random_crop(
            image,
            label,
            clicks
        )

        clicks = ClickTransformer.transform(
            clicks,
            crop_origin,
            self.patch_size
        )

        heatmaps = self.heatmap_generator.generate(
        clicks
        )

        heatmaps = torch.tensor(
            heatmaps,
            dtype=torch.float32
)

        image = torch.tensor(
            image,
            dtype=torch.float32
        )

        label = torch.tensor(
            label,
            dtype=torch.long
        )

        image = image.unsqueeze(0)

        return {

            "image": image,

            "label": label,

            "clicks": clicks,

            "heatmaps": heatmaps,

            "metadata": metadata,

            "crop_origin": crop_origin

        }