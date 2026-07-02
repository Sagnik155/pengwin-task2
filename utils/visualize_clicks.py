import os
import matplotlib.pyplot as plt

from preprocessing.loader import PengwinLoader
from preprocessing.click_parser import ClickParser


class ClickVisualizer:
    """
    Utility to visualize click annotations on CT slices.

    This is used ONLY for debugging and data verification.
    """

    def __init__(
        self,
        data_dir,
        click_dir,
        click_strategy="uniformly_sampled"
    ):

        self.loader = PengwinLoader(data_dir)

        self.click_dir = click_dir

        self.click_strategy = click_strategy

    def visualize_case(self, case_index=0):

        image, _, metadata = self.loader.load_case(case_index)

        case_id = metadata["case_id"]

        click_file = os.path.join(
            self.click_dir,
            self.click_strategy,
            case_id,
            "peripelvic-fragment-clicks.json"
        )

        parser = ClickParser(click_file)

        clicks = parser.load()

        print(f"\nCase : {case_id}")
        print(f"Image Shape : {image.shape}")
        print(f"Number of Clicks : {len(clicks)}")

        for i, click in enumerate(clicks):

            x, y, z = click["point"]

            print(
                f"\nClick {i+1}"
                f"\nName : {click['name']}"
                f"\nVoxel : ({x}, {y}, {z})"
            )

            plt.figure(figsize=(6,6))

            plt.imshow(
                image[z],
                cmap="gray"
            )

            plt.scatter(
                x,
                y,
                c="red",
                s=80,
                marker="x"
            )

            plt.title(
                f"{case_id} | Slice {z}\n{click['name']}"
            )

            plt.axis("off")

            plt.show()