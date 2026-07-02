import numpy as np


class GaussianHeatmapGenerator:
    """
    Generates one 3D Gaussian heatmap per click.
    """

    def __init__(
        self,
        patch_size=96,
        sigma=5,
        max_channels=24
    ):

        self.patch_size = patch_size
        self.sigma = sigma
        self.max_channels = max_channels

    def generate(self, clicks):

        heatmaps = []

        grid = np.arange(self.patch_size)

        z_grid, y_grid, x_grid = np.meshgrid(
            grid,
            grid,
            grid,
            indexing="ij"
        )

        for click in clicks:

            x, y, z = click["point"]

            heatmap = np.exp(

                -(
                    (x_grid - x) ** 2 +
                    (y_grid - y) ** 2 +
                    (z_grid - z) ** 2
                ) / (2 * self.sigma ** 2)

            )

            heatmaps.append(
                heatmap.astype(np.float32)
            )

        while len(heatmaps) < self.max_channels:

            heatmaps.append(

                np.zeros(
                    (
                        self.patch_size,
                        self.patch_size,
                        self.patch_size
                    ),
                    dtype=np.float32
                )

            )

        heatmaps = heatmaps[:self.max_channels]

        return np.stack(
            heatmaps,
            axis=0
        )