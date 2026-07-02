from monai.networks.nets import UNet
import torch
import torch.nn as nn


class PengwinUNet(nn.Module):

    def __init__(self):

        super().__init__()

        self.model = UNet(

            spatial_dims=3,

            in_channels=25,      # 1 CT + 24 Heatmaps

            out_channels=4,

            channels=(32, 64, 128, 256),

            strides=(2, 2, 2),

            num_res_units=2

        )

    def forward(self, image, heatmaps):

        """
        image:
            (B,1,96,96,96)

        heatmaps:
            (B,24,96,96,96)

        """

        x = torch.cat(
            [image, heatmaps],
            dim=1
        )

        return self.model(x)