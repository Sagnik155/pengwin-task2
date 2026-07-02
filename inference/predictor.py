"""
Prediction utilities for PENGWIN Task 2.
"""

import torch


class Predictor:
    """
    Wrapper around the click-conditioned UNet.
    """

    def __init__(self, model: torch.nn.Module):

        self.model = model

    def predict(
        self,
        image: torch.Tensor,
        heatmaps: torch.Tensor
    ) -> torch.Tensor:

        self.model.eval()

        with torch.no_grad():

            prediction = self.model(
                image,
                heatmaps
            )

            prediction = torch.argmax(
                prediction,
                dim=1
            )

        return prediction