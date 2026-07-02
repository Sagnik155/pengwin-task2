import os
import SimpleITK as sitk
import numpy as np


def save_prediction(prediction, reference_metadata, save_path):
    """
    Save a predicted segmentation as an .mha file using the
    metadata from the original CT image.

    Parameters
    ----------
    prediction : np.ndarray
        3D predicted segmentation mask.

    reference_metadata : dict
        Metadata returned by PengwinLoader.

    save_path : str
        Output .mha file path.
    """

    prediction = prediction.astype(np.uint16)

    image = sitk.GetImageFromArray(prediction)

    image.SetSpacing(reference_metadata["spacing"])
    image.SetOrigin(reference_metadata["origin"])
    image.SetDirection(reference_metadata["direction"])

    os.makedirs(
        os.path.dirname(save_path),
        exist_ok=True
    )

    sitk.WriteImage(image, save_path)

    print(f"\n✓ Prediction saved to:\n{save_path}")