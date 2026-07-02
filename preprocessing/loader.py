import os
import SimpleITK as sitk


class PengwinLoader:

    def __init__(self, data_dir):

        self.data_dir = data_dir

        self.case_list = sorted([
            case for case in os.listdir(data_dir)
            if os.path.isdir(os.path.join(data_dir, case))
        ])

    def __len__(self):
        return len(self.case_list)

    def load_case(self, idx):

        case = self.case_list[idx]

        image_path = os.path.join(
            self.data_dir,
            case,
            "image.mha"
        )

        label_path = os.path.join(
            self.data_dir,
            case,
            "label.mha"
        )

        image = sitk.ReadImage(image_path)
        label = sitk.ReadImage(label_path)

        image_array = sitk.GetArrayFromImage(image)
        label_array = sitk.GetArrayFromImage(label)

        metadata = {
            "case_id": case,
            "spacing": image.GetSpacing(),
            "origin": image.GetOrigin(),
            "direction": image.GetDirection(),
            "size": image.GetSize()
        }

        return image_array, label_array, metadata