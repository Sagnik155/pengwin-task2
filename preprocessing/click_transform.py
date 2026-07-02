from typing import List, Dict, Tuple


class ClickTransformer:
    """
    Transforms whole-volume click coordinates into
    patch-local coordinates.

    Patch origin is given in voxel coordinates.
    """

    @staticmethod
    def transform(
        clicks: List[Dict],
        crop_origin: Tuple[int, int, int],
        patch_size: int
    ):

        crop_x, crop_y, crop_z = crop_origin

        transformed = []

        for click in clicks:

            x, y, z = click["point"]

            local_x = x - crop_x
            local_y = y - crop_y
            local_z = z - crop_z

            # Ignore clicks outside this patch
            if (
                0 <= local_x < patch_size and
                0 <= local_y < patch_size and
                0 <= local_z < patch_size
            ):

                transformed.append({

                    "id": click["id"],

                    "name": click["name"],

                    "point": (
                        int(local_x),
                        int(local_y),
                        int(local_z)
                    )

                })

        return transformed