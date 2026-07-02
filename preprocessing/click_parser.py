import json
from pathlib import Path


class ClickParser:
    """
    Parses PENGWIN Task 2 click annotation files.

    Returns:
    [
        {
            "id": 0,
            "name": "...",
            "point": (x, y, z)
        }
    ]
    """

    def __init__(self, click_file):
        self.click_file = Path(click_file)

    def load(self):

        if not self.click_file.exists():
            raise FileNotFoundError(
                f"Click file not found: {self.click_file}"
            )

        with open(self.click_file, "r") as f:
            data = json.load(f)

        if "points" not in data:
            raise ValueError(
                f"'points' field missing in {self.click_file}"
            )

        clicks = []

        for idx, item in enumerate(data["points"]):

            if "point" not in item:
                raise ValueError(
                    f"Point {idx} missing coordinate."
                )

            point = item["point"]

            if len(point) != 3:
                raise ValueError(
                    f"Point {idx} must contain exactly 3 values."
                )

            x, y, z = map(int, point)

            clicks.append(
                {
                    "id": idx,
                    "name": item.get("name", f"Point_{idx}"),
                    "point": (x, y, z)
                }
            )

        return clicks