class ClickValidator:

    @staticmethod
    def validate(clicks, image_shape):

        width, height, depth = image_shape

        if len(clicks) == 0:
            print("[Warning] No click annotations found.")
            return []

        valid_clicks = []
        seen_points = set()

        for click in clicks:

            x, y, z = click["point"]

            if (
                0 <= x < width and
                0 <= y < height and
                0 <= z < depth
            ):

                if (x, y, z) in seen_points:
                    print(f"[Warning] Duplicate click {(x, y, z)}")

                seen_points.add((x, y, z))
                valid_clicks.append(click)

            else:

                print(
                    f"[Warning] Ignoring invalid click "
                    f"{(x, y, z)}"
                )

        if len(valid_clicks) == 0:
            print("[Warning] No valid clicks remain for this case.")

        return valid_clicks