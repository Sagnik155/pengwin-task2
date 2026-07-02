from utils.visualize_clicks import ClickVisualizer


def main():

    visualizer = ClickVisualizer(
        data_dir="data/raw",
        click_dir="data/clicks",
        click_strategy="uniformly_sampled"
    )

    visualizer.visualize_case(0)


if __name__ == "__main__":
    main()