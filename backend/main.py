from pathlib import Path

from src.blueprintgraph.preprocess.load import load_grayscale


def main():
    image = load_grayscale(Path("data/test.png"))

    print(image)


if __name__ == "__main__":
    main()
