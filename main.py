"""uv run --locked python main.py"""

import os

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")
from bearings.analysis import run
from bearings.plots import plots
from bearings.report import build


def main():
    data = run()
    plots(data)
    build(data)


if __name__ == "__main__":
    main()
