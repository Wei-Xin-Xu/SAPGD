"""Compute the unweighted FashionIQ category mean at each recall cutoff."""

import argparse
import math
from pathlib import Path
from statistics import mean

from .benchmarks import CATEGORIES, read_json


def macro_average(directory: Path) -> dict[str, float]:
    """Use full-precision percentages from all three category result files."""
    groups = [
        read_json(directory / f"fashioniq-{category}-metrics.json") for category in CATEGORIES
    ]
    result = {}
    for key in ("R@10", "R@50"):
        values = [r[key] for r in groups]
        if not all(
            isinstance(x, (int, float)) and math.isfinite(x) and 0 <= x <= 100 for x in values
        ):
            raise ValueError(f"Expected percentages between 0 and 100 for {key}")
        result[key] = mean(values)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="One backbone's output directory")
    scores = macro_average(parser.parse_args().directory)
    for name, score in scores.items():
        print(f"Mean {name} = {score:.2f}%")


if __name__ == "__main__":
    main()
