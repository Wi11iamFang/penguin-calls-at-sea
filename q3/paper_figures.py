"""Rebuild the Q3 manuscript figures from the saved analysis tables."""
from argparse import ArgumentParser
from pathlib import Path

from . import context_distance_figure, joint_figure, observed_combinations_figure, onset_figure


def run(out: Path) -> None:
    results = Path(out)
    for figure in (observed_combinations_figure, joint_figure, context_distance_figure, onset_figure):
        figure.run(results)


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "results/q3",
                        help="Directory containing the saved Q3 analysis tables.")
    run(parser.parse_args().out)


if __name__ == "__main__":
    main()
