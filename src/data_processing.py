"""Compatibility entry point for the data-processing package."""

import sys
from pathlib import Path
if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pathlib import Path
import sys
import argparse

# When this file is executed directly, make the package directory—not this
# compatibility module—the import target for ``data_processing``.
src_dir = Path(__file__).resolve().parent
sys.path = [p for p in sys.path if Path(p or ".").resolve() != src_dir]
sys.path.insert(0, str(src_dir.parent))

from src.data_processing.data_processing import process_dataset  # noqa: E402


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_path", nargs="?", default="data/bwb_structures_dataset.csv")
    parser.add_argument("--output-dir", default="data/processed")
    args = parser.parse_args()
    print(process_dataset(args.data_path, args.output_dir))
