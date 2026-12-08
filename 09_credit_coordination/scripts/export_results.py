"""Explicitly export an atomic ZIP snapshot of a campaign directory."""

from __future__ import annotations

import argparse
from pathlib import Path

from credit_coordination.archive import export_results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, help="Campaign result directory")
    parser.add_argument(
        "--destination", required=True, help="Chosen persistent or local directory"
    )
    parser.add_argument("--campaign", help="Output archive basename")
    args = parser.parse_args()
    archive = export_results(Path(args.source), Path(args.destination), args.campaign)
    print(f"Exported snapshot: {archive}")


if __name__ == "__main__":
    main()
