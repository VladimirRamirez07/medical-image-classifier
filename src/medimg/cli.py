"""Command-line interface (expanded in later phases)."""

from __future__ import annotations

from collections.abc import Sequence

from medimg.config import Config, select_device


def main(argv: Sequence[str] | None = None) -> int:
    config = Config()
    device = select_device()
    print(
        f"medical-image-classifier ready. dataset={config.dataset}, "
        f"classes={config.num_classes}, device={device}."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
