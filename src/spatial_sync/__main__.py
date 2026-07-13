"""Allow ``python -m spatial_sync`` to run the CLI."""

from __future__ import annotations

from spatial_sync.cli import main


if __name__ == "__main__":
    raise SystemExit(main())
