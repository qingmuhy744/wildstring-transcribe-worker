"""Package execution module for `python -m wildstring_transcribe`."""

from __future__ import annotations

import sys

from wildstring_transcribe.cli import main

if __name__ == "__main__":
    sys.exit(main())
