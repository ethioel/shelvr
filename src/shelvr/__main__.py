"""Allow running shelvr as a module: python -m shelvr."""

import sys

from shelvr.app import main

if __name__ == "__main__":
    sys.exit(main())
