"""Entry point for `python -m pipeline` (run from the checkout root). See pipeline/cli.py for the options."""

from pipeline.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
