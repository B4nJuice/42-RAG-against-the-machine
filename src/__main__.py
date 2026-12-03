"""Entry point of the RAG command-line tool.

Run with ``python -m src <command> [options]``. Any uncaught exception is
logged as fatal and the process exits with status 1.
"""

import sys

import fire

from src.cli.cli import Cli
from src.utils.logger import Logger, LogLevel

if __name__ == "__main__":
    try:
        fire.Fire(Cli, serialize=lambda _: None)
    except Exception as e:
        Logger.log(f"Fatal error: {e}", LogLevel.FATAL)
        sys.exit(1)
