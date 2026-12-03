"""Reading and writing of JSON result files."""

import json
from pathlib import Path
from typing import Any

from src.errors.rag_error import RagError
from src.utils.logger import Logger, LogLevel
from src.utils.models import RagEncoder


class ResultManager:
    """Static helpers to store and load JSON files."""

    @staticmethod
    def store_result(output_path: str, result: Any) -> None:
        """Write a value as tab-indented JSON, creating parent folders.

        Parameters
        ----------
        output_path : str
            Path of the file to write; overwritten if it exists.
        result : Any
            Value to serialize; pydantic models are supported.

        Raises
        ------
        RagError
            If the file cannot be written.
        """
        try:
            path = Path(output_path)
            path.parent.mkdir(parents=True, exist_ok=True)

            if not path.exists():
                path.touch()
                Logger.log(f"Path: {output_path} initialized.", LogLevel.DEBUG)

            with open(output_path, "w") as f:
                json.dump(
                        result,
                        f,
                        indent="\t",
                        ensure_ascii=False,
                        cls=RagEncoder
                    )
                f.write("\n")
        except OSError as e:
            raise RagError(f"Cannot write {output_path}: {e}") from e

    @staticmethod
    def read_result(input_path: str) -> Any:
        """Load a JSON file.

        Parameters
        ----------
        input_path : str
            Path of the file to read.

        Returns
        -------
        Any
            Parsed JSON value.

        Raises
        ------
        RagError
            If the file cannot be read or is not valid JSON.
        """
        try:
            Logger.log(f"Reading {input_path}.", LogLevel.DEBUG)
            with open(input_path, "r") as f:
                return json.load(f)
        except OSError as e:
            raise RagError(f"Cannot read {input_path}: {e}") from e
        except json.JSONDecodeError as e:
            raise RagError(f"Malformed JSON in {input_path}: {e}") from e
