"""Colored logging and progress bars."""

from collections.abc import Iterable
from enum import Enum
from os import environ
from typing import TYPE_CHECKING, Any, cast

from tqdm import tqdm

from src.utils.terminal import Colors, TerminalStyler

if TYPE_CHECKING:
    _Tqdm = tqdm[Any]
else:
    _Tqdm = tqdm


class LogLevel(Enum):
    """Log levels, each with its styles and label.

    Attributes
    ----------
    DEBUG, INFO, WARN, ERROR, FATAL : list
        ``[styles, label]`` pair used to render the level prefix.
    """

    DEBUG = [[Colors.BLUE, Colors.BOLD], "[DEBUG]"]
    INFO = [[Colors.GREEN, Colors.BOLD], "[INFO]"]
    WARN = [[Colors.YELLOW, Colors.BOLD], "[WARN]"]
    ERROR = [[Colors.RED, Colors.BOLD], "[ERROR]"]
    FATAL = [[Colors.MAGENTA, Colors.BOLD], "[FATAL]"]


class _ProgressBar(_Tqdm):
    """Progress bar that shows only the elapsed time once closed."""

    def close(self) -> None:
        """Replace the bar with a "done in" line, then close it."""
        if not self.disable and self.leave is not False:
            self.bar_format = "{desc}: done in {elapsed}"
        super().close()


class Logger:
    """Static helpers to log messages and show progress bars.

    Debug messages and progress bars are shown only when the ``DEBUG``
    environment variable is ``"1"``.
    """

    @staticmethod
    def _label(log_level: LogLevel) -> str:
        """Return the colored prefix of a log level.

        Parameters
        ----------
        log_level : LogLevel
            Level to render.

        Returns
        -------
        str
            Styled label, e.g. ``[INFO]`` in bold green.
        """
        colors = cast(list[Colors], log_level.value[0])
        label = cast(str, log_level.value[1])
        return TerminalStyler.colored_text(colors, label)

    @staticmethod
    def _debug_enabled() -> bool:
        """Tell whether debug output is enabled.

        Returns
        -------
        bool
            True if the ``DEBUG`` environment variable is ``"1"``.
        """
        return environ.get("DEBUG") == "1"

    @staticmethod
    def log(message: object, log_level: LogLevel = LogLevel.INFO) -> None:
        """Print a message with its level prefix.

        Uses ``tqdm.write`` so that progress bars are not broken. Debug
        messages are dropped unless debug output is enabled.

        Parameters
        ----------
        message : object
            Message to print.
        log_level : LogLevel, default LogLevel.INFO
            Level of the message.
        """
        if log_level is LogLevel.DEBUG and not Logger._debug_enabled():
            return
        tqdm.write(f"{Logger._label(log_level)} {message}")

    @staticmethod
    def progress[T](
                iterable: Iterable[T],
                desc: str = "",
                **kwargs: Any
            ) -> Iterable[T]:
        """Wrap an iterable in a progress bar shown in debug mode.

        Parameters
        ----------
        iterable : Iterable[T]
            Items to iterate over.
        desc : str, default ""
            Description shown before the bar.
        **kwargs : Any
            Keyword arguments passed to ``tqdm``.

        Returns
        -------
        Iterable[T]
            The iterable, wrapped in a progress bar.
        """
        return Logger._bar(iterable, desc=desc, **kwargs)

    @staticmethod
    def _bar(
                iterable: Any = None,
                desc: str | None = "",
                **kwargs: Any
            ) -> _ProgressBar:
        """Create a progress bar with a debug prefix.

        The ``disable`` argument is ignored: the bar is disabled unless
        debug output is enabled.

        Parameters
        ----------
        iterable : Any, default None
            Items to iterate over, or None for a manual bar.
        desc : str or None, default ""
            Description shown after the debug prefix.
        **kwargs : Any
            Keyword arguments passed to ``tqdm``.

        Returns
        -------
        _ProgressBar
            The progress bar.
        """
        kwargs.pop("disable", None)
        return _ProgressBar(
            iterable,
            desc=f"{Logger._label(LogLevel.DEBUG)} {desc or ''}",
            disable=not Logger._debug_enabled(),
            **kwargs
        )

    @staticmethod
    def hook_transformers() -> None:
        """Make Hugging Face use the logger progress bars."""
        from transformers.utils import logging as hf_logging

        hf_logging.set_tqdm_hook(
            lambda _factory, args, kwargs: Logger._bar(*args, **kwargs)
        )
