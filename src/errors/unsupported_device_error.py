"""Error raised when the model device cannot be used."""

from src.errors.rag_error import RagError


class UnsupportedDeviceError(RagError):
    """Raised when generation is not supported on the selected device.

    Parameters
    ----------
    device : str
        Name of the device that is not supported (e.g. ``"cpu"``).
    """

    def __init__(self, device: str) -> None:
        """Build the error message from the device name."""
        super().__init__(f"Unsupported device: {device}")
