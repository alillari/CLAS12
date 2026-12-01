"""Dataset version checks for the legacy CVT readers."""

import re
from pathlib import Path


_V701 = re.compile(r"(?:mmap_.*[_-])?v7[._-]?01(?:[_-].+)?$", re.IGNORECASE)


def reject_retired_cvt_mmap(data_root):
    """Reject named v7.01 products, including symlinks to those roots."""
    root = Path(data_root)
    if any(_V701.fullmatch(part) for part in (*root.parts, *root.resolve().parts)):
        raise ValueError(
            f"CVT v7.01 mmap is no longer supported: {root}. "
            "Use the v6.02 mmap product or a published CVT HDF5 dataset."
        )
