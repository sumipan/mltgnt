from __future__ import annotations

import os
from pathlib import Path

from ghdag.io import atomic_write_text as _ghdag_atomic_write_text


def atomic_write_text(path: Path, text: str, *, encoding: str = "utf-8") -> None:
    """Write ``text`` atomically through ``ghdag.io.atomic_write_text``.

    This wrapper stays because the ghdag helper does not choose the file mode:
    mltgnt files keep the mode of an existing target, and a new file gets
    ``0o666 & ~umask`` like a plain ``open()``. The mode is restored after the
    ghdag write.
    """
    path = Path(path)
    if path.exists():
        mode = path.stat().st_mode & 0o777
    else:
        umask = os.umask(0)
        os.umask(umask)
        mode = 0o666 & ~umask
    _ghdag_atomic_write_text(path, text, encoding)
    os.chmod(path, mode)
