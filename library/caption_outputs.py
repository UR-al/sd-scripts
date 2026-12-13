"""Check a batch's output names before opening any caption for writing."""
import os
from pathlib import Path


def caption_path(image_path, extension):
    # Keep the taggers' existing literal suffix convention, including ".en.txt".
    return Path(os.path.splitext(image_path)[0] + extension)


def _identity(path):
    try:
        info = path.stat()
    except FileNotFoundError:
        return None
    # stat follows links. Some filesystems do not provide an inode.
    return (info.st_dev, info.st_ino) if info.st_ino else path.resolve()


def verify_caption_outputs(image_paths, extension, output_path=None):
    """Allow overwriting an existing caption, but never an input image or another planned result."""
    sources = {Path(p) for p in image_paths}
    if output_path:
        destinations = (Path(output_path),)
    else:
        if not extension or "/" in extension or "\\" in extension:
            raise ValueError("Caption output requires a file suffix, e.g. .caption or .txt")
        destinations = (caption_path(p, extension) for p in sources)

    existing_inputs = None
    claimed = set()
    for destination in destinations:
        if destination in sources:
            raise ValueError(f"Caption output would overwrite an input image ({destination})")
        identity = _identity(destination)
        if identity is not None:
            # Build the identity index only if this run would overwrite an existing file.
            if existing_inputs is None:
                existing_inputs = {_identity(path) for path in sources}
            if identity in existing_inputs:
                raise ValueError(f"Caption output points to an input image ({destination})")
        key = destination if identity is None else identity
        if key in claimed:
            raise ValueError(f"Multiple images share the same caption output ({destination}). Use distinct file stems.")
        claimed.add(key)
