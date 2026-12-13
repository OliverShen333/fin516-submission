"""Atomic replacement of individual stage outputs on the same filesystem."""
from pathlib import Path
from contextlib import contextmanager
import os
import uuid


def _temporary(path):
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name('.' + target.name + '.' + str(os.getpid()) + '.' + uuid.uuid4().hex + '.tmp')
    return target, temporary


def frame(data, method, path, *args, **kwargs):
    target, temporary = _temporary(path)
    try:
        result = getattr(data, method)(temporary, *args, **kwargs)
        temporary.replace(target)
        return result
    finally:
        temporary.unlink(missing_ok=True)


def text(path, content, *args, **kwargs):
    target, temporary = _temporary(path)
    try:
        result = temporary.write_text(content, *args, **kwargs)
        temporary.replace(target)
        return result
    finally:
        temporary.unlink(missing_ok=True)


@contextmanager
def exclusive_file(path, **kwargs):
    """Publish a complete text file atomically while refusing replacement."""
    target, temporary = _temporary(path)
    try:
        with temporary.open('x', **kwargs) as stream:
            yield stream
        os.link(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)
