"""Copies out of the immutable, read-only release tree must be writable.

A release checkout is made read-only (directories 0555, files 0444). shutil.copytree and
shutil.copy2 carry those modes into the copy, so a later mkdir, a LaTeX run or a figure
script that writes next to the copied sources fails with PermissionError. Every copy of a
package tree or file into a work or output location goes through this module.
"""
from pathlib import Path
import os
import shutil
import stat


def make_writable(path):
    """Give the owner write access to a file, or to a directory tree (symlinks untouched)."""
    path = Path(path)
    if path.is_symlink():
        return
    if path.is_dir():
        path.chmod(path.stat().st_mode | stat.S_IWUSR | stat.S_IRUSR | stat.S_IXUSR)
        for current, directories, files in os.walk(path):
            for name in directories + files:
                entry = Path(current) / name
                if not entry.is_symlink():
                    mode = entry.stat().st_mode
                    entry.chmod(mode | stat.S_IWUSR | stat.S_IRUSR | (stat.S_IXUSR if entry.is_dir() else 0))
    elif path.exists():
        path.chmod(path.stat().st_mode | stat.S_IWUSR | stat.S_IRUSR)


def copytree_writable(source, destination, **options):
    """shutil.copytree whose result (and any pre-existing destination) is writable."""
    destination = Path(destination)
    options.setdefault('copy_function', shutil.copyfile)
    if destination.exists():
        make_writable(destination)
    shutil.copytree(source, destination, **options)
    make_writable(destination)
    return destination


def copyfile_writable(source, destination):
    """shutil.copyfile that also replaces a read-only destination and leaves a writable file."""
    destination = Path(destination)
    if destination.exists() and not destination.is_symlink():
        make_writable(destination.parent)
        make_writable(destination)
    shutil.copyfile(source, destination)
    make_writable(destination)
    return destination


def remove_empty_tree(path):
    """Remove a directory that holds only directories (the skeleton left after the files were moved aside).

    Returns False, and removes nothing, when any file or symbolic link is below it. Directories that the
    release modes made read-only are opened up first; the path itself is kept, only its content is removed.
    """
    path = Path(path)
    for current, directories, files in os.walk(path):
        if files or any((Path(current) / name).is_symlink() for name in directories):
            return False
    for current, directories, files in os.walk(path, topdown=False):
        for name in directories:
            directory = Path(current) / name
            directory.parent.chmod(directory.parent.stat().st_mode | stat.S_IWUSR | stat.S_IXUSR)
            directory.rmdir()
    return True
