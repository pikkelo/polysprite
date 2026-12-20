"""Remove test-owned sandboxes without traversing links."""
from pathlib import Path
import shutil


def remove_owned_tree(path, parent):
    path = Path(path)
    parent = Path(parent).resolve(strict=True)
    if path.parent.resolve(strict=True) != parent:
        raise ValueError(f"Sandbox must be directly inside {parent}: {path}")
    if path.is_junction():
        path.rmdir()
        return
    if path.is_symlink():
        path.unlink()
        return
    if not path.exists():
        return
    if path.resolve(strict=True) != parent / path.name:
        raise ValueError(f"Sandbox resolves outside {parent}: {path}")

    # Path.walk leaves symlinked directories in the files list. Remove Windows
    # junctions from the traversal explicitly before removing the ordinary tree.
    for folder, directories, files in path.walk(follow_symlinks=False):
        for name in list(directories):
            child = folder / name
            if child.is_junction():
                child.rmdir()
                directories.remove(name)
        for name in files:
            child = folder / name
            if child.is_junction():
                child.rmdir()
    shutil.rmtree(path)
