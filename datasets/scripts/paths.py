"""Resolve historical manifest paths after moving the dataset files."""

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFOCUS_DATA = Path("datasets/synthetic/generated/defocus")
LEGACY_DEFOCUS_DATA = Path("data/synthetic/defocus")
MOVED_PREFIXES = {
    LEGACY_DEFOCUS_DATA: DEFOCUS_DATA,
    Path("images/clean"): Path("datasets/team_photos/references"),
    Path("images/cropped_photos"): Path("datasets/team_photos/crops"),
    Path("images/photographs"): Path("datasets/team_photos/raw"),
}


def canonical_path(value):
    path = Path(value)
    for old, new in MOVED_PREFIXES.items():
        if path.is_relative_to(old):
            return new / path.relative_to(old)
    return path


def resolve_path(value, root=PROJECT_ROOT):
    """Prefer the new location and accept an old tree in external fixtures."""
    path = Path(value)
    relocated = root / canonical_path(path)
    original = root / path
    return original if not relocated.exists() and original.exists() else relocated


def defocus_manifest_path(path, root=PROJECT_ROOT):
    """Retain the recorded CSV namespace so historic SHA-256 checks reproduce."""
    relative = path.relative_to(root)
    if relative.is_relative_to(DEFOCUS_DATA):
        relative = LEGACY_DEFOCUS_DATA / relative.relative_to(DEFOCUS_DATA)
    return relative.as_posix()
