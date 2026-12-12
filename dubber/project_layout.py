"""Discover project inputs without modifying original media."""
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ProjectLayout:
    root: Path
    input_dir: Path
    output_dir: Path
    files: dict[str, Path]
    ambiguous: dict[str, tuple[Path, ...]]


_SUFFIXES = {
    "en_srt": (".en.srt", "_en.srt", "_eng.srt"),
    "en_vtt": (".en.vtt", "_en.vtt", "_eng.vtt", ".vtt"),
    "cz_srt": (".cs.srt", ".cz.srt", ".cze.srt", "_cs.srt", "_cz.srt", "_cze.srt"),
    "tr_en": ("[transcript].txt", "[transcript].docx"),
    "tr_cz": ("[transcript_cze].txt", "[transcript_cze].docx"),
}
_VIDEO = {".mp4", ".mkv", ".mov", ".avi"}


def discover_project(folder: str | Path) -> ProjectLayout:
    root = Path(folder).expanduser().resolve()
    if not root.is_dir():
        raise ValueError("Projektová složka neexistuje.")
    if root.name.casefold() == "input":
        root = root.parent
    children = list(root.iterdir())

    def subfolder(name: str) -> Path:
        matches = [p for p in children if p.name.casefold() == name.casefold()]
        if len(matches) > 1 or (matches and not matches[0].is_dir()):
            raise ValueError(f"Nejednoznačná složka {name}.")
        return matches[0] if matches else root / name

    input_dir = subfolder("Input")
    output_dir = subfolder("Output")
    if not input_dir.is_dir():
        raise ValueError("Projekt musí obsahovat podsložku Input.")
    if input_dir.resolve() == output_dir.resolve():
        raise ValueError("Input a Output nesmějí být stejná složka.")
    candidates = sorted((p for p in input_dir.iterdir() if p.is_file()),
                        key=lambda p: p.name.casefold())
    groups = {key: [] for key in ("video", *_SUFFIXES)}
    for path in candidates:
        name = path.name.casefold()
        if path.suffix.casefold() in _VIDEO:
            groups["video"].append(path)
        else:
            for key, suffixes in _SUFFIXES.items():
                if key == "en_vtt" and name.endswith((".cs.vtt", ".cz.vtt", ".cze.vtt", "_cs.vtt", "_cz.vtt", "_cze.vtt")):
                    continue
                if name.endswith(suffixes):
                    groups[key].append(path)
                    break
    files = {key: paths[0] for key, paths in groups.items() if len(paths) == 1}
    ambiguous = {key: tuple(paths) for key, paths in groups.items() if len(paths) > 1}
    return ProjectLayout(root, input_dir, output_dir, files, ambiguous)


def find_rendered_video(root: str | Path, source_video: str | Path) -> Path | None:
    """Find a finished render belonging to this project's input, never a random MP4.

    Prefer a published guided output when present, otherwise the most recent
    native Dubber render. No recursive search into unrelated folders.
    """
    base = Path(root)
    source = Path(source_video)
    if not source.name:
        return None
    published = base / f"{source.stem}_CZE_DUB.mp4"
    if published.is_file():
        return published
    output = base / "Output"
    if not output.is_dir():
        return None
    candidates = [
        p for p in output.glob("*.mp4")
        if p.is_file()
        and p.name.startswith(source.stem + "_")
        and p.name.endswith("_CZ_dubbed.mp4")
    ]
    return max(candidates, key=lambda p: (p.stat().st_mtime_ns, p.name), default=None)


def find_rendered_project(output_dir: str | Path, source_video: str | Path) -> Path | None:
    """Fallback to a previously generated detailed project when no checkpoint exists."""
    folder = Path(output_dir)
    stem = Path(source_video).stem
    if not folder.is_dir():
        return None
    candidates = [
        p for p in folder.glob("*_dubbing_project.json")
        if p.is_file() and p.name.startswith(stem + "_")
    ]
    return max(candidates, key=lambda p: (p.stat().st_mtime_ns, p.name), default=None)
