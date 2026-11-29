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
