from __future__ import annotations

import re
import shutil
import sys
from pathlib import Path
from importlib.metadata import distributions


DEST = Path(sys.argv[1] if len(sys.argv) > 1 else "build/THIRD_PARTY_LICENSES")
DEST.mkdir(parents=True, exist_ok=True)
index = [
    "# Third-party Python package license inventory",
    "",
    "Generated from the exact installed build environment. Package license",
    "texts found in wheel metadata are copied below. Entries without a copied",
    "text are listed with their metadata expression and project URL for review.",
    "",
]
copied = 0

for dist in sorted(distributions(), key=lambda d: (d.metadata.get("Name") or "").lower()):
    name = dist.metadata.get("Name") or "unknown"
    version = dist.version
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", name)
    package_dir = DEST / f"{safe}-{version}"
    candidates = []
    for item in dist.files or ():
        rel = str(item).replace("\\", "/")
        base = Path(rel).name
        lower = base.lower()
        if "/licenses/" in "/" + rel.lower() or (
            re.match(r"^(license|licence|copying|notice)([._-]|$)", lower)
            and Path(base).suffix.lower() in {".txt", ".md", ".rst", ""}
        ):
            try:
                source = Path(dist.locate_file(item))
                if source.is_file():
                    candidates.append((rel, source))
            except OSError:
                continue
    unique = {}
    for rel, source in candidates:
        unique[rel] = source
    copied_for_package = []
    for rel, source in sorted(unique.items()):
        destination = package_dir / Path(rel).name
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            destination = package_dir / (Path(rel).parent.name + "_" + Path(rel).name)
        shutil.copy2(source, destination)
        copied_for_package.append(destination.name)
        copied += 1
    license_expr = dist.metadata.get("License-Expression") or dist.metadata.get("License") or "Not declared in installed metadata"
    project_urls = dist.metadata.get_all("Project-URL") or []
    homepage = next((u.split(",", 1)[-1].strip() for u in project_urls if u.lower().startswith(("homepage,", "source,", "repository,"))), "")
    index.extend([
        f"## {name} {version}",
        "",
        f"- License metadata: {license_expr}",
        f"- Project: {homepage or 'See package metadata in DEPENDENCY_VERSIONS.txt'}",
        f"- License files copied: {', '.join(copied_for_package) if copied_for_package else 'No separate license file exposed by this installed distribution'}",
        "",
    ])

(DEST / "INDEX.md").write_text("\n".join(index), encoding="utf-8")
print(f"Collected {copied} license/notice files for {len(list(distributions()))} distributions into {DEST}")
