"""Updates from the official public DUBBER releases; no credentials required."""
from __future__ import annotations

import hashlib
import json
import re
import tempfile
from pathlib import Path
from urllib.request import Request, urlopen

API = "https://api.github.com/repos/zafodtom/dubber/releases"
BASE = "https://github.com/zafodtom/dubber/releases/download/"
MAX_INSTALLER = 500 * 1024 * 1024


def version_tuple(value):
    """Sort final X.Y.Z above X.Y.Z-dev.N, but below the next patch."""
    match = re.fullmatch(r"v?(\d+)\.(\d+)\.(\d+)(?:-dev\.(\d+))?", value)
    if not match:
        raise ValueError("Nepodporovaný formát verze.")
    major, minor, patch, dev_number = match.groups()
    return (int(major), int(minor), int(patch),
            0 if dev_number is not None else 1,
            int(dev_number) if dev_number is not None else 0)


def request(url):
    return urlopen(Request(url, headers={"User-Agent": "DUBBER-Updater",
                    "Accept": "application/vnd.github+json"}), timeout=30)


def select_update(releases, current, development=False):
    candidates = []
    for release in releases:
        if release.get("draft") or (release.get("prerelease") and not development):
            continue
        tag = release.get("tag_name", "")
        try:
            ver = version_tuple(tag)
        except ValueError:
            continue
        if ver <= version_tuple(current):
            continue
        # Match the installer to its exact release tag, including -dev.N.
        version = tag[1:] if tag.startswith("v") else tag
        if "-dev." in version and not release.get("prerelease"):
            continue
        name = "DUBBER_Setup_" + version + ".exe"
        assets = {x.get("name"): x for x in release.get("assets", [])}
        if name not in assets:
            continue
        expected = BASE + tag + "/" + name
        installer = assets[name]
        if installer.get("browser_download_url") != expected:
            continue
        # GitHub's Releases API now exposes a server-computed SHA-256 digest
        # for each uploaded asset. Prefer a separately published checksum file
        # when available, but accept the API digest for older releases.
        checksum_asset = assets.get(name + ".sha256")
        checksum_url = expected + ".sha256" if checksum_asset else None
        digest = installer.get("digest")
        checksum_value = None
        if checksum_asset:
            if checksum_asset.get("browser_download_url") != checksum_url:
                continue
        elif isinstance(digest, str) and re.fullmatch(r"sha256:[a-fA-F0-9]{64}", digest):
            checksum_value = digest.split(":", 1)[1].lower()
        else:
            continue
        size = installer.get("size", 0)
        if not isinstance(size, int) or not 0 < size <= MAX_INSTALLER:
            continue
        candidates.append((ver, {"version": version,
                          "name": name, "url": expected, "size": size,
                          "checksum_url": checksum_url, "checksum": checksum_value,
                          "prerelease": bool(release.get("prerelease"))}))
    return max(candidates, key=lambda x:x[0])[1] if candidates else None


def check_update(current, development=False):
    with request(API+"?per_page=50") as response:
        releases = json.loads(response.read(4*1024*1024))
    return select_update(releases, current, development)


def download_update(update, directory=None, progress=None):
    if not update["url"].startswith(BASE):
        raise ValueError("Neplatný zdroj aktualizace.")
    checksum_url = update.get("checksum_url")
    checksum_value = update.get("checksum")
    if checksum_url:
        if checksum_url != update["url"] + ".sha256":
            raise ValueError("Neplatný zdroj kontrolního součtu.")
    elif not isinstance(checksum_value, str) or not re.fullmatch(r"[a-f0-9]{64}", checksum_value):
        raise ValueError("Chybí důvěryhodný SHA-256 kontrolní součet.")
    if not re.fullmatch(r"DUBBER_Setup_\d+\.\d+\.\d+(?:-dev\.\d+)?\.exe", update["name"]):
        raise ValueError("Neplatný název instalátoru.")
    if checksum_url:
        with request(checksum_url) as response:
            checksum = response.read(1024).decode("ascii").strip().lower()
    else:
        checksum = checksum_value
    if not re.fullmatch(r"[a-f0-9]{64}", checksum):
        raise ValueError("Neplatný kontrolní součet.")
    root = Path(directory) if directory else Path(tempfile.mkdtemp(prefix="dubber_update_"))
    root.mkdir(parents=True, exist_ok=True)
    target = root / update["name"]
    part = target.with_suffix(".part")
    digest = hashlib.sha256()
    total = 0
    try:
        with request(update["url"]) as response, part.open("wb") as stream:
            while True:
                block = response.read(256*1024)
                if not block:
                    break
                total += len(block)
                if total > update["size"] or total > MAX_INSTALLER:
                    raise ValueError("Neočekávaná velikost aktualizace.")
                stream.write(block)
                digest.update(block)
                if progress:
                    progress(int(total*100/update["size"]))
        if total != update["size"] or digest.hexdigest() != checksum:
            raise ValueError("Kontrolní součet nebo velikost instalátoru nesouhlasí.")
        part.replace(target)
        return target
    finally:
        part.unlink(missing_ok=True)
