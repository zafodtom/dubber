# Dubber – aktualizace a vývojová vydání

## Kanály

- **Stabilní:** GitHub Release `vX.Y.Z`, vydaný z ověřeného `main`.
- **Vývojový:** GitHub prerelease `vX.Y.Z-dev.N`, s unikátním pořadovým číslem běhu GitHub Actions.
- V aplikaci: **Nápověda → Vývojové aktualizace**. Zapnuté znamená přijímat stable i dev vydání. Vypnuté znamená pouze stable.
- **Nápověda → Kontrolovat aktualizace při spuštění**: pouze kontrola dostupnosti; instalace se vždy potvrzuje.
- **Nápověda → Zkontrolovat aktualizace…**: ruční kontrola.

Aktualizátor porovnává celé SemVer pořadí: `0.3.6-dev.2 < 0.3.6-dev.10 < 0.3.6 < 0.3.7-dev.1`.
Nevydané commity samy o sobě nejsou instalovatelné aktualizace. Vydání vyžaduje úspěšný Windows build, testy a zveřejnění prerelease.

## První instalace a další aktualizace

První vývojový instalátor je potřeba získat z GitHub Releases (přechod ze zdrojového checkoutu se neprovádí automaticky). Od té chvíle může instalovaná aplikace vyhledat další nová vydání a po výslovném potvrzení stáhnout ověřený instalátor a sama jej spustit po ukončení Dubberu.

Pokud je v aplikaci otevřený scénář, před aktualizací se uloží obnovovací soubor `update-recovery-*.json` do uživatelské složky Dubber. Při běžícím dabingu nebo spuštění přímo z Python zdrojů instalaci aplikace nespuští. Aktualizaci není možné provést potichu během aktivního renderu.

## Vydání vývojového instalátoru z GitHubu

Dostupné workflow: **Actions → Windows installer** (`.github/workflows/windows-installer.yml`).

### Ručně

1. Vybrat **Run workflow** z připravené vývojové větve (nikoli `main`).
2. Nastavit `publish_prerelease=true`, `repair_release_checksum` nechat prázdné.
3. Po úspěchu Windows testů, distribuce a kontroly SHA-256 workflow publikuje unikátní `-dev.N` prerelease.

### Přímo přes GitHub commit – vhodné pro ChatGPT

1. Z připravené vývojové větve vytvořit novou větev `dev-release/<identifikator>`.
2. Přidat soubor `.github/dev-release-request.txt` s popisem vydání. **Pouze commit zasahující tento soubor** spouští automatický vydávací workflow v `dev-release/**`.
3. Úspěšný build vytvoří prerelease `v<nasledujici_patch>-dev.<run_number>`, instalátor `DUBBER_Setup_<verze>.exe` a jeho SHA-256.
4. Výsledek ověřit v **Actions** a **Releases**. Neúspěšné sestavení nesmí být prezentováno jako hotové vydání.

Pro nový test vytvořit novou `dev-release/*` větev; historické dev tagy a instalátory se nepřepisují. Neprovádět tento release commit bez výslovného požadavku na vývojové vydání.

## Bezpečnost

- HTTPS a přesné URL oficiálních GitHub Release assets.
- Název instalátoru se musí shodovat s verzí (včetně případného `-dev.N`).
- Ověření velikosti a SHA-256 před spuštěním (release soubor nebo GitHub API digest).
- Žádné automatické stažení a instalace nepodepsaných buildů bez potvrzení uživatele.
- Nikdy nevydávat z běžného vývojového commitu bez explicitního release požadavku.

## Technická omezení

Aktualizátor neumí samočinně aktualizovat Git checkout spuštěný `run.bat`; je určen pro nainstalovaný Windows balíček. Lokální modely XTTS a MOSS a datové soubory mají zůstat mimo instalační adresář, aby je update nepřepsal.
