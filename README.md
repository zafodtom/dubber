# Dubber

Desktopová aplikace pro český AI dabing videa: **OpenAI pouze pro volitelný překlad EN→CZ, lokální XTTS-v2 pro veškerou hlasovou syntézu.**

## Co aplikace dělá

1. načte video a alespoň jedno SRT,
2. pokud je dodané CZ SRT, použije přesně jeho text i timing a OpenAI není potřeba,
3. pokud CZ SRT chybí, použije EN SRT a OpenAI vytvoří český dabingový překlad,
4. hlas generuje **výhradně lokální Coqui XTTS-v2** z vybraného referenčního WAV profilu,
5. pro každý segment zkusí až tři XTTS take a kalibruje nativní `speed` podle SRT okna,
6. krátký hotový WAV se už uměle nezpomaluje; pokud je stále kratší, zbytek SRT okna zůstane tichý,
7. příliš dlouhý take se po nativní kalibraci případně jemně zrychlí přes FFmpeg `atempo`,
8. česká stopa se loudness-matchne proti originální řeči ve stejných SRT oknech,
9. vznikne dual-audio MP4 a volitelný CZ mix s výrazně potlačeným originálem pod českým hlasem.

FFmpeg se nestahuje ručně – aplikace používá binárku z balíčku `imageio-ffmpeg`.

## Požadavky

- Windows 10/11
- Python 3.11+ (doporučeno 3.12/3.13)
- OpenAI API key jen pokud se má překládat z EN SRT do češtiny
- po stažení XTTS modelu lze hlasovou syntézu provozovat zcela lokálně

## Nejrychlejší spuštění

1. naklonuj/stáhni repozitář,
2. spusť `install.bat`,
3. spusť `run.bat`,
4. v GUI vyber vstupní soubory, výstupní složku a XTTS hlasový profil,
5. OpenAI API key vyplň jen při EN→CZ překladu,
6. klikni **Spustit vše automaticky**.

API key lze bezpečně uložit přes Python `keyring` do systémového úložiště. Neukládá se do repozitáře ani do `settings.json`.

## Vstupy

Povinné:

- video (`.mp4`, `.mkv`, `.mov`, `.avi`),
- alespoň jedno SRT:
  - **CZ SRT** – použije se přímo, EN není potřeba, nebo
  - **EN SRT** – pokud CZ chybí, Dubber vytvoří český překlad,
- OpenAI API key pro textovou přípravu / překlad,
- výstupní složka.

Volitelné:

- druhé SRT – pokud jsou zadané CZ i EN, **CZ je autoritativní** pro text a timing a EN slouží jen jako kontext,
- anglický transcript `.docx/.txt`,
- český transcript `.docx/.txt`.

## Hlasový engine

Pro hlas se používá pouze **Local XTTS-v2**. OpenAI TTS, Realtime hlas i legacy TTS fallback byly z aplikace odstraněny.

## Logika CZ / EN titulků

Dubber používá jednoduchou prioritu:

```text
CZ SRT existuje
→ použít přesný CZ text + přesný CZ start/end
→ EN SRT není povinné

CZ SRT chybí, EN SRT existuje
→ použít EN jako zdroj
→ OpenAI vytvoří český dabingový překlad
→ překlad se snaží využít přibližně 85–100 % původního řečového okna

CZ + EN existují
→ CZ je autoritativní
→ EN pouze doplňkový kontext
```

## Jak funguje nové časování

Realtime model dostane ke každému titulku přímo informaci například:

```text
Cílová délka: přibližně 3.00 s
Text: <přesný český titulek>
```

Model dostane instrukci, aby přizpůsobil **přirozené tempo, kadenci a pauzy**, ale neměnil žádné slovo.

Čas SRT se nyní chápe jako **cílové řečové okno**: začátek a konec titulku odpovídají začátku a konci skutečné řeči ve zdroji. Dubber si proto nepůjčuje čas z následující mezery.

Výchozí režim **Adaptivní – model + jemné dorovnání** funguje takto:

1. první take vznikne s cílovou délkou,
2. při velké odchylce model dostane informaci o skutečné a cílové délce a vytvoří nový take,
3. u českého SRT se kontroluje Realtime output transcript proti přesnému textu,
4. pokud je audio delší než SRT okno, Dubber jej nejdřív zkusí přirozeně zrychlit v TTS a až pak použije malé `atempo`,
5. pokud je audio výrazně kratší než SRT okno, Dubber zkusí delší přirozené frázování / nižší nativní XTTS speed,
6. finální zpomalení je kvůli přirozenosti omezené; pokud by přesné vyplnění vyžadovalo více než zhruba 15% post-process zpomalení, Dubber ponechá bezpečný limit a vypíše varování, že český text je pro dané okno příliš krátký.

Další režimy:

- **Pouze model – bez FFmpeg zrychlení**: žádné `atempo`; vhodné pro porovnání čisté kvality Realtime,
- **Přesné – těsnější finální dorovnání**: po modelových pokusech použije přísnější finální časovou korekci.

## Lokální XTTS-v2

Dubber používá **Coqui XTTS-v2** jako jediný hlasový engine:

- čeština `cs`,
- CPU jako výchozí stabilní režim,
- zero-shot voice cloning z referenční WAV,
- více pojmenovaných hlasových profilů,
- profil lze přiřadit i jednotlivé replice,
- persistentní cache podle textu/modelu/profilu/reference/parametrů,
- průběžné ukládání projektu, přerušení dávky a regenerace vybrané repliky.

XTTS je záměrně instalován do odděleného prostředí; PyTorch ani modelové váhy nejsou součástí hlavního Dubber EXE.

**Důležité:** XTTS-v2 modelové váhy jsou pod Coqui Public Model License (CPML), která dovoluje pouze nekomerční použití modelu a jeho výstupů. Dubber proto modelové váhy nedistribuuje a stažení z GUI vyžaduje explicitní potvrzení licence.

Podrobná instalace, architektura, hardware a testování: [docs/XTTS.md](docs/XTTS.md).

## Dva režimy práce

### Automaticky

**Spustit vše automaticky** provede celý proces od vstupů až po hotové MP4.

### S kontrolou scénáře

1. **Připravit texty a styl hlasu**,
2. otevři záložku *Dabingový scénář*,
3. případně uprav lokální intonaci nebo globální instrukci hlasu,
4. pokud byl použit český SRT, jeho text je v tabulce zamčený,
5. klikni **Vytvořit hotové video**.

## Výstupy

Pro vstup `video.mp4` typicky vzniknou:

- `video_CZ_dubbed.mp4` – video se dvěma audio stopami:
  - stopa 1: **Original**,
  - stopa 2: **Český dabing** (`language=ces`),
- `video_CZ_only.mp4` – pouze český hlas, pokud je zapnuto,
- `video_CZ_dubbing.wav` – samostatná česká stopa po loudness matchingu,
- `video_CZ_mix.wav` – kombinovaný zvuk: originální pozadí + český hlas,
- `video_CZ_mixed.mp4` – video s kombinovanou českou mix stopou, pokud je zapnuto,
- `video_CZ_dubbing.srt` – finální český dabingový text,
- `video_voice_instruction.txt` – globální hlasová instrukce,
- `video_dubbing_project.json` – technický report včetně modelu a časových korekcí.

## Hlasitost a kombinovaný CZ mix

Po sestavení české WAV stopy Dubber vezme **stejná SRT řečová okna** z originální audio stopy a z českého dabingu. Přes FFmpeg loudnorm změří jejich integrovanou hlasitost a český hlas zesílí nebo zeslabí tak, aby odpovídal originální řeči. Volitelný offset v LU dovoluje mít CZ hlas záměrně o něco výš nebo níž.

Kombinovaný výstup nepoužívá source separation. Dubber při aktivním českém hlasu přes sidechain kompresi plynule ztlumí celou originální stopu a český hlas přimíchá přes ni. Díky tomu zůstávají hudba a ruchy, ale původní anglický hlas může být v některých scénách ještě slabě slyšet. Pro úplné odstranění dialogu by byl potřeba samostatný source-separation model.

## FFmpeg mux

Hlavní MP4 nepřekóduje obraz: video stream se kopíruje, obě audio stopy se uloží do AAC. FFmpeg průběh je během muxování vidět živě v záložce *Průběh*.

## EXE build

Spusť:

```bat
build_exe.bat
```

Výsledek:

```text
dist\Dubber\Dubber.exe
```

PyInstaller přibalí `imageio-ffmpeg`, keyring backendy a malý `xtts_worker.py`. PyTorch, `coqui-tts` a XTTS-v2 model se do EXE nebalí; instalují se odděleně z GUI.

## Soukromí a bezpečnost

- API key se nikdy neposílá do GitHubu.
- Celé video se do OpenAI neposílá.
- Do OpenAI se text posílá pouze při EN→CZ překladu. CZ-only workflow může běžet bez OpenAI.
- Videa a výsledné zvukové soubory zůstávají lokálně.
- Při zveřejňování výsledků dodržuj pravidla OpenAI pro informování, že hlas je AI-generovaný.

## Vývoj

Vývoj probíhá ve feature větvi. `main` se nemerguje automaticky.
