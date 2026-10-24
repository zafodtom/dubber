# Dubber

Desktopová aplikace pro automatický český AI dabing videa přes OpenAI API.

## Co aplikace dělá

1. načte video a anglické SRT,
2. volitelně načte české SRT a EN/CZ transcript (`.docx` nebo `.txt`),
3. pokud je dodané české SRT, používá **přesně jeho text i timing** a český text přes OpenAI nepřepisuje,
4. pokud české SRT není, připraví přirozený český dabing z anglických podkladů,
5. podle obsahu vytvoří globální instrukci pro styl hlasu,
6. pro hlas lze zvolit **OpenAI TTS** nebo **Local XTTS-v2**,
7. XTTS-v2 běží v odděleném lokálním prostředí a podporuje české zero-shot voice cloning z referenční WAV,
8. každý český titulek generuje jako jeden samostatný take a ukládá drahý provider výstup do persistentní cache,
9. OpenAI Realtime může řídit timing instrukcí; XTTS používá vlastní speed a společné lokální časové dorovnání,
10. OpenAI refusal nebo konfigurovaná API chyba může volitelně přejít na lokální XTTS fallback,
11. při větší časové odchylce se nejdřív preferuje přirozenější provider-level korekce; FFmpeg `atempo` je až poslední krok,
12. sestaví českou WAV stopu,
13. změří hlasitost originální řeči a českého dabingu ve stejných SRT oknech a český hlas automaticky dorovná,
14. vytvoří MP4 se dvěma přepínatelnými audio stopami: **Original** a **Český dabing**,
15. volitelně vytvoří **CZ mix**, kde se originální stopa při české řeči plynule ztlumí a přes ni se přimíchá český hlas.

FFmpeg se nestahuje ručně – aplikace používá binárku z balíčku `imageio-ffmpeg`.

## Požadavky

- Windows 10/11
- Python 3.11+ (doporučeno 3.12/3.13)
- vlastní OpenAI API key a aktivní API billing
- internetové připojení během přípravy textu a hlasové syntézy

## Nejrychlejší spuštění

1. naklonuj/stáhni repozitář,
2. spusť `install.bat`,
3. spusť `run.bat`,
4. v GUI vyber vstupní soubory, výstupní složku a vlož OpenAI API key,
5. klikni **Spustit vše automaticky**.

Po přechodu ze starší verze spusť `install.bat` znovu, protože Realtime engine používá WebSocket závislost.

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

## Hlasové modely

Výchozí hlasový model:

- **`gpt-realtime-2.1-mini`** – doporučený výchozí model pro dabing.

Další možnosti v GUI:

- `gpt-realtime-2.1` – dražší varianta pro porovnání kvality,
- `gpt-4o-mini-tts-2025-12-15` – legacy fallback; model je deprecated.

Výchozí hlas je `marin`. Pro Realtime jsou v GUI nabízeny aktuální vestavěné hlasy podporované Realtime API.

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

## Kontrola přesnosti textu

Realtime API vrací transkript skutečně vygenerovaného audia. Dubber ho porovná s českým titulkem po odstranění rozdílů v interpunkci a mezerách.

Při neshodě:

1. zaloguje skutečný transkript,
2. pokud jde o běžnou odchylku, zopakuje stejný titulek jednou se silnější instrukcí „verbatim“,
3. pokud transkript vypadá jako odmítnutí Realtime nebo druhý pokus stále nesouhlasí, Realtime audio se **zahodí**,
4. stejný přesný český text se vygeneruje přes nastavený legacy fallback model,
5. v technickém reportu segmentu se uloží `tts_model_used`, `fallback_used` a `fallback_reason`.

Výchozí fallback je `gpt-4o-mini-tts-2025-12-15`. Fallback lze v GUI vypnout; v takovém případě Dubber při odmítnutí raději skončí chybou, než aby do výsledku vložil namluvenou odmítací hlášku.

Kontrolu běžných textových neshod lze v GUI vypnout. Detekce zjevného refusal audia zůstává aktivní, aby se odmítnutí nedostalo do dabingu.


## Lokální XTTS-v2

Dubber umí vedle OpenAI hlasu používat **Coqui XTTS-v2** lokálně:

- čeština `cs`,
- CPU jako výchozí stabilní režim,
- zero-shot voice cloning z referenční WAV,
- více pojmenovaných hlasových profilů,
- profil lze přiřadit i jednotlivé replice,
- persistentní cache podle textu/modelu/profilu/reference/parametrů,
- volitelný OpenAI → XTTS fallback,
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

PyInstaller přibalí `imageio-ffmpeg`, keyring backendy, WebSocket klienta a malý `xtts_worker.py`. PyTorch, `coqui-tts` a XTTS-v2 model se do EXE nebalí; instalují se odděleně z GUI.

## Soukromí a bezpečnost

- API key se nikdy neposílá do GitHubu.
- Celé video se do OpenAI neposílá.
- Do OpenAI se posílají textové podklady a jednotlivé texty dabingových replik.
- Videa a výsledné zvukové soubory zůstávají lokálně.
- Při zveřejňování výsledků dodržuj pravidla OpenAI pro informování, že hlas je AI-generovaný.

## Vývoj

Vývoj probíhá ve feature větvi. `main` se nemerguje automaticky.
