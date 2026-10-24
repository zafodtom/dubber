# Dubber

Desktopová aplikace pro automatický český AI dabing videa přes OpenAI API.

## Co aplikace dělá

1. načte video a anglické SRT,
2. volitelně načte české SRT a EN/CZ transcript (`.docx` nebo `.txt`),
3. pokud je dodané české SRT, používá **přesně jeho text i timing** a český text přes OpenAI nepřepisuje,
4. pokud české SRT není, připraví přirozený český dabing z anglických podkladů,
5. podle obsahu vytvoří globální instrukci pro styl hlasu,
6. přes OpenAI Realtime API drží jednu hlasovou session pro celý render,
7. každý český titulek generuje jako jeden souvislý hlasový take,
8. cílovou délku titulku posílá přímo hlasovému modelu, aby tempo vytvořil přirozeně už při syntéze,
9. kontroluje transkript vygenerovaného audia proti přesnému textu titulku,
10. pokud Realtime text odmítne nebo ho ani po opravě nepřečte přesně, zahodí jeho audio a automaticky vygeneruje jen tento segment přes legacy Speech TTS,
11. při větší časové odchylce nechá model zkusit nový take s korekcí tempa; FFmpeg `atempo` používá až jako jemnou finální korekci,
12. sestaví českou WAV stopu,
13. vytvoří MP4 se dvěma přepínatelnými audio stopami: **Original** a **Český dabing**.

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
- anglické titulky `.srt`,
- OpenAI API key,
- výstupní složka.

Volitelné:

- české `.srt` – pokud jsou zadané, jsou autoritativním zdrojem českého textu i časování,
- anglický transcript `.docx/.txt`,
- český transcript `.docx/.txt`.

## Hlasové modely

Výchozí hlasový model:

- **`gpt-realtime-2.1-mini`** – doporučený výchozí model pro dabing.

Další možnosti v GUI:

- `gpt-realtime-2.1` – dražší varianta pro porovnání kvality,
- `gpt-4o-mini-tts-2025-12-15` – legacy fallback; model je deprecated.

Výchozí hlas je `marin`. Pro Realtime jsou v GUI nabízeny aktuální vestavěné hlasy podporované Realtime API.

## Jak funguje nové časování

Realtime model dostane ke každému titulku přímo informaci například:

```text
Cílová délka: přibližně 3.00 s
Text: <přesný český titulek>
```

Model dostane instrukci, aby přizpůsobil **přirozené tempo, kadenci a pauzy**, ale neměnil žádné slovo.

Výchozí režim **Adaptivní – model + jemné dorovnání** funguje takto:

1. první take vznikne s cílovou délkou,
2. při velké odchylce model dostane informaci o skutečné a cílové délce a vytvoří nový take,
3. u českého SRT se kontroluje Realtime output transcript proti přesnému textu,
4. pouze pokud je výsledné audio ještě o více než přibližně 5 % delší než dostupné okno, použije se jemné `atempo`,
5. kratší audio se uměle nenatahuje; zbytek okna zůstane jako přirozená pauza.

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
- `video_CZ_dubbing.wav` – samostatná česká stopa,
- `video_CZ_dubbing.srt` – finální český dabingový text,
- `video_voice_instruction.txt` – globální hlasová instrukce,
- `video_dubbing_project.json` – technický report včetně modelu a časových korekcí.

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

PyInstaller přibalí `imageio-ffmpeg`, keyring backendy a WebSocket klienta pro Realtime API.

## Soukromí a bezpečnost

- API key se nikdy neposílá do GitHubu.
- Celé video se do OpenAI neposílá.
- Do OpenAI se posílají textové podklady a jednotlivé texty dabingových replik.
- Videa a výsledné zvukové soubory zůstávají lokálně.
- Při zveřejňování výsledků dodržuj pravidla OpenAI pro informování, že hlas je AI-generovaný.

## Vývoj

Vývoj probíhá ve feature větvi. `main` se nemerguje automaticky.
