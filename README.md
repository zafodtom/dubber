# Dubber

Desktopová aplikace pro automatický český AI dabing videa přes OpenAI API.

## Co aplikace dělá

1. načte video a anglické SRT,
2. volitelně použije české SRT a EN/CZ transcript (`.docx` nebo `.txt`) jako další kontext,
3. spojí rozsekané titulky do přirozených mluvených replik,
4. přes OpenAI Responses API připraví přirozený český dabingový text s ohledem na dostupný čas,
5. podle obsahu automaticky vytvoří instrukci pro styl hlasu,
6. přes OpenAI TTS vygeneruje každou repliku jako WAV,
7. odstraní přebytečné ticho na začátku a konci,
8. příliš dlouhou repliku nejprve nechá jazykově zkrátit; malé rozdíly dorovná změnou tempa bez změny výšky hlasu,
9. pomocí FFmpeg sestaví českou zvukovou stopu a výsledné MP4,
10. volitelně vytvoří také variantu pouze s českým hlasem.

FFmpeg se nestahuje ručně – aplikace používá binárku dodanou balíčkem `imageio-ffmpeg`.

## Požadavky

- Windows 10/11
- Python 3.11+ (doporučeno 3.12/3.13)
- vlastní OpenAI API key a aktivní API billing
- internetové připojení během přípravy textu a TTS

## Nejrychlejší spuštění

1. naklonuj/stáhni repozitář,
2. spusť `install.bat`,
3. spusť `run.bat`,
4. v GUI vyber vstupní soubory, výstupní složku a vlož OpenAI API key,
5. klikni **Spustit vše automaticky**.

Aplikace umí API key uložit přes Python `keyring` do systémového úložiště přihlašovacích údajů. Klíč se neukládá do repozitáře ani do `settings.json`.

## Vstupy

Povinné:

- video (`.mp4`, `.mkv`, `.mov`, `.avi`),
- anglické titulky `.srt`,
- OpenAI API key,
- výstupní složka.

Volitelné, ale doporučené:

- české `.srt` – použije se jako návrh, anglický originál zůstává významově autoritativní,
- anglický transcript `.docx/.txt`,
- český transcript `.docx/.txt`.

## Dva režimy práce

### Automaticky

**Spustit vše automaticky** provede celý proces od vstupů až po hotové MP4 bez zásahu.

### S kontrolou scénáře

1. **Připravit texty a styl hlasu**,
2. otevři záložku *Dabingový scénář*,
3. případně uprav české repliky, lokální intonaci nebo globální TTS instrukci,
4. klikni **Vytvořit hotové video**.

## Výstupy

Pro vstup `video.mp4` vzniknou typicky:

- `video_CZ_dubbed.mp4` – český dabing + ztlumený původní zvuk,
- `video_CZ_only.mp4` – pouze český hlas (pokud je zapnuto),
- `video_CZ_dubbing.wav` – samostatná česká stopa,
- `video_CZ_dubbing.srt` – finální český dabingový text,
- `video_voice_instruction.txt` – instrukce použité pro TTS,
- `video_dubbing_project.json` – technický report segmentů a časových úprav.

## Výchozí OpenAI modely

- příprava textu: `gpt-5.6-luna` (v GUI lze změnit),
- TTS: `gpt-4o-mini-tts`,
- výchozí hlas: `marin`.

TTS model podporuje instrukce stylu, rychlost a WAV výstup. Seznam hlasů v GUI odpovídá aktuálním vestavěným hlasům OpenAI SDK.

## Časování

Aplikace nevnucuje každé české větě přesný konec titulku. Pro každou repliku bere jako praktický limit začátek následující repliky, takže může využít přirozené pauzy v originále.

Pokud je česká TTS replika příliš dlouhá:

1. při větším přesahu se až dvakrát zkusí zkrátit český text a TTS vygenerovat znovu,
2. zbylý menší rozdíl se dorovná FFmpeg filtrem `atempo`,
3. kratší repliky se uměle nezpomalují.

## Původní audio

Výchozí nastavení ponechává původní stopu pod českým hlasem na `-22 dB`. Hodnotu lze v GUI změnit. Druhý výstup může obsahovat pouze český dabing.

## EXE build

Spusť:

```bat
build_exe.bat
```

Výsledek bude v:

```text
dist\Dubber\Dubber.exe
```

Build používá PyInstaller a přibalí `imageio-ffmpeg` i keyring backendy.

## Soukromí a bezpečnost

- API key se nikdy neposílá do GitHubu.
- Videa a generované zvuky zůstávají lokálně; do OpenAI se posílají textové podklady a jednotlivé texty pro TTS, nikoli celé video.
- `.gitignore` ignoruje běžná média, pracovní adresáře a `.env` soubory.
- Při zveřejňování výsledků dodržuj pravidla OpenAI pro zřetelné informování, že použitý hlas je AI-generovaný.

## Vývoj

Aktuální implementace je vyvíjena ve feature větvi. `main` se nemerguje automaticky.
