# Dubber

Český nástroj pro lokální AI dabing videa **by [Trimenor](https://github.com/zafodtom/trimenor)**.

Dubber převádí časované titulky do české hlasové stopy. Používá OpenAI pro překlad a volitelnou textovou úpravu, ale samotný hlas generuje lokálně pomocí **MOSS-TTS 4B** nebo **XTTS-v2**.

## Co umí

- Načítá video a české SRT, anglické SRT nebo Descript VTT (s časováním textu).
- Pokud je zadáno české SRT, ponechá český text a časování; jinak nabídne překlad EN → CZ pomocí OpenAI.
- Nabízí lokální hlasové enginy MOSS-TTS a XTTS-v2, vlastní hlasové profily a cache.
- Připraví scénář k ruční kontrole, umožní upravit časování a obnovit výstup z existující cache.
- Sestavuje výsledné MP4 se třemi zvukovými stopami: **Original**, **Český dabing**, **Český mix**.
- Hlídá délku výstupního videa vůči originálu a upozorňuje na kolize dabingových replik.
- Podporuje frontu více videí.

Generovaná řeč nemusí vždy přesně odpovídat časovému oknu. U obtížných replik je možné upravit český text, přegenerovat zvuk nebo použít funkci **Opravit časování CZ**. Urychlení řeči a kolize jsou omezeny tak, aby se nepřepisovalo samotné video.

## Požadavky

- Windows 10 nebo 11
- Python 3.12/3.13 (pro MOSS samostatné 64bitové prostředí)
- Ve Windows instalátoru je přibalen ověřený LGPL build FFmpeg; zdrojová instalace vyžaduje dostupný FFmpeg.
- OpenAI API klíč pouze pro překlad/adaptaci textu
- Dostatek místa a RAM pro lokální hlasový model (MOSS 4B má přibližně 9 GB vah)

## Spuštění

1. Spusť `install.bat` pro hlavní prostředí aplikace.
2. Chceš-li používat MOSS-TTS, jednorázově spusť `setup_moss_experiment.bat` (název instalačního skriptu je zachován kvůli kompatibilitě).
3. Spusť `run.bat`.
4. Vyber video, titulky, hlasový engine a výstupní složku.
5. Pro kontrolu scénáře zvol **Připravit texty a styl hlasu**, nebo spusť vše automaticky.

První použití hlasového enginu může vyžadovat stažení modelu. MOSS je provozován v odděleném procesu na CPU a není součástí samostatného EXE buildu.

Další podrobnosti: [MOSS-TTS](docs/MOSS_INTEGRATION.md) · [XTTS-v2](docs/XTTS.md).

## Aktualizace a vývojové verze

Instalovaná aplikace nabízí **Nápověda → Zkontrolovat aktualizace…**, volbu **Vývojové aktualizace** a kontrolu při spuštění. Vývojová vydání se číslují `X.Y.Z-dev.N` a dostupné instalátory se stahují až po potvrzení a ověření SHA-256. Pokud je otevřený scénář, aplikace před výměnou instalace vytvoří obnovovací snapshot. Pro vydávání testovacích verzí lze použít workflow **Windows installer**.

Podrobnosti a postup vydání: [Aktualizace a testovací verze](docs/UPDATES.md).

## Vstupy a výstupy

Priorita titulků: **CZ SRT → Descript EN VTT → EN SRT**. Anglický nebo český transcript TXT/DOCX může posloužit jako doplňkový kontext.

Hlavní soubor `*_CZ_dubbed.mp4` obsahuje původní obraz i přepínatelné audio stopy. Podle zvoleného režimu se mohou uložit také `*_CZ_dubbing.wav`, `*_CZ_mix.wav`, `*_CZ_dubbing.srt` a `*_dubbing_project.json`.

## Soukromí a licence modelů

Videa a syntetizované WAV zůstávají lokálně. Do OpenAI se odesílá pouze text, a to při překladu nebo výslovně zvolené textové adaptaci. API klíč lze uložit do systémového úložiště přes `keyring`.

Váhy XTTS-v2 se **nedistribuují** s aplikací; model se řídí vlastní licencí Coqui Public Model License (CPML) s omezením na nekomerční použití. Před použitím MOSS-TTS ověř licenční podmínky konkrétního modelu. Použití aplikace samo o sobě neuděluje práva k hlasům ani zdrojovému videu.

## English

**Dubber** is a Windows desktop tool for Czech AI video dubbing, developed by [Trimenor](https://github.com/zafodtom/trimenor).

It accepts Czech SRT, Descript English VTT, or English SRT, optionally translates/adapts the text with OpenAI, and synthesizes speech locally using MOSS-TTS or XTTS-v2. The output MP4 provides the original audio, Czech dub, and Czech mix as separate selectable tracks. Cached audio and editable project files support iterative corrections.

Run `install.bat` and then `run.bat`. To enable the CPU-based MOSS engine, also run `setup_moss_experiment.bat` once. Voice model weights are downloaded separately and are subject to their respective licenses.
