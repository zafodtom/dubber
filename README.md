# Dubber

Desktopová aplikace pro český AI dabing videa: **OpenAI pouze pro textový překlad/adaptaci, lokální XTTS-v2 pro veškerou hlasovou syntézu.**

## Co aplikace dělá

1. načte video a CZ SRT, Descript EN VTT nebo EN SRT,
2. pokud je dodané CZ SRT, použije přesně jeho text i timing a OpenAI není potřeba,
3. pokud CZ SRT chybí, preferuje Descript EN VTT s časováním textu; jinak použije EN SRT, a OpenAI vytvoří český dabingový překlad,
4. hlas generuje **výhradně lokální Coqui XTTS-v2** z vybraného referenčního WAV profilu,
5. pro každý segment zkusí až tři XTTS take a kalibruje nativní `speed` podle SRT okna,
6. krátký hotový WAV se už uměle nezpomaluje; pokud je stále kratší, zbytek SRT okna zůstane tichý,
7. příliš dlouhý take se po nativní kalibraci případně jemně zrychlí přes FFmpeg `atempo`,
8. česká stopa se loudness-matchne proti originální řeči ve stejných SRT oknech,
9. vznikne jeden hlavní MP4 se třemi přepínatelnými audio stopami: **Original / Český dabing / Český mix**.

FFmpeg se nestahuje ručně – aplikace používá binárku z balíčku `imageio-ffmpeg`.

## Požadavky

- Windows 10/11
- Python 3.11+ (doporučeno 3.12/3.13)
- OpenAI API key jen pokud se má překládat z anglického VTT/SRT do češtiny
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
- alespoň jeden časovaný podklad:
  - **CZ SRT** – použije se přesně; EN ani OpenAI API key nejsou potřeba, nebo
  - **Descript EN VTT** – preferovaný vstup pro překlad s vnitřním časováním slov, nebo
  - **EN SRT** – záložní vstup pro překlad přes OpenAI,
- XTTS hlasový profil,
- výstupní složka.

OpenAI API key je povinný pouze při EN→CZ překladu.

Volitelné:

- současné EN VTT a EN SRT – VTT má přednost; při zadaném CZ SRT slouží angličtina jen jako kontext,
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

CZ SRT chybí, Descript EN VTT existuje
→ načíst čistý text a vnitřní časové značky slov
→ případně rozdělit dlouhé VTT bloky na přirozenější promluvy
→ OpenAI vytvoří český dabingový překlad

CZ SRT chybí a VTT chybí, EN SRT existuje
→ seskupit EN titulky do promluv jako dosud
→ OpenAI vytvoří český dabingový překlad

CZ SRT + EN VTT/SRT existují
→ CZ je autoritativní
→ EN pouze doplňkový kontext
```

## Volitelná dabingová adaptace českého textu

CZ SRT může fungovat dvěma způsoby:

- **přesný CZ režim** – text zůstane beze změny a hlas vzniká zcela lokálně,
- **dabingově přizpůsobit CZ text délce** – vyžaduje OpenAI API key, ale používá OpenAI pouze jako textového editora.

Adaptace není založená na počtu znaků předem. Dubber nejdřív vygeneruje přirozený XTTS take a změří jeho skutečnou délku. Textovou adaptaci používá především u replik kratších než přibližně 80 % SRT řečového okna. Původní XTTS take se vždy zachová jako kandidát a upravený text ho nahradí jen tehdy, když skutečný nový render časování zlepší. Pokud je i první adaptace stále výrazně krátká, může proběhnout ještě jedna korekce. Příliš dlouhé repliky se textově nepřepisují; řeší se mírným XTTS speed a finálním `atempo`. Původní CZ SRT zůstává autoritativním významovým podkladem v `draft_czech`.

Tento režim je určen hlavně pro titulky, které jsou významově správné, ale příliš komprimované pro dabing.

## Jak funguje časování

Čas SRT se chápe jako řečové okno zdrojového mluvčího, ale Dubber už nepoužívá XTTS `speed` jako přesný regulátor délky.

Pro každý segment:

1. vznikne přirozený XTTS take,
2. pokud je replika příliš dlouhá, může vzniknout ještě jeden mírně rychlejší take,
3. pokud je replika kratší, Dubber analyzuje originální audio ve stejném SRT okně a detekuje jeho nízkoenergetické pauzy,
4. v českém WAV se hledají pouze **frázové pauzy delší přibližně než 140 ms**; krátké mezislovní/mikro-pauzy se nikdy neroztahují,
5. každá frázová pauza se smí prodloužit nejvýše asi o 300 ms a celkově se do věty vloží jen omezená část chybějícího času,
6. vyslovené části české řeči se při tomto kroku časově nenatahují,
7. pokud je český text i po přenesení frázových pauz lexikálně kratší, zbytek okna zůstane tichý **na konci repliky**, ne uvnitř věty, a segment dostane varování,
8. příliš dlouhý výsledný take lze nakonec jemně zrychlit přes FFmpeg `atempo`.

XTTS dostává deterministický seed podle textu a hlasového profilu, takže opakovaná generace je stabilnější a srovnání jednotlivých rychlostí není rušeno náhodně jiným samplingem.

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

## Fronta více videí

V záložce **Fronta** lze připravit více videí předem:

1. nastav video, CZ SRT nebo Descript EN VTT / EN SRT, výstupní složku, XTTS profil a ostatní volby,
2. klikni **Přidat aktuální nastavení do fronty**,
3. změň vstupy pro další video a přidej další položku,
4. klikni **Spustit frontu**.

Každá položka je snapshot svého nastavení, takže pozdější změna formuláře už předchozí položku nezmění. Úlohy se zpracují postupně; chyba jedné položky nezastaví ostatní. Stav je vidět jako **Čeká / Běží / Hotovo / Chyba / Přerušeno**. Tlačítko **Zastavit frontu** přeruší aktuální úlohu a další už nespustí.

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

Pro vstup `video.mp4` vznikne hlavní:

- `video_CZ_dubbed.mp4` – video **vždy se třemi audio stopami**:
  - stopa 1: **Original**,
  - stopa 2: **Český dabing** (`language=ces`),
  - stopa 3: **Český mix** (`language=ces`).

Technické/doplňkové soubory:

- `video_CZ_dubbing.wav` – samostatná čistá česká stopa po loudness matchingu,
- `video_CZ_mix.wav` – kombinovaný zvuk: originální pozadí + český hlas,
- `video_CZ_dubbing.srt` – finální český dabingový text skutečně vybraný při renderu,
- `video_voice_instruction.txt` – technický metadata soubor,
- `video_dubbing_project.json` – technický report včetně modelu a časových korekcí.

Samostatné `*_CZ_mixed.mp4` a `*_CZ_only.mp4` už nejsou potřeba; obě varianty jsou přímo audio stopami hlavního MP4.

## Hlasitost a kombinovaný CZ mix

Po sestavení české WAV stopy Dubber vezme **stejná SRT řečová okna**, z obou stop vybere pouze aktivní řečové rámce a teprve potom změří LUFS. Automatická korekce je omezená na ±6 dB, takže tichý originál už nemůže český hlas stáhnout o 15–17 dB. Volitelný offset v LU dovoluje mít CZ hlas záměrně výš nebo níž.

Kombinovaný výstup nepoužívá source separation. V každém SRT řečovém okně se originální stopa deterministicky stáhne přibližně o 20 dB a český hlas se přidá zhruba +3 dB nad svou čistou úroveň; mimo SRT okna zůstává originál beze změny. Díky tomu anglický hlas už nesoutěží s češtinou na stejné úrovni. Pro úplné odstranění anglického dialogu by byl potřeba samostatný source-separation model.

## FFmpeg mux

Hlavní MP4 nepřekóduje obraz: video stream se kopíruje, všechny tři audio stopy se uloží do AAC. FFmpeg průběh je během muxování vidět živě v záložce *Průběh*.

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
- Do OpenAI se text posílá pouze při EN→CZ překladu nebo při výslovně zapnuté dabingové adaptaci CZ textu. Přesný CZ-only režim může běžet bez OpenAI.
- Videa a výsledné zvukové soubory zůstávají lokálně.
- Při zveřejňování výsledků dodržuj pravidla OpenAI pro informování, že hlas je AI-generovaný.

## Vývoj

Vývoj probíhá ve feature větvi. `main` se nemerguje automaticky.


### AI režie dabingu (volitelná)

Experimentální AI režii doporučujeme při porovnávání hlasových výstupů ponechat vypnutou.
Na hlavní záložce lze zapnout „AI režie dabingu po překladu“. Po vytvoření českého
textu odešle Dubber dávky replik OpenAI k textové analýze přednesu a kontinuity.
Režijní údaje (`emotion`, `pace`, `emphasis`, `pause_after_ms` a poznámka)
se uloží do pole `delivery` jednotlivých segmentů projektu. Výchozí text
replik se v této fázi nemění. XTTS-v2 neumí přímo přijímat režijní instrukce;
aktuálně se uplatní jen omezená úprava tempa (pomalé −4 %, svižné +4 %).
Počítejte s dodatečnými textovými požadavky API. Pokud je funkce vypnutá
nebo chybí API klíč, aplikace běží bez této fáze.

U neobvykle dlouhých krátkých XTTS reakcí se Dubber po standardním pokusu
může pokusit o odlišné generování s alternativním seedem. První standardní
seed a jeho cache zůstávají kompatibilní se staršími projekty.


### Opakovatelné porovnávání hlasu a algoritmů

Po volbě **Připravit texty a styl hlasu** lze na záložce Dabingový scénář
použít **Uložit český scénář…**. Soubor JSON obsahuje české formulace,
časové intervaly a případná přiřazení XTTS profilů, nikoli staré WAV soubory
nebo cache klíče. Přes **Načíst český scénář…** jej lze znovu použít a
stisknout **Vytvořit hotové video**; nová fáze EN→CZ překladu se nespustí.
Při načtení se také vypne volitelná textová adaptace, aby se znění neměnilo.
Srovnávací render lze opakovat s jiným hlasovým profilem nebo nastavením
XTTS při zachování stejného scénáře. Automatický režim „Spustit vše“
nadále připravuje nový překlad.

Experimentální AI režie je u nových nastavení vypnutá. Pokud byla uživatelem
dříve explicitně zapnuta a uložena, aplikace jeho volbu respektuje.

Pro XTTS take se nově kontroluje izolovaný hlasitý zvuk na konci po delší
pauze. Podezřelý take je penalizován a Dubber zkusí alternativní seed;
heuristika nedokáže spolehlivě rozlišit každou vokalizaci od záměrné řeči.
Finální zrychlení má nově výchozí limit 1,25× (při dříve uložené hodnotě
se použije zvolený limit). Při nedostatku času se řeč kvůli kvalitě může
překrýt s další replikou; diagnostika na to upozorní. To je vhodné řešit
úpravou české formulace nebo časování, ne automatickým zrychlením 2×.


### Referenční režim přirozeného XTTS hlasu

Po poslechovém testu Beauty Ray byl doplněn přepínač **Přirozený hlas XTTS
(referenční režim bez úprav pauz a tempa)**. Je zapnutý jako výchozí
i při aktualizaci starších nastavení, která tuto volbu dosud neobsahují.
Tento režim použije základní XTTS speed 1,0×, nevkládá původní pauzy
do českých slovních úseků, neupravuje rychlost hotové řeči přes atempo,
nezkracuje vnitřní pauzy a nepřepisuje český scénář při retimingu.
Ponechává kontrolu podezřelého konce a případný alternativní seed.
Pokud replika překročí okno, je to vidět v diagnostice a může se
překrýt s dalším dialogem. Režim je určen pro izolaci artefaktů samotného
XTTS od artefaktů časových transformací, nikoli jako finální řešení
synchronizace. Vypnutí přepínače vrátí původní adaptivní algoritmus.

**Pozor:** Dříve explicitně uložené zapnutí AI režie zůstává zapnuté.
Pro čistý A/B test vypněte zvlášť také **AI režie dabingu po překladu**
a načtěte stejný uložený český scénář, abyste neporovnávali různé texty.
