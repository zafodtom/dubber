# MOSS-TTS Local 4B v1.5 – oddělený experiment

Tato větev zkouší druhý lokální hlasový model, aniž mění stabilní Dubber/XTTS,
uložené hlasové profily, cache nebo současné tři zvukové stopy.

Model: `OpenMOSS-Team/MOSS-TTS-Local-Transformer-v1.5`
(https://huggingface.co/OpenMOSS-Team/MOSS-TTS-Local-Transformer-v1.5)

- Čeština: ano, explicitní language tag `Czech`
- Referenční WAV: volitelný (voice cloning)
- Výstup: 48 kHz stereo WAV
- Režim: CPU float32 / eager attention; Quadro K2200 se nepoužívá
- Váhy modelu: přibližně 9,1 GB ke stažení; RAM výrazně více
- Licence modelu: Apache-2.0 (ověř i případné doplňkové licence závislostí)
- Windows/32 GB RAM: **experiment, nikoli ověřená kompatibilita ani rychlost**
- Před prvním stažením zajisti dostatek volného místa a paměti.

## 1. Instalace

Z kořene repozitáře na Windows spusť:

```powershell
.\setup_moss_experiment.bat
```

Použije Python 3.13 x64, pokud je dostupný; jinak Python 3.12 x64. Vznikne prostředí
`.venv-moss`; nedotýká se `.venv` ani XTTS prostředí.
Pokud MOSS/torchcodec potřebuje FFmpeg, zpřístupni systémový `ffmpeg` v PATH.
Instalace prostředí nestahuje modelové váhy. Model se stáhne až při první syntéze.
MOSS používá `trust_remote_code=True`: spouštěj pouze po ověření důvěryhodného
modelového repozitáře a jeho verze.

## 2. Připrav český scénář

V Dubberu otevři poslední funkční dabing a použij
**Uložit český scénář…** do JSON. Přepis již není potřeba.
Pozor: `*_dubbing_project.json` je jiný formát, pro tento experiment se
používá export s polem `format: dubber-czech-scenario`.

Nejdřív ověř scénář bez modelu:

```powershell
.\.venv-moss\Scripts\python.exe tools\moss_tts_experiment.py --scenario "C:\cesta\evie.json" --dry-run
```

## 3. Zkus první tři repliky

```powershell
.\.venv-moss\Scripts\python.exe tools\moss_tts_experiment.py --scenario "C:\cesta\evie.json" --output "C:\cesta\moss_porovnani"
```

Tím se model stáhne/načte a vzniknou samostatné WAV a `comparison.json`.
Nenahrazuje se audio v původním MP4. Model se načte jednou pro celou dávku.

Pouze jedna konkrétní replika (ID z exportu):

```powershell
.\.venv-moss\Scripts\python.exe tools\moss_tts_experiment.py --scenario "C:\cesta\evie.json" --ids 003 --count 1
```

Vlastní hlas z referenčního WAV (volitelné):

```powershell
.\.venv-moss\Scripts\python.exe tools\moss_tts_experiment.py --scenario "C:\cesta\evie.json" --ids 003 --count 1 --reference "C:\cesta\Beauty_Ray.wav"
```

Bez `--reference` vzniká přímý hlas MOSS, nikoli hlas Coqui Ana Florence.

## 4. Časování

Výchozí režim upřednostňuje přirozenost; délku řeči **nevynucuje**.
Ve `comparison.json` jsou u každé repliky cílová/skutečná délka a doba
generování. Alternativní test s přesným počtem audio tokenů:

```powershell
.\.venv-moss\Scripts\python.exe tools\moss_tts_experiment.py --scenario "C:\cesta\evie.json" --ids 003 --count 1 --duration-control
```

Tento přepínač mění obsah generování přímo v modelu (12,5 tokenu za sekundu);
není to dodatečné zrychlování WAV. Je pouze pro pozdější A/B test.

## 5. Bezpečnost / omezení

- Na 32 GB RAM může dojít k nedostatku paměti; testuj zpočátku jedinou repliku.
- Výkon na Xeonu E5-2680 v4 dosud nebyl změřen.
- `Ctrl+C` generování přeruší; již hotové WAV a průběžný report zůstanou.
- Nic se nezapisuje do původního projektu, cache ani stabilního profilu XTTS.
- Kód ani závislosti zatím nebyly ověřeny skutečnou inferencí na Windows.
- Systémový FFmpeg může být požadován pro čtení referenčních audio souborů.

Oficiální zdroj API:
https://github.com/OpenMOSS/MOSS-TTS/blob/main/moss_tts_local_v1.5/README.md
