# MOSS-TTS v Dubberu (experiment)

Zvolte v nastavení **Hlasový engine → MOSS-TTS 4B (experiment, CPU)**.
Výchozí volba zůstává XTTS-v2.

## Instalace

V kořeni repozitáře spusťte `setup_moss_experiment.bat`. Instalátor
vytvoří oddělené prostředí `.venv-moss` a nemění XTTS. Model se stáhne při
prvním skutečném generování. Jde o přibližně 9 GB vah a první spuštění
potřebuje dostatek volné RAM; na Xeonu může 8 s repliky vznikat přes 2 minuty.

V režimu MOSS načítá Dubber model jednou na celou dávku. Generované WAV jsou
součástí standardní finální stopy a používají ochranu proti kolizím sousedních
replik. Při přerušení se proces ukončí a hotové repliky zůstanou v cache.

## Hlasové profily

- **Vlastní hlas XTTS s referenčním WAV**: MOSS použije stejný soubor jako
  podklad pro klonování hlasu. Parametry XTTS (temperature, speed, top-k
  apod.) se do MOSS nepřenášejí. Výsledný hlas nemusí být identický.
- **Vestavěné Coqui hlasy** (např. Ana Florence): jde o interní XTTS hlasy
  bez přístupného referenčního WAV. MOSS použije svůj výchozí hlas a zobrazí
  upozornění v logu.

Pro nejlepší srovnání zvolte v obou enginech tentýž vlastní profil s WAV.
MOSS používá český text beze změny; nemění interně rychlost XTTS ani rytmus
pauz. Drobné kolize při finálním skládání řeší společný overlap guard
(max. 8 % dodatečného tempa).

Cache má oddělené klíče pro XTTS a MOSS; stejně tak mají MOSS výstupy
v názvu `MOSS_` a neměly by přepsat XTTS výstupy.

## Omezení

Experiment je určen pro spuštění ze zdrojového adresáře na Windows s
lokálním prostředím `.venv-moss`, nikoli pro samostatně zabalený EXE.
PyTorch, Transformers a MOSS model běží v samostatném procesu pouze na CPU.
Nejdříve proveďte **Test hlasu**, potom krátký dabing (1–3 repliky).
