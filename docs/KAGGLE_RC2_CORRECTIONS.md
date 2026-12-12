# Kaggle RC2 – oprava označených replik s individuálním seedem

## Proč vznikl RC2

Starý Kaggle RC1 generuje společným seedem a neumožňuje opravu pouze výslovnosti u stejného textu. Při označení chyby výslovnosti/intonace/artefaktu proto Dubber nově vytvoří zakázku **RC2**, ve které má každá znovu požadovaná replika vlastní `seed` (1234 + `seed_variant`).

**RC2 není kompatibilní se starým Kaggle RC1 notebookem.** Původní notebook používej pouze pro zakázky `schema_version: 1`. Nové exporty RC2 (`schema_version: 2`) se musejí zpracovat runnerem `notebooks/kaggle_rc2_runner.py`. RC1 výsledky pro RC2 zakázky Dubber bezpečně odmítne.

## První zprovoznění RC2 na Kaggle

1. Na Kaggle zapni akcelerátor **GPU**, vytvoř pracovní notebook a nainstaluj kompatibilní balíčky (PyTorch, Transformers a závislosti OpenMOSS, SoundFile, sentencepiece). Vyžaduje se dostupnost Hugging Face modelu `OpenMOSS-Team/MOSS-TTS-Local-Transformer-v1.5`.
2. Přenes do `/kaggle/working/` **oba** repozitářové soubory `notebooks/kaggle_interchange.py` a `notebooks/kaggle_rc2_runner.py`.
3. Nahraj soubor `Output/dub_job.dubjob` jako Kaggle dataset; ověř, že v `manifest.json` má `schema_version: 2`.
4. Spusť runner (uprav pouze skutečnou cestu k datasetu):

   ```python
   %run /kaggle/working/kaggle_rc2_runner.py --job "/kaggle/input/TVUJ_DATASET/dub_job.dubjob" --output "/kaggle/working/dub_result.zip" --device cuda
   ```

5. Stáhni `dub_result.zip` a v Dubberu zvol **Načíst výsledek Kaggle**. Dubber ověří hash vstupní zakázky, ID výsledku, model/codec revize, schema RC2, každé použité seed ID a WAV. Uzná jen platné výsledky odpovídající aktuálnímu scénáři.
6. Dokonči video z cache; nezměněné repliky se nepřegenerují.

## Bezpečnost a kompatibilita

- Seed se mění pouze u chyb vyžadujících nový přednes; změna českého textu se už sama promítá do cache klíče.
- RC1 zůstává standardním formátem pro nové běžné zakázky bez individuálního seedu.
- Import RC2 se **nesnaží** interpretovat RC1 výsledek jako úspěšnou opravu.
- Použití nového seedu je předpokladem nové syntézy, nikoli zárukou správné výslovnosti. Výsledek přehraj a vyhodnoť.
- Vývojový RC2 runner musí být vyzkoušen na skutečném Kaggle GPU: jeho provoz závisí na aktuálním modelu, verzích knihoven a dostupné VRAM.
- Původní scénář, poznámky i render zůstávají uložené v projektu.

## Návrat k RC1

Běžné zakázky bez `seed_variant` se stále exportují jako schema 1. Pokud aktuální Kaggle prostředí není připravené pro RC2, nepokoušej se do něj odeslat RC2 soubor. Dočasnou alternativou pro označené hlasové chyby je lokální regenerace MOSS, která individuální seed podporuje.
