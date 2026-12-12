# Kontrola a opravy již nadabovaného videa

## Běžný pracovní postup

1. **Průvodce** (první karta): vyber projektovou složku s `Input/` a `Output/`. Dubber načte uložený scénář, vybraný hlas, případné hotové MP4 a poznámky.
2. **Český scénář**: zkontroluj přeložené věty a potvrď je před prvním exportem do Kaggle.
3. **Průběh** je stále dostupný; technické operace a fronta jsou jen v Pokročilém nastavení.
4. **Kontrola videa**: video lze přehrávat, vybírat repliku a upravit její české znění přímo pod přehrávačem (při psaní se přehrávání pozastaví). Poznámky k výslovnosti, přednesu a dalším chybám se automaticky ukládají do `Output/<nazev_video>_review.json`.
5. **Připravit opravy označených replik**: u chyb výslovnosti, hlasu a zvukových artefaktů se pro dotčené repliky změní seed, čímž se vynutí nová syntéza. Úpravy textů jsou již zaznamenané přímo ve scénáři. Poznámky k časování a hlasitosti samy o sobě automatické přegenerování nespouštějí.
6. V **Průvodci** potvrď opravený text. **Kaggle export** využívá cache, takže se nové požadavky připraví pouze pro chybějící nebo změněné hlasy. Není potřeba znovu překládat celou stopu.
7. Importuj výsledek Kaggle. Pokud jsou hlasy již v cache, je dostupná volba **Sestavit z již dostupných hlasů (cache)**. Po sestavení se hotové MP4 znovu načte do kontroly.
8. Před publikováním nového hotového videa uloží Dubber jeho předchozí verzi i související titulky do `Output/history/<čas-unikátní-id>/`.

## Ukládání a obnovení

- `Output/guided_project.json`: scénář a poslední schválený/exportovaný/renderovaný otisk.
- `Output/corrected_scenario.json`: záložní editovaný scénář pro starší projekty bez checkpointu.
- `Output/*_review.json`: připomínky spárované s konkrétním finálním videem a ID replik.
- `Output/dub_job.dubjob`: Kaggle zakázka z posledního exportu (při opravě se znovu vytvoří).
- `Output/history/`: archiv předchozích zveřejněných výsledků.

Starší `*_review.json` vedle MP4 se nadále načítají, nové uložení převede jejich obsah do `Output`. Starší scénář bez checkpointu lze upravovat; pro bezpečné obnovení cloudové zakázky musí být dostupné původní vstupy a platný hlasový profil.

## Omezení

Čistě hlasové poznámky (chybná výslovnost, intonace nebo artefakt) lze regenerovat novým seedem. Samotné poznámky k hlasitosti nebo časování zatím neprovádějí automatickou úpravu konkrétních WAV. Vyžadují ruční posouzení nebo příslušnou existující funkci pokročilého režimu. Při opravách se nikdy nesmí krátit řeč ořezáním. Uživatel může ponechat původní hotovou verzi z archivu.
