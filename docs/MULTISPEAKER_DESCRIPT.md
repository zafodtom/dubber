# Vícehlasý dabing z Descriptu

## Formát podkladů

Preferovaný vstup: **Descript EN VTT (Show speakers)**. EN SRT je podporované jako záloha.
Soubor TXT [TRANSCRIPT] slouží pouze jako kontext pro překlad, ne jako zdroj přesného časování.

Na skutečně dodaném vzorku `Z - son to daughter tg`:
- 275 časovaných bloků EN VTT.
- Role `mom` a `daughter`, každá s 60 explicitními značkami.
- 155 VTT bloků neobsahuje explicitní značku, proto dědí posledního mluvčího.
- Některé značky/přechody v Descriptu nejsou spolehlivé, například replika `Hey, Mom.` není explicitně označená a může být připisována předchozímu hlasu.

## Práce v Dubberu

1. Vstupy / průvodce: zvol projekt s anglickým `.en.vtt` a volitelným `[TRANSCRIPT].txt`.
2. Připrav český scénář. Dubber odstraní `mom:`, `daughter:` z textu pro syntézu, ale uloží roli do `speaker` každého segmentu.
3. Ve scénáři zkontroluj sloupec **Mluvčí**. Lze jej opravit v jednotlivých řádcích; každý hlasový přechod musí odpovídat skutečnému videu.
4. Klikni **Přiřadit hlasy mluvčím…** a pro `mom`, `daughter` vyber již uložené referenční profily WAV. Pokud profil chybí, vytvoř jej z vhodného čistého úryvku hlasu dřívějším nástrojem v Dubberu; pro samotný import mluvčích není potřeba vytvářet nové profily.
5. Ručně můžeš změnit hlasový profil i na jednotlivé replice. Nastavení se ukládá do scénáře a mění cache klíč příslušného generování.
6. Potvrď překlad před exportem Kaggle. Export seskupuje soubory referenčních hlasů a každému segmentu předává jeho `voice_id`, takže jeden cloudový job může obsahovat více mluvčích.
7. Nově vzniklé video zkontroluj. Nesprávné označení mluvčího oprav přímo ve scénáři, nové hlasy vygeneruj jen pro dotčené segmenty.

### Technické podrobnosti a omezení

- `speaker` je identifikátor role z Descriptu; `voice_profile` je jméno vybraného TTS profilu. Nejde o totéž.
- Při změně role samotné se neprovádí syntéza jiným hlasem, pokud se nezmění i vybraný `voice_profile`.
- Není automatické rozeznávání hlasu z audio stopy. Správnost rolí pochází z Descriptu a uživatelské kontroly.
- Funkční RC3/RC4 notebook není nutné kvůli více hlasům přepisovat, protože cloudový job už má více referenčních hlasů.
- MOSS-TTS už dostává `language="Czech"` lokálně i v Kaggle. Pro slova s anglickou výslovností bude vhodná samostatná výslovnostní vrstva.
