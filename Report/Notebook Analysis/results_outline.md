### Il piano in 4 fasi

La buona notizia è che **non serve caricarmi i notebook completi**: nello Step 11 il codice di RoBERTa esporta già tabelle CSV minuscole e pulite. Il limite di contesto si risolve lavorando *un modello alla volta* sui soli CSV riepilogativi.

#### Fase 1 — Raccolta compatta dei dati (un modello per turno)

Se anche gli altri 3 notebook usano la stessa cella di export (Step 11), per ciascun modello bastano questi file dalla cartella `Artifacts/<Modello>/` (in totale qualche decina di KB a modello):

* **Tabelle di sintesi (`tables/`):** `table1_baseline.csv`, `table1_target_layers.csv`, `table2a_cav_selectivity_length.csv`, `table2b_lexical_controls_by_class.csv`, `table3_minimal_pairs_main6.csv` (o `all18`), `table4a_sae_diagnostics.csv`, `table4b_sae_alignment_clamping.csv`, `table5a_pareto_heldout_steering.csv`, `table5b_dose_response_summary.csv`, `table6_encoding_leverage_erasure.csv`.
* **Quattro CSV in `raw/` che *non* entrano in `table1`–`table6`:** `raw_tcav.csv` (indispensabile per `tcav_frac>0` e `p_value_fdr`), `raw_sae_causal.csv` (perché `table4b` tiene solo le colonne di *clamping* e scarta quelle di *zeroing* vs 5 latenti casuali), `raw_layer_probing.csv` e `raw_dose_response.csv` (utili solo se poi decidiamo di plottare curve cross-modello su tutti i layer o tutte le dosi `α`).
* **Esempi qualitativi (`qualitative/`):** `qual2_steering_stratified_examples.csv` (e, se vuoi estrarne un esempio per il testo, `qual1` o 2–3 righe riassunte di `qual3`).
* **3 righe di metadati in chat** per ciascun run (perché non stanno tutte nei CSV): checkpoint esatto del modello, `SAE_CONFIG` se diverso da RoBERTa base, e nota su `label_cleanup` / iperparametri di fine-tuning.



*(Se invece un notebook ha uno Step 11 diverso o mancante, ti basta incollare gli output testuali di stampa delle tabelle principali di quel notebook — ma sempre uno per turno.)*

#### Fase 2 — Analisi singola: 4 file `.md` + 1 sintesi cross-modello

La tua idea di produrre `.md` rapidi e comparabili è la scelta migliore. Per ogni modello che mi passi, genero un file **`notes_<modello>.md`** (massimo ~1 pagina, schema **identico** per tutti e 4):

1. **Metadati e baseline:** checkpoint, layer target (`l/L`), `SAE_CONFIG`, Accuracy e Macro-F1 (overall, R1, R2).
2. **Encoding e controlli (Step 2–4):** ROC-AUC e selectivity, TCAV significativi dopo FDR, tenuta del control lessicale neutro e del length-matched (`cav_cos`, calo AUC/TCAV).
3. **Minimal pairs (Step 5):** quante coppie su 18 vanno nella direzione attesa e dove il modello fallisce.
4. **Steering e dose-response (Step 6, 7, 9):** `chosen_alpha` (e quanti fallback `non_positive_delta_fallback`), `flip_lift` e `KL` su test, picco `max_flip_lift`, efficienza `eff_ratio_peak` e monotonicità Spearman (`ρ`), confronto `CAV` vs `SAE_dec` vs `SAE_latent` vs `matched_latent_ctrl`.
5. **SAE e ablazione/erasure (Step 8, 10):** fedeltà (`NMSE`, `L0`, `dead%`, `KL`), `cos_to_cav`, clamping/zeroing, `flip_lift_vs_null` e stratificazione `c=1` vs `c=0` per CAV, `SAE_latent_zero` e `SAE_wdec_rank1`.
6. **Opinione sintetica (3 bullet):** cosa regge solidamente, dove c'è un segnale debole o ambiguo, qual è la sorpresa/anomalia principale di quel run.

Fatti i 4 `.md`, chiudiamo la fase con **`notes_cross_model.md`**: una tabella comparativa grezza (fuori dal report) con i trend comuni e le divergenze tra **RoBERTa vs DistilBERT** e **base vs fine-tuned**. Solo *dopo* questo passaggio congeliamo tabelle e grafici del report.

#### Fase 3 — Selezione dura: max 3 tabelle + 3 grafici cross-modello (proposta provvisoria)

Hai ragione: riciclare i grafici dei singoli notebook non sta nello spazio e obbligherebbe il lettore a saltare tra 4 versioni diverse. Conviene costruire **asset nuovi cross-modello** generati da **un unico script Python** (`build_report_assets.py`) che legge i 4 `Artifacts/` e sputa fuori direttamente PDF vettoriali coerenti con Typst e tabelle pronte (zero errori di trascrizione manuale).

Come **ipotesi di partenza** (da confermare o correggere dopo la Fase 2, in base a dove sono davvero i segnali più forti):

| Tipo | Contenuto cross-modello | Cosa mostra in un colpo d'occhio |
| --- | --- | --- |
| **Tabella 1** | *Setup, task baseline & robustezza encoding* (4 righe modello, Step 1–2–4) | Accuracy/Macro-F1 (overall, R1, R2), layer scelti, range/media `CAV AUC`, `cav_cos` / calo AUC con length-matched, sintesi controllo neutro |
| **Tabella 2** | *Core comparison: Encoding vs. TCAV vs. Steering vs. Erasure* (Step 2, 3, 7, 9, 10) | Matrice compatta `(modello, concetto)` sul layer chiave (o media/max sui 3 layer): `CAV AUC`, `TCAV (FDR)`, `Δflip` steering, `max_flip_lift` / `ρ` Spearman, erasure `Δflip` vs null (CAV e SAE) |
| **Tabella 3** | *Opzione A:* diagnostica/allineamento SAE (Step 8) — *Opzione B:* 3–4 esempi qualitativi (minimal pair + caso resistente + high-KL flip + token SAE) | Da decidere dopo la Fase 2: se i numeri SAE si leggono meglio nel grafico, Tabella 3 va agli *explanation examples* chiesti dal template

 |
| **Figura 1** | *Hero Heatmap 4 modelli* (estensione compatta della `fig4_hero`)

 | 4 colonne (RoBERTa base/FT, DistilBERT base/FT) × 3 metriche (`CAV AUC`, `Steering Δflip vs rand`, `Erasure Δflip vs null`) su profondità `Early / Mid / Final` |
| **Figura 2** | *Dose-response & trade-off costo distribuzionale* (Step 9) | 1 pannello per modello (es. `flip_lift` lungo `α` o vs `KL_div`) sul concetto/layer più informativo, confrontando `CAV add`, `SAE dec_add`, `SAE latent_add` e `matched_latent_ctrl` |
| **Figura 3** | *Dissociazione Encoding vs. Uso* (scatter) **oppure** *Confronto Erasure* (`fig7` compatta cross-modello)

 | Tutti i punti `(modello, layer, concetto)` su `x = CAV ROC-AUC` vs `y = lift causale` (steering o erasure), **oppure** forest plot CAV vs `SAE_latent_zero` vs `SAE_wdec_rank1` con bande `±1 std` del controllo nullo |

**Cosa tagliamo fuori dal corpo principale** (da menzionare in una riga o eventualmente in appendice, se consentita): matrici di confusione R1/R2, PCA 2D, curve di training SAE, istogrammi delle derivate direzionali, tutte le 36 sottopagine di curve Pareto/dose-response complete, `table2b` estesa per singola classe e tutte le 18 minimal pairs per esteso.

#### Fase 4 — Struttura narrativa di `Results and Analysis`

Il template separa nettamente **fatti** e **interpretazione**, così non ti ripeti:

* **`== Presentation of the Results with the Implemented Solution`** (ordine dal più descrittivo al più causale)
1. *Task baseline e robustezza dell'encoding:* Tabella 1 (performance, layer target, controlli lessicali/lunghezza).
2. *Sensibilità del gradiente e minimal pairs:* 1 paragrafo sintetico su TCAV (esiti FDR) e coerenza con i 18 minimal pairs.
3. *Steering additivo e dose-response:* Figura 2 + colonne steering/Spearman di Tabella 2 (confronto diretto contro random e `matched_latent_ctrl`, inclusi eventuali fallback di Pareto).
4. *SAE, erasure e casi qualitativi:* Figura 1 (visione globale), Figura 3 e Tabella 3, chiusi da 2–3 esempi testuali concreti (un caso resistente `c=1` senza flip, un flip ad alto KL, un latente SAE lessicale/strutturale).


* **`== Analysis of the Results`** (risposta alle RQ, senza rileggere i numeri riga per riga)
1. *Use vs. merely encode:* sintesi della dissociazione tra separabilità lineare alta e leva/necessità causale limitata o localizzata.
2. *Ruolo della capacità del modello e del fine-tuning:* cosa cambia passando da DistilBERT a RoBERTa e da base a FT (e perché una maggiore accuracy non produce automaticamente steering più pulito).
3. *CAV densi vs. SAE sparsi e qualità delle spiegazioni:* compromesso tra fedeltà, sparsità, interpretabilità e vulnerabilità a shortcut lessicali/strutturali; valore dei controlli nulli/matched nel ridimensionare segnali apparenti.
4. *Punti di forza e limiti emersi dai risultati* (da tenere brevi e mirati agli esiti, lasciando i limiti metodologici generali — es. regex, approssimazione rank-1 di INLP/LEACE, griglia discreta di `α` — alla sezione finale `= Limitations` del template per non duplicarli).
