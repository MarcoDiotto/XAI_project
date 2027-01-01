# Notes — Cross-Model Synthesis (`RoBERTa` vs `DistilBERT`, `Base` vs `Fine-Tuned`)

> **Scopo del file (Fase 2 → Fase 3):** tabella comparativa grezza (fuori dal report) costruita dai 4 `notes_<modello>.md` già verificati sui 17 CSV dello Step 11. Serve a **congelare definitivamente** le 3 tabelle e le 3 figure cross-modello della Fase 3 (`build_report_assets.py`) e ad allineare la narrativa di `Results and Analysis` (Fase 4).

---

## 1. Setup, task baseline e robustezza dell'encoding (Step 1–2–4)

### 1.1 Architettura, `SAE_CONFIG` e performance sul task (`table1_baseline.csv`, `table1_concept_prevalence.csv`)

- **Dataset condiviso (da correggere in Methodology):** esattamente **102,193 frasi totali** (`train_all` 93,553 + `val_all` 4,320 + `test_all` 4,320) per tutti e 4 i run, non ~121,000. `eval_df` = **600 frasi** dal test set (`SEED=42`; prevalenza: `has_negation` 119 / 19.83%, `has_contrast` 69 / 11.50%, `has_strong_polarity` 41 / 6.83%).
- **Griglie identiche:** `ALPHA_GRID = [-4, -2, -1, 1, 2, 4]` (`PARETO_Q = 0.90`), `DOSE_GRID = [-4, -2, -1, -0.5, 0.5, 1, 2, 4]`.

| Modello | Layer (target) | `SAE_CONFIG` (`d_hidden`, `l1`, `tok`) | `test_overall` Acc (F1) | `test_R1` Acc (F1) | `test_R2` Acc (F1) | Gap `R1 − R2` Acc (F1) | Probing picco (media) |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| **DistilBERT Base** | 6 (`L02, L04, L05, L06`) | `3072`, `3e-4`, `24k`, `8 ep` | 0.4387 (0.3916) | 0.4344 (0.3836) | 0.4597 (0.4296) | **−0.0253** (−0.0460) | `L06` (**0.7737**) |
| **DistilBERT-FT** | 6 (`L02, L04, L05, L06`) | `3072`, `3e-4`, `24k`, `8 ep` | **0.6866** (0.6800) | 0.6989 (0.6911) | 0.6250 (0.6234) | **+0.0739** (+0.0677) | `L06` (**0.8456**) |
| **RoBERTa Base** | 12 (`L03, L07, L12`) | `6144`, `5e-4`, `100k`, `20 ep` | 0.6516 (0.6495) | 0.6611 (0.6594) | 0.6042 (0.6030) | +0.0569 (+0.0564) | `L10` (**0.8667**) |
| **RoBERTa-FT** | 12 (`L03, L07, L12`) | `6144`, `5e-4`, `100k`, `20 ep` | **0.7766** (0.7744) | 0.7975 (0.7947) | 0.6722 (0.6705) | **+0.1253** (+0.1242) | `L10` (**0.8998**) |

- **Pattern cross-modello netto:** il fine-tuning su DynaSent alza fortemente l'accuracy (`DistilBERT`: **+0.2479**, `RoBERTa`: **+0.1250**), ma **amplifica il divario `R1 − R2`** perché guadagna molto più sul Round 1 standard che sul Round 2 avversariale (in DistilBERT Base si partiva addirittura da `R2 > R1` a causa della bassa accuracy vicina al caso su R1 e dell'abbondanza di `has_strong_polarity` in R2: 3.26× nel test).

### 1.2 Separabilità lineare, controlli lessicali e length-matched (`table2a`, `table2b`, `raw_tcav`)

| Modello | Range `CAV ROC-AUC` | Media `AUC` (Early → Mid → Final) | Range `cav_cos` (Early → Final) | `TCAV` sig. (FDR `q<0.05`) | Rapporto `|deriv|` max/final | `lex_ctrl` sig. (paired) | `std vs lm` `|Δ| ≥ 0.30` |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| **DistilBERT Base** | 0.8997–0.9930 | `0.952 → 0.954 → 0.946` | `0.621 → 0.581` (`min 0.506` L05) | **29/36** (80.6%) | `L02/L05 = 7.62×` (`L02/L06 = 5.00×`) | 34/36 | 5 righe |
| **DistilBERT-FT** | 0.8913–0.9921 | `0.961 → 0.962 → 0.941` | `0.660 → 0.546` (`min 0.515` L05) | **32/36** (88.9%) | `L02/L06 = 13.07×` | 33/36 | **7 righe** |
| **RoBERTa Base** | 0.9008–0.9946 | `0.968 → 0.962 → 0.935` | `0.681 → 0.448` (`min 0.412` L12) | **25/27** (92.6%) | `L07/L12 = 11.5×` | 24/27 | **6 righe** (5 a `L12`) |
| **RoBERTa-FT** | **0.8114**–0.9936 | `0.969 → 0.947 →` **0.867** | `0.667 →` **0.313** (`min 0.291` L12) | **21/27** (77.8%) | `L07/L12 = 4.21×` | 26/27 | 3 righe (tutte `contrast`) |

- **Invariante 1 (decodabilità vs geometria):** ovunque la decodabilità lineare resta robusta al length-matching (`|ΔAUC| ≤ 0.043`), ma la direzione geometrica `cav_cos` **ruota progressivamente con la profondità**. In RoBERTa-FT a `L12` la rotazione è massima (`cav_cos = 0.291–0.349`) e anche la decodabilità di `has_contrast` scende a `0.8114`.
- **Invariante 2 (fragilità dei TCAV nei layer finali):** in **tutti e 4 i modelli** la magnitudo del gradiente `|mean_deriv|` crolla nei layer finali (`4.2×–13.1×`), facendo esplodere `rnd_std` e causando collassi binari `0.0000 / 1.0000` e ribaltamenti netti nel controllo length-matched (`|Δ| ≥ 0.30`).
- **Invariante 3 (filler lessicali neutri):** i CAV costruiti su parole neutre raggiungono ovunque AUC altissime (`0.77–0.98`), dimostrando un forte effetto di distribuzione lessicale di sfondo (soprattutto verso la classe `neutral`).

---

## 2. Minimal pairs manuali (Step 5, `table3_minimal_pairs_all18.csv`)

| Modello | Totale flip | `has_negation` | `has_strong_polarity` | `has_contrast` | Mean max `|Δlogit|` neg (rem / add) | Nota qualitativa cross-modello |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **DistilBERT Base** | 6/18 | 5/6 | 1/6 | **0/6** | 2.131 / 1.081 | Aggiunta negazione e contrasto spingono **sempre verso `neutral`** (`d_neu > 0`) |
| **DistilBERT-FT** | 7/18 | 5/6 | 2/6 | **0/6** | 2.908 / 2.542 | Firma semantica corretta (`neg` add → `d_neg > 0`, `strong_pol` add → `d_neu < 0`) |
| **RoBERTa Base** | 7/18 | 4/6 | 3/6 | **0/6** | 3.234 / 3.376 | `neg` forte su `neg↔pos`; `strong_pol` sopprime `neutral` |
| **RoBERTa-FT** | 6/18 | 5/6 | 1/6 | **0/6** | **4.616 / 4.711** | Sensibilità lessicale alla negazione massimizzata (`L1 ≈ 9.7`), ma `strong_pol` meno reattiva ai flip |

- **Dato schiacciante:** **`has_contrast` fa `0/6` flip in tutti e 4 i modelli (`0/24` complessivi)**, nonostante `ROC-AUC = 0.81–0.97`! Al contrario `has_negation` totalizza **19/24 flip (79%)** e guadagna reattività sui logit con il fine-tuning sia in DistilBERT che in RoBERTa.

---

## 3. Steering additivo, Pareto e dose-response (Step 6, 7, 9)

### 3.1 Held-out Pareto (`table5a_pareto_heldout_steering.csv`)

| Modello | Celle (`pareto_q_ok`) | Fallback | `|α|=4.0` scelti | `flip_lift > 0` | **`flip_lift > 2σ`** | Top `flip_lift` (`z`) | Layer inerti (`KL ≤ 0.0005`) |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| **DistilBERT Base** | 18/24 | 6/24 (`strong_pol` L04–L06) | 12/24 | 11/24 | **5/24** | `L02 neg +4`: **+0.1578** (`+8.67`) | `L05`, `L06` |
| **DistilBERT-FT** | 20/24 | 4/24 (L05–L06) | **17/24** | 15/24 | **6/24** | `L02 strong_pol +4`: **+0.1491** (`+7.61`) | `L05`, `L06` |
| **RoBERTa Base** | 12/18 | 6/18 (L07–L12) | 8/18 | 11/18 | **5/18** | `L07 strong_pol +4`: **+0.1961** (`+3.49`) | `L12` |
| **RoBERTa-FT** | 15/18 | 3/18 (L03, L12) | 8/18 | 10/18 | **1/18** | `L03 neg +4`: **+0.0832** (`+4.27`) | `L12` |

- **Il fine-tuning riduce drasticamente la sterzabilità lineare CAV in RoBERTa** (`5/18 → 1/18` oltre `2σ`), mentre in DistilBERT la sposta da `negation` (`L02`) a `strong_polarity` (`L02`, asse simmetrico *estremi vs `neutral`*) lasciando completamente inerti `L05–L06` e `has_contrast`.

### 3.2 Confronto metodi Dose-Response (`table5b_dose_response_summary.csv`, media `max_flip_lift`)

| Modello | `sae_dec_add` | `cav_add` | `sae_latent_add` | `matched_latent_ctrl` | Off-target in `qual2` (`high_kl_flip_max`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **DistilBERT Base** (12 celle) | **+0.1114** | +0.0235 | +0.0204 | +0.0070 *(−0.0012 senza `2238`)* | **9/12** (`has_concept=0`) |
| **DistilBERT-FT** (12 celle) | **+0.0476** | +0.0309 | +0.0188 | +0.0018 | **10/12** (`has_concept=0`) |
| **RoBERTa Base** (9 celle) | **+0.0857** | +0.0529 | −0.0016 | −0.0081 | **8/9** (`has_concept=0`) |
| **RoBERTa-FT** (9 celle) | **+0.0882** | +0.0160 | +0.0126 | −0.0013 | **8/9** (`has_concept=0`) |

- **Invariante 4 (`sae_dec_add` > `cav_add` >> `sae_latent_add`):** in **tutti e 4 i modelli** l'aggiunta della colonna `W_dec` del SAE su tutti i token è la più efficace (media `+0.048` a `+0.111`), soprattutto nei layer medi/finali dove `cav_add` muore. Tuttavia **`sae_latent_add`** (attivo solo sui token dove il latente spara) produce effetti minimi tranne quando il latente è quasi sempre attivo (`firing ≈ 85–100%`).
- **Invariante 5 (danno collaterale dello steering globale):** sommando tutti i 4 modelli, **35/42 (83.3%)** dei `high_kl_flip_max` in `qual2` avvengono su frasi **senza il concetto target (`has_concept = 0`)**.
- **Invariante 6 (controlli random nei layer finali SAE):** nei layer finali di DistilBERT emergono **outlier random che battono i latenti target**: `DistilBERT Base L06 has_contrast` (random `2238` **`+0.0971`** vs target `2071` `+0.0821`); `DistilBERT-FT L06 has_negation` (random `2808` **`+0.0140`** vs target `211` `+0.0040`).

---

## 4. Diagnostica SAE e Ablazione/Erasure (Step 8, 10)

### 4.1 Qualità SAE (`table4a_sae_diagnostics.csv`, `table4b`, `raw_sae_causal.csv`)

| Modello | `NMSE` range | `cos_sim` range | `L0` (% su `d_hidden`) | `dead_frac` max | `pred_agree` range | `cos_to_cav` max (Early → Final) | `firing_freq` max |
| --- | --- | --- | --- | ---: | --- | --- | ---: |
| **DistilBERT Base** | 0.045–0.138 | 0.924–0.978 | `2.46–11.79%` | **41.54%** (`L06`) | 0.938–0.978 | `0.490 → 0.343` *(min `0.002`)* | **100.0%** (`L05`) |
| **DistilBERT-FT** | 0.083–**0.252** | **0.871**–0.958 | `4.37–11.85%` | 10.77% (`L06`) | 0.903–0.980 | `0.323 → 0.168` *(min `0.007`)* | **100.0%** (`L04, L05`) |
| **RoBERTa Base** | **0.051–0.062** | **0.970–0.975** | **`2.29–2.80%`** | 5.00% (`L07`) | 0.903–0.975 | **`0.633`** `→ 0.095` *(min `0.024`)* | 91.0% (`L07`) |
| **RoBERTa-FT** | 0.048–0.089 | 0.956–0.976 | `2.59–3.57%` | **1.84%** (`L07`) | **0.927–0.985** | `0.638 → 0.136` *(min `0.032`)* | **99.7%** (`L12`) |

- **Architettura & scala SAE contano enormemente:** i SAE di RoBERTa (`exp=8`, `100k` tok, `20 ep`) sono ~3–4× più sparsi, stabili e fedeli di quelli di DistilBERT (`exp=4`, `24k` tok, `8 ep`), che soffrono di early-stop precoce (`L04` `ep 1/5` in FT, `L06` `ep 2/6` in Base) e collasso di latenti morti (`41.5%` in Base `L06`).
- **Ma tutti e 4 i modelli condividono un limite strutturale chiave:** molti latenti "concept-aligned" hanno **`firing_freq` tra `80%` e `100%`** — sono feature dense di sfondo/polarità più che rilevatori sparsi monosemantici.

### 4.2 Ablazione / Erasure e specificità `c=1` vs `c=0` (`table6_encoding_leverage_erasure.csv`)

- **Regola aurea:** ignorare **sempre** la colonna `summary_label` per le righe `SAE_wdec_rank1` (bug *hardcoded* `"rank-1 parity vs rand"` presente in **tutti e 4 i notebook** nonostante effetti fino a **`z = +144.31`** in RoBERTa-FT `L12 has_negation` e **`z = +97.67`** in DistilBERT Base `L06 has_strong_polarity`). Usare sempre i numeri grezzi (`flip_lift_vs_null`, `null_flip_std`, `c1`, `c0`).
- **`CAV` rank-1 (necessità limitata ai layer precoci):** l'unico caso coerente di necessità selettiva attraversa tutti e 4 i modelli ed è **`has_negation` al primo layer target** (`L02`/`L03`):
  - `DistilBERT Base L02`: `c1=0.2353` vs `c0=0.0374` (**6.29×**), `lift=+0.0706`
  - `DistilBERT-FT L02`: `c1=0.0924` vs `c0=0.0229` (**4.03×**), `lift=+0.0310`
  - `RoBERTa Base L03`: `c1=0.1092` vs `c0=0.0166` (**6.58×**), `lift=+0.0234`
  - `RoBERTa-FT L03`: `c1=0.0672` vs `c0=0.0083` (**8.10×**), `lift=+0.0118`
- **`SAE_latent_zero` (intervento più chirurgico nei layer precoci/medi):**
  - `RoBERTa-FT L03 has_negation` (`2707`): `c1=0.0924` vs **`c0=0.0000`** (**`∞×`**)
  - `RoBERTa Base L03 has_negation` (`4526`): `c1=0.0840` vs `c0=0.0042` (**20.0×**)
  - `RoBERTa-FT L07 has_negation` (`5754`): `c1=0.1092` vs `c0=0.0062` (**17.6×**)
  - `DistilBERT Base L02 has_negation` (`697`): `c1=0.0840` vs `c0=0.0062` (**13.6×**)
  - `DistilBERT Base L04 has_negation` (`899`): `c1=0.3866` vs `c0=0.0499` (**7.75×**, `lift=+0.1142`, `z=+40.8`)
  - *Contro-esempi di falsa necessità:* `RoBERTa-FT L12` `3089` (`firing=99.7%`, `c1/c0` solo **1.92×**, `Δacc=−0.093`) e `DistilBERT-FT L04` `913` (`c1=0.0000` vs `c0=0.0394`, **0.00×**!).
- **`SAE_wdec_rank1` (entanglement severo):** proiettare via la colonna del decoder causa perdite di accuracy fino a **`−0.133`** (`RoBERTa-FT L12 neg`) e flip su `c=0` fino al **`36.8%`** (`RoBERTa Base L07 neg`).
- **Paradosso estremo su `has_strong_polarity`:** in `DistilBERT Base` (`12/12` righe `table6`) **`ablation_flip_c1 = 0.0000`** anche quando `SAE_wdec_rank1` ribalta ~9–10% delle frasi *senza* il concetto.

---

## 5. Decisione finale per la Fase 3 (max 3 tabelle + 3 figure cross-modello)

In base ai risultati reali della Fase 2, **congeliamo gli asset della Fase 3** da generare con un unico script `build_report_assets.py`:

- **Tabella 1 — *Task baseline, layer target & robustezza encoding* (4 righe modello):** Accuracy/Macro-F1 (`overall`, `R1`, `R2`, gap `R1−R2`), `SAE_CONFIG` compatto, range/media `CAV ROC-AUC`, rotazione `cav_cos` (`Early → Final`), `TCAV` FDR significativi, sintesi controlli `lex_ctrl` e `length-matched`.
- **Tabella 2 — *Core comparison Encoding vs. Causality* (righe `modello × concetto` sul layer chiave/early + sintesi depth):** `CAV AUC`, `Minimal Pairs flip`, `CAV Pareto Δflip (z)`, `Dose-response max_flip_lift` (`cav_add` vs `sae_dec_add` vs `sae_latent_add`), `Erasure Δflip vs null` e rapporto di specificità **`c1/c0`** (`CAV` e `SAE_latent_zero`).
- **Tabella 3 — *Scelta confermata: Opzione B (4 esempi qualitativi ad alto impatto)*:** la diagnostica SAE sta meglio compattata nella narrativa o in un piccolo pannello/testo, mentre 4 esempi concreti danno subito peso alla sezione *Presentation*:
  1. **Convergenza/correzione:** `RoBERTa-FT L03 has_negation −4.0` (`#255`, `KL=3.30`, unico `c=1` tra i max KL)
  2. **Off-target side effect:** `RoBERTa Base L03 has_negation +4.0` (`"This was okay!"`, `c=0`, `KL=4.21`)
  3. **Feature di sfondo / falsa necessità:** `DistilBERT-FT L04 has_strong_polarity` (`913`, `firing=100%`, `c1=0.00%` vs `c0=3.94%`) **oppure** `RoBERTa-FT L12 has_negation` (`3089`, `firing=99.7%`, `c1/c0=1.92×`, `Δacc=−0.093`)
  4. **Outlier di controllo random:** `DistilBERT Base L06 has_contrast` (random `2238` `+0.097` > target `2071` `+0.082`)
- **Figura 1 — *Hero Heatmap 4 modelli*:** 4 colonne (`DistilBERT Base`, `DistilBERT-FT`, `RoBERTa Base`, `RoBERTa-FT`) × 3 metriche (`CAV ROC-AUC`, `CAV Steering Δflip`, `SAE_latent_zero Δflip c1`) su profondità `Early / Mid / Final`.
- **Figura 2 — *Dose-response & trade-off costo distribuzionale* (Step 9):** 4 pannelli affiancati (`flip_lift` vs `KL_div` o `α`) su **`has_negation`** (layer chiave per ciascun modello), confrontando `cav_add`, `sae_dec_add`, `sae_latent_add` e `matched_latent_ctrl`.
- **Figura 3 — *Confermata: Dissociazione Encoding vs. Uso (scatter cross-modello)*:** tutti i punti `(modello, layer, concetto)` con `x = CAV ROC-AUC` vs `y = lift causale` (`CAV` steering o `SAE_latent_zero` erasure), colorati per concetto (`has_negation`, `has_strong_polarity`, `has_contrast`). Mostra in un colpo d'occhio che `has_contrast` resta schiacciato su `y ≈ 0` nonostante `x = 0.81–0.97`.

*(Da escludere dal corpo principale e citare al massimo in 1 riga: bug `summary_label` — da spiegare come nota metodologica o in `Limitations` —, tutte le matrici di confusione, PCA 2D, curve di training SAE e le 18 minimal pairs per esteso.)*