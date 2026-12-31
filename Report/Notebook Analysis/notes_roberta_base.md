# Notes — RoBERTa Base (`cardiffnlp/twitter-roberta-base-sentiment-latest`)

> **Fonti dati:** 17 CSV esportati dallo Step 11 (`table1`–`table6`, `raw_tcav`, `raw_sae_causal`, `raw_layer_probing`, `raw_dose_response`, `qual2_steering_stratified_examples`), verificati con zero valori mancanti (fatti salvi i 25 `NaN` attesi in `eff_ratio_peak` / `spearman_abs_alpha_kl` di `table5b_dose_response_summary.csv`). Metadati di codice verificati in `roberta_reviewed_local_final.py`.

## 1. Metadati e baseline (Step 1)

- **Checkpoint:** `cardiffnlp/twitter-roberta-base-sentiment-latest` (12 layer, sentiment-pretrained 3 classi: `negative`, `neutral`, `positive`).
- **Target layers (`table1_target_layers.csv`):** `L03` (idx 2, profondità 0.2500), `L07` (idx 6, 0.5833), `L12` (idx 11, 1.0000).
- **Setup campionamento (`SEED=42`):** `val_sub_df` = 300 frasi (Step 6 Pareto sweep), `eval_df` = 600 frasi dal test set (Step 3/7/8/9/10; **accuracy baseline su `eval_df` = 0.6500**, confermata da `ablation_acc - delta_acc_vs_base` in `table6`).
- **Prevalenza concetti in `eval_df` (n=600):** `has_negation` 119/600 (19.83%), `has_contrast` 69/600 (11.50%), `has_strong_polarity` 41/600 (6.83%).
- **`SAE_CONFIG` (`roberta_reviewed_local_final.py` + `table4a`):** `expansion_factor=8` (`d_hidden=6144`), `l1_coeff=5e-4`, `lr=3e-4`, `batch_size=512`, `epochs=20`, `max_tokens_per_layer=100000`, `center_activations=True`.
- **Griglie intervento:** `ALPHA_GRID = [-4, -2, -1, 1, 2, 4]` (Step 6, `PARETO_Q=0.90`); `DOSE_GRID = [-4, -2, -1, -0.5, 0.5, 1, 2, 4]` (Step 9).
- **Dataset ternario filtrato (`table1_concept_prevalence.csv`):** **102,193 frasi totali** (`train_all` 93,553 + `val_all` 4,320 + `test_all` 4,320) — **discrepanza da correggere nella bozza di Methodology** che riporta ~121,000.
  - Sbilanciamento train: `train_R1` 56.00% neutre / 17.42% neg / 26.58% pos; `train_R2` 18.74% neutre / 35.05% neg / 46.22% pos. Sia `val` che `test` sono bilanciati al 33.33% per classe.
  - `has_strong_polarity` è molto più frequente in Round 2 che in Round 1: train 18.83% vs 3.91% (4.82×), test 15.56% vs 4.78% (3.26×).

| Split | n_samples | Accuracy | Macro-F1 |
| --- | ---: | ---: | ---: |
| `test_overall` | 4,320 | 0.6516 | 0.6495 |
| `test_R1` | 3,600 | 0.6611 | 0.6594 |
| `test_R2` | 720 | 0.6042 | 0.6030 |

- Gap `test_R1 − test_R2`: **+0.0569** accuracy, **+0.0564** Macro-F1 (il Round 2 avversariale è sensibilmente più difficile anche per un RoBERTa già pre-addestrato sul sentiment).
- **Linear probing su tutti i 12 layer (`raw_layer_probing.csv`):** crescita quasi monotona da `L01` (media 0.7753) al picco a **`L10`** (media **0.8667**; neg 0.8741, neu 0.8929; pos raggiunge il massimo a `L11` con 0.8367). Media ai layer target: `L03` 0.8091, `L07` 0.8516, `L12` 0.8598.

## 2. Encoding, TCAV e controlli (Step 2–4)

### 2.1 Separabilità CAV, selectivity e controllo length-matched (`table2a_cav_selectivity_length.csv`)
| Layer | Concetto | ROC-AUC | AUC Shuffled (std) | Selectivity | `cav_cos` (std vs LM) | `std_auc` | `lm_auc` | ΔAUC (std−LM) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| L03 | `has_negation` | 0.9946 | 0.4987 (0.0098) | 0.4958 | 0.7741 | 0.9951 | 0.9947 | +0.0004 |
| L07 | `has_negation` | 0.9851 | 0.4979 (0.0099) | 0.4872 | 0.6868 | 0.9858 | 0.9816 | +0.0042 |
| L12 | `has_negation` | 0.9567 | 0.4970 (0.0099) | 0.4597 | 0.5080 | 0.9451 | 0.9403 | +0.0048 |
| L03 | `has_contrast` | 0.9542 | 0.4961 (0.0152) | 0.4581 | 0.6689 | 0.9564 | 0.9425 | +0.0139 |
| L07 | `has_contrast` | 0.9578 | 0.4957 (0.0131) | 0.4621 | 0.6321 | 0.9618 | 0.9646 | -0.0028 |
| L12 | `has_contrast` | 0.9008 | 0.4999 (0.0137) | 0.4010 | 0.4244 | 0.9081 | 0.8880 | +0.0201 |
| L03 | `has_strong_polarity` | 0.9540 | 0.5007 (0.0215) | 0.4533 | 0.6013 | 0.9648 | 0.9593 | +0.0055 |
| L07 | `has_strong_polarity` | 0.9422 | 0.5033 (0.0180) | 0.4390 | 0.5480 | 0.9591 | 0.9474 | +0.0117 |
| L12 | `has_strong_polarity` | 0.9481 | 0.5035 (0.0199) | 0.4447 | 0.4121 | 0.9346 | 0.9464 | -0.0118 |

- Separabilità altissima ovunque (ROC-AUC **0.9008–0.9946**, selectivity **+0.4010–+0.4958**), in leggero calo andando in profondità (media `L03` 0.9676 → `L07` 0.9617 → `L12` 0.9352). Differenze di lunghezza minime tra positivi e negativi (`len_pos−len_neg` ≈ +0.7–+1.1 parole).
- La **decodabilità** è robusta al length-matching (`|ΔAUC| ≤ 0.0201`), ma la **direzione geometrica** ruota progressivamente con la profondità: `cav_cos` scende da 0.6013–0.7741 (`L03`) a 0.5480–0.6868 (`L07`) fino a **0.4121–0.5080** (`L12`).

### 2.2 TCAV (`raw_tcav.csv`) e controlli lessicali (`table2b_lexical_controls_by_class.csv`)
- **Significatività TCAV vs 30 CAV shuffled:** **25/27 test significativi** sia raw che dopo Benjamini–Hochberg FDR (`q < 0.05`). Gli unici 2 non significativi sono entrambi `has_contrast` a `L07`: `neutral` (`tcav_frac>0 = 0.5000`, `q = 0.3270`) e `positive` (`tcav_frac>0 = 0.4951`, `q = 0.2090`).
- **Magnitudo del gradiente (`|mean_deriv|`) per layer:** `L03` media 0.00285 (max 0.00593), `L07` media **0.00494** (max **0.01313**), `L12` media **0.00043** (max 0.00083 — circa **11.5× più piccola** di `L07`). Inoltre a `L12` la varianza dei random control esplode (`rnd_std` = **0.4204–0.4879** contro 0.1574–0.2484 a `L03`): i punteggi TCAV a `L12` collassano a `0.00` o `1.00` su quasi tutte le frasi a causa di derivate minuscole quasi uniformi in segno.
- **Effetti direzionali coerenti a `L03`–`L07`:**
  - `has_negation`: spinge verso `negative` (`L03` 0.7368, `L07` 0.9158) e lontano da `neutral` (`L03` 0.1225, `L07` 0.0686) e, a `L07`, da `positive` (0.1650).
  - `has_strong_polarity`: fortemente **anti-`neutral`** (`L03` 0.0098, `L07` 0.0049) e pro-`positive` (`L03` 0.8738, `L07` 0.9126) / pro-`negative` (`L03` 0.6000, `L07` 0.8684).
  - `has_contrast`: segnale misto/debole e instabile tra `L03`, `L07` e `L12`.
- **Controllo filler lessicali neutri (n=404 frasi concept-free):** il CAV filler ottiene esso stesso AUC elevatissime (**0.9693** a `L03`, **0.9605** a `L07`, **0.8997** a `L12`) e genera `lex_ctrl_tcav>0` estremi sulla classe `neutral` (**0.9024** a `L03`, **0.9268** a `L07`, **1.0000** a `L12`) e sulla `negative` (`0.1770` / `0.0885`). I CAV reali differiscono significativamente dal controllo filler su **24/27** righe (paired t-test, p<0.05; 23/27 Welch), con scarti medi `|real−ctrl|` ampi soprattutto a `L03` (0.4314) e `L07` (0.5852) — ma il fatto che filler neutri siano così facilmente separabili conferma un forte effetto di distribuzione lessicale nel testo.
- **Controllo length-matched (`std` vs `lm`, n=600):** differenze statisticamente significative su 24/27 righe (paired; 19/27 Welch), ma di entità molto diversa per profondità:
  - Media `|std_tcav>0 − lm_tcav>0|`: **`L03` 0.0840**, **`L07` 0.1395**, **`L12` 0.4494**.
  - Inversioni nette (`|Δ| ≥ 0.30`): a **`L07` `has_contrast`** (`negative` 0.2421→0.6737, `positive` 0.4951→0.0146) e in **5 righe di `L12`**, inclusi tre ribaltamenti completi `0.0000 → 1.0000` (`has_negation` neg/pos, `has_strong_polarity` pos). A `L12` basta una piccola rotazione della direzione per ribaltare il segno del TCAV.

## 3. Minimal pairs manuali (Step 5, `table3_minimal_pairs_all18.csv`)

- **Totale flip di predizione:** **7/18** (4/6 per `has_negation`, 3/6 per `has_strong_polarity`, **0/6 per `has_contrast`**).

| Concetto | Edit | Flip | Mean max `|Δlogit|` | Mean L1 `Δlogit` | Trend osservato |
| --- | --- | ---: | ---: | ---: | --- |
| `has_negation` | removal | 3/3 | 3.234 | 6.539 | Sempre forte `d_neg < 0` (−2.47 a −3.65) e `d_pos > 0` (+2.07 a +3.61) |
| `has_negation` | addition | 1/3 | 3.376 | 6.773 | Sempre forte `d_neg > 0` (+2.06 a +3.80) e `d_pos < 0` (−1.99 a −3.36) |
| `has_strong_polarity` | removal | 1/3 | 1.678 | 3.212 | Sempre `d_pos < 0` (−0.38 a −2.87), shift verso `neu`/`neg` (`#3895` troppo debole: era ironia/esagerazione) |
| `has_strong_polarity` | addition | 2/3 | 2.361 | 4.810 | Sempre `d_neu < 0` (−1.40 a −1.86); `d_pos` cresce su edit positivi (`#11`, `#3600`), `d_neg` su negativi (`#3641`) |
| `has_contrast` | removal | 0/3 | 0.223 | 0.442 | Logit quasi immobili (max 0.384); leggera salita `d_neg` |
| `has_contrast` | addition | 0/3 | 0.648 | 1.164 | Nessun flip, ma modesta spinta sistematica `d_pos < 0` (−0.41 a −0.92) e `d_neg > 0` (+0.21 a +0.55) |

- **Coerenza con TCAV:** ottima concordanza qualitativa con i minimal pairs — `has_negation` e `has_strong_polarity` hanno un reale impatto causale sui logit (soprattutto negazione su rimozione/aggiunta e polarità forte come soppressione di `neutral`), mentre `has_contrast` muove pochissimo la predizione (con lieve bias negativo all'aggiunta di `but`/`although`).

## 4. Steering additivo, Pareto e dose-response (Step 6, 7, 9)

### 4.1 Selezione Pareto e held-out test (`table5a_pareto_heldout_steering.csv`)
- **Stato selezione:** 12/18 `pareto_q_ok`, **6/18 `non_positive_delta_fallback`** (tutti a `L07` e `L12`: `L07 neg −α`, `L07 contrast ±α`, `L12 neg ±α`, `L12 strong_pol +α`).
- **Distribuzione `|α|` scelti:** `1.0` in 9 casi (inclusi i 6 fallback), `2.0` in 1 caso (`L12 contrast +α`), `4.0` in 8 casi (sempre al bordo massimo della griglia!).
- **Esiti held-out:** **11/18** con `test_flip_lift > 0`, ma **solo 5/18 oltre `2 × test_rnd_flip_std`** (tutti concentrati a `L03` e `L07`, zero a `L12`, zero su `has_contrast`).

| Layer | Concetto | Dir | `α` | Status | `flip` | `rnd_flip` | `flip_lift` | `z` (`lift/std`) | `KL` (`rnd_KL`) | Shift logit `(d_neg, d_neu, d_pos)` |
| --- | --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |
| L07 | `has_strong_polarity` | `+alpha` | +4.0 | ok | 0.3117 | 0.1156 | **+0.1961** | +3.49 | 0.1914 (0.0485) | (+0.18, -0.73, +0.58) |
| L03 | `has_negation` | `+alpha` | +4.0 | ok | 0.2350 | 0.0824 | **+0.1526** | +7.03 | 0.2229 (0.0299) | (+0.22, -0.17, -0.07) |
| L03 | `has_negation` | `-alpha` | -4.0 | ok | 0.1700 | 0.0844 | **+0.0856** | +3.36 | 0.0803 (0.0309) | (-0.05, +0.23, -0.18) |
| L07 | `has_strong_polarity` | `-alpha` | -4.0 | ok | 0.2017 | 0.1172 | **+0.0845** | +1.51 | 0.1252 (0.0500) | (-0.24, +0.60, -0.42) |
| L03 | `has_strong_polarity` | `-alpha` | -4.0 | ok | 0.1617 | 0.0844 | **+0.0773** | +3.03 | 0.0862 (0.0309) | (-0.16, +0.43, -0.25) |
| L03 | `has_strong_polarity` | `+alpha` | +4.0 | ok | 0.1433 | 0.0824 | **+0.0609** | +2.81 | 0.0659 (0.0299) | (+0.01, -0.30, +0.28) |
| L07 | `has_negation` | `+alpha` | +4.0 | ok | 0.1700 | 0.1156 | **+0.0544** | +0.97 | 0.1002 (0.0485) | (+0.76, -0.20, -0.65) |
| L03 | `has_contrast` | `-alpha` | -1.0 | ok | 0.0233 | 0.0204 | **+0.0029** | +0.57 | 0.0019 (0.0017) | (+0.01, -0.01, +0.00) |

- Gli altri 10 casi hanno tutti `|test_flip_lift| ≤ 0.0180` (di cui 7 negativi), inclusi tutti e 6 i casi a `L12` (`KL ≤ 0.0001`).
- **Nota tecnica minore:** `test_rnd_flip` in `table5a` (es. `L03 +4.0`: `0.0824`) differisce leggermente da `rnd_flip` in `raw_dose_response.csv` (`0.0855`), generando minime differenze in `flip_lift` (`+0.1526` vs `+0.1495`), pur con identico `flip_rate` (`0.2350`) e `KL` (`0.2229`).

### 4.2 Dose-response: CAV vs SAE decoder vs SAE active latent (`table5b_dose_response_summary.csv`, `raw_dose_response.csv`)
| Layer | Concetto | `cav_add` max lift (α; KL; ρ) | `sae_dec_add` max lift (α; KL; ρ) | `sae_latent_add` max lift (α; ρ) | `matched_ctrl` max lift |
| --- | --- | --- | --- | --- | ---: |
| L03 | `has_contrast` | +0.0099 (-2.0; 0.008; +0.8) | +0.0054 (-0.5; 0.000; -0.4) | -0.0096 (+0.5; -1.0) | -0.0112 |
| L03 | `has_negation` | +0.1495 (+4.0; 0.223; +1.0) | +0.1678 (+4.0; 0.233; +1.0) | -0.0045 (+0.5; -1.0) | -0.0096 |
| L03 | `has_strong_polarity` | +0.0745 (-4.0; 0.086; +1.0) | +0.3045 (+4.0; 0.458; +1.0) | +0.0038 (+2.0; -1.0) | -0.0079 |
| L07 | `has_contrast` | -0.0051 (-0.5; 0.000; -1.0) | -0.0085 (-0.5; 0.000; -1.0) | -0.0151 (-0.5; -1.0) | -0.0151 |
| L07 | `has_negation` | +0.0501 (+4.0; 0.100; +0.8) | +0.1704 (-4.0; 0.229; +1.0) | -0.0069 (+0.5; -1.0) | -0.0135 |
| L07 | `has_strong_polarity` | +0.1917 (+4.0; 0.191; +1.0) | +0.0651 (+4.0; 0.068; +1.0) | -0.0069 (+0.5; -1.0) | -0.0135 |
| L12 | `has_contrast` | +0.0039 (-2.0; 0.000; +0.8) | +0.0077 (+4.0; 0.001; +0.8) | +0.0009 (-0.5; -1.0) | -0.0008 |
| L12 | `has_negation` | -0.0007 (+1.0; 0.000; -1.0) | +0.0127 (+4.0; 0.001; +0.8) | +0.0010 (+1.0; -0.8) | -0.0008 |
| L12 | `has_strong_polarity` | +0.0025 (-4.0; 0.000; +0.4) | +0.0461 (+4.0; 0.015; +1.0) | +0.0227 (+4.0; +1.0) | -0.0008 |

- **Confronto metodi (media `max_flip_lift` su 9 celle):** `sae_dec_add` **+0.0857** > `cav_add` **+0.0529** >> `sae_latent_add` **−0.0016** > `matched_latent_ctrl` **−0.0081**.
- **Picco assoluto:** `L03 has_strong_polarity sae_dec_add` a `α=+4.0` → **`flip_lift = +0.3045`**, `flip_rate = 0.3900`, ma al prezzo di **`KL = 0.4577`** e con shift fortemente **pro-`positive`** (`d_pos = +1.1499`, `d_neg = −0.7248`, `d_neu = −0.4014`). Anche il latente 3134 quindi codifica polarità *positiva*, non intensità neutra.
- **Attenzione alla linearità apparente (`L07 has_negation sae_dec_add`):** `max_flip_lift = +0.1704` a `α=−4.0` (`d_neg = +0.9616, d_pos = −0.8648`), MA anche a `α=+4.0` i logit si spostano **nello stesso verso** (`d_neg = +0.3709, d_pos = −0.2828`) dopo un piccolo passaggio pro-`positive` a `α=+0.5/+1.0` — chiaro segnale di risposta non-lineare / disturbo fuori distribuzione ad alte dosi.
- **Perché `sae_latent_add` e `matched_latent_ctrl` mostrano quasi sempre `Spearman = −1.0`:** non perché il latente riduca i flip, ma perché agisce solo sui token attivi generando pochissimo effetto (`flip_rate` cresce lentamente da ~0.002 a ~0.033 a `L03 has_negation`), mentre il controllo random su *tutti* i token non-padding cresce molto più velocemente (`0.011 → 0.086`), rendendo `flip_lift = flip_rate − rnd_flip` sempre più negativo con `|α|`. Unica eccezione reale: **`L12 has_strong_polarity` latente 6116** (`+0.0227`, `KL=0.0074`, `ρ=+1.0`, `eff_ratio=3.068`).
- **Attenzione ai falsi positivi di `eff_ratio_peak`:** `L12 has_negation sae_dec_add` esibisce `eff_ratio = 9.769`, ma solo perché il denominatore è microscopico (`+0.0127 / 0.0013`).
- **Ispezione qualitativa (`qual2_steering_stratified_examples.csv`):**
  - Tra i **9 casi `high_kl_flip_max`**, ben **8/9 hanno `has_concept = 0`** (effetti collaterali fuori target!). Esempio eclatante: `L03 has_negation +4.0`, frase `"This was okay!"` (`gold=positive`, `matched=NONE`) ribaltata in `negative` con **`KL = 4.2086`** (`d_neg = +4.77, d_pos = −5.17`). Altri flip ad alto KL su `has_concept=0`: `"Not to mention it's dirt cheap."` (`KL=1.57`, `pos→neg`), `"My sister and I both tried the House Ramen today."` (`KL=1.39`, `neu→pos`).
  - I **9 casi `resistant_median`** (`has_concept=1`, nessun flip) hanno `KL` mediana di **0.000337** (range `0.000005–0.0540`) — esempi con forte evidenza lessicale/contestuale che ignora la spinta additiva (es. `"great"` in `#293` o `"However"` in `#441`).

## 5. SAE, allineamento e ablazione/erasure (Step 8, 10)

### 5.1 Diagnostica SAE (`table4a_sae_diagnostics.csv`)
| Layer | `best_ep/stop_ep` | MSE | NMSE | `cos_sim` | `L0` (% su 6144) | `dead_frac` | `KL_vs_base` | `pred_agree` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| L03 | 20/20 | 0.02660 | 0.0558 | 0.9723 | 140.46 (2.29%) | 0.0002 | 0.03984 | 0.9083 |
| L07 | 10/14 | 0.03112 | 0.0507 | 0.9753 | 172.08 (2.80%) | 0.0500 | 0.03203 | 0.9033 |
| L12 | 6/10 | 0.04985 | 0.0620 | 0.9696 | 155.67 (2.53%) | 0.0360 | 0.00185 | 0.9750 |

- Ottima fedeltà di ricostruzione (`NMSE` 0.051–0.062, `cos_sim` ~0.970–0.975), con `dead_latent_frac ≤ 5%` e sparsità effettiva `L0` pari a ~2.3–2.8% dei 6144 latenti. A `L12` il modello ricostruito preserva quasi identicamente le predizioni (`97.50%`, `KL = 0.00185`), contro il `90.33–90.83%` (`KL ≈ 0.032–0.040`) di `L03`/`L07`.

### 5.2 Allineamento, zeroing e clamping (`table4b` + `raw_sae_causal.csv`)
| Layer | Concetto | Latent ID | AUC (shuf) | `cos_to_cav` | L1 Probe AUC (`nnz`) | `firing` | `zero_flip` (`rand`) | `clamp` (`flip`; `KL`) | `clamp` `(d_neg, d_neu, d_pos)` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| L03 | `has_negation` | 4526 | 0.9970 (0.513) | 0.6332 | 1.0000 (12) | 0.535 | 0.0200 (0.0003) | 6.48 (0.4567; 0.4873) | (-0.06, +0.06, +0.01) |
| L03 | `has_contrast` | 3050 | 0.9222 (0.475) | 0.6076 | 0.9756 (22) | 0.355 | 0.0017 (0.0000) | 2.09 (0.0417; 0.0096) | (+0.05, +0.02, -0.07) |
| L03 | `has_strong_polarity` | 3134 | 0.9338 (0.547) | 0.3570 | 0.9984 (33) | 0.640 | 0.0200 (0.0000) | 4.06 (0.3817; 0.4374) | (-0.71, -0.39, +1.12) |
| L07 | `has_negation` | 5622 | 0.9823 (0.432) | 0.4515 | 0.9935 (38) | 0.910 | 0.0150 (0.0000) | 3.77 (0.1617; 0.0958) | (+0.30, -0.12, -0.22) |
| L07 | `has_contrast` | 1693 | 0.9558 (0.535) | 0.3456 | 0.9893 (32) | 0.773 | 0.0017 (0.0000) | 1.62 (0.0183; 0.0024) | (+0.05, -0.00, -0.05) |
| L07 | `has_strong_polarity` | 4009 | 0.9276 (0.507) | 0.2005 | 0.9849 (31) | 0.880 | 0.0033 (0.0007) | 1.79 (0.0633; 0.0108) | (+0.04, -0.18, +0.14) |
| L12 | `has_negation` | 5493 | 0.7754 (0.425) | 0.0687 | 0.9294 (74) | 0.885 | 0.0033 (0.0000) | 2.37 (0.0133; 0.0004) | (+0.04, -0.06, -0.07) |
| L12 | `has_contrast` | 2965 | 0.7319 (0.494) | 0.0953 | 0.8167 (58) | 0.663 | 0.0017 (0.0000) | 1.10 (0.0050; 0.0000) | (+0.03, +0.02, -0.01) |
| L12 | `has_strong_polarity` | 6116 | 0.8769 (0.470) | 0.0244 | 0.9537 (31) | 0.652 | 0.0067 (0.0003) | 3.97 (0.0500; 0.0124) | (-0.13, -0.17, +0.32) |

- **Sparsità e monosemanticità apparente:** un singolo latente a `L03` raggiunge AUC **0.9970** per `has_negation` (latent `4526`, `cos_to_cav = 0.6332`), mentre la sonda L1 usa 12–74 latenti (`AUC` 0.9756–1.0000 a `L03`–`L07`). Attenzione però alla **frequenza di attivazione molto alta** (`firing_freq` fino al **91.0%** per `L07` latent `5622` e **88.5%** per `L12` latent `5493`): sono feature dense/quasi-omnipresenti più che neuroni sparsi puri.
- **Calano drasticamente allineamento geometrico e AUC del singolo latente a `L12`:** `cos_to_cav` crolla da `0.36–0.63` (`L03`) a `0.024–0.095` (`L12`).
- **Zeroing vs Clamping:** lo zeroing ha effetto lieve ma nettamente sopra al random a `L03`/`L07` per negazione (`0.0200` / `0.0150` vs `0.0003` / `0.0000`) e `L03` polarità forte (`0.0200` vs `0.0000`). Il clamping ad alta attivazione causa flip enormi a `L03` (`45.67%` per negazione con **`clamp_val=6.48`**, `KL=0.4873`, MA shift medio quasi nullo `(−0.06, +0.06, +0.01)` — segnale di perturbazione bidirezionale/fuori-distribuzione più che steering pulito!; `38.17%` per polarità forte, chiaramente pro-`positive` `+1.12`). A `L07`, latent `5622` è invece coerente nel segno (`d_neg=+0.30, d_pos=−0.22`, `flip=16.17%`, `KL=0.096`).

### 5.3 Erasure / Ablazione e specificità `c=1` vs `c=0` (`table6_encoding_leverage_erasure.csv`)
> **BUG DA SEGNALARE NEL CODICE (`roberta_reviewed_local_final.py`):** la colonna `summary_label` assegna la stringa *hardcoded* `"rank-1 parity vs rand"` a **tutte** le righe `SAE_wdec_rank1`, anche quando il lift supera di >20–32 deviazioni standard il controllo random (es. `L07 has_negation`: `lift = +0.3797`, `null_std = 0.0118`, **z = +32.18**!). Non citare mai `summary_label` in relazione per le righe `SAE_wdec_rank1`; usare sempre i numeri grezzi (`flip_lift_vs_null`, `null_flip_std`, `c1`/`c0`).

| Layer | Concetto | Source | `ablation_flip` (`null`) | `lift_vs_null` | `kl_lift` | `Δacc_base` | `flip_c1` (`lift_c1`) | `flip_c0` (`lift_c0`) | `c1/c0` |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| L03 | `has_contrast` | `CAV` | 0.0100 (0.0116) | **-0.0016** | +0.0001 | +0.0033 | 0.0000 (-0.0043) | 0.0113 (-0.0013) | 0.00× |
| L03 | `has_contrast` | `SAE_latent_zero` | 0.0017 (0.0002) | **+0.0014** | +0.0013 | -0.0017 | 0.0145 (+0.0145) | 0.0000 (-0.0003) | ∞ |
| L03 | `has_contrast` | `SAE_wdec_rank1` | 0.0750 (0.0116) | **+0.0634** | +0.0198 | +0.0067 | 0.0725 (+0.0681) | 0.0753 (+0.0628) | 0.96× |
| L03 | `has_negation` | `CAV` | 0.0350 (0.0116) | **+0.0234** | +0.0065 | +0.0150 | 0.1092 (+0.0874) | 0.0166 (+0.0076) | 6.58× |
| L03 | `has_negation` | `SAE_latent_zero` | 0.0200 (0.0006) | **+0.0194** | +0.0097 | +0.0000 | 0.0840 (+0.0835) | 0.0042 (+0.0036) | 20.00× |
| L03 | `has_negation` | `SAE_wdec_rank1` | 0.2150 (0.0116) | **+0.2034** | +0.1952 | -0.0517 | 0.4118 (+0.3899) | 0.1663 (+0.1572) | 2.48× |
| L03 | `has_strong_polarity` | `CAV` | 0.0450 (0.0116) | **+0.0334** | +0.0071 | -0.0100 | 0.0488 (+0.0480) | 0.0447 (+0.0323) | 1.09× |
| L03 | `has_strong_polarity` | `SAE_latent_zero` | 0.0200 (0.0004) | **+0.0196** | +0.0079 | -0.0117 | 0.0976 (+0.0976) | 0.0143 (+0.0138) | 6.83× |
| L03 | `has_strong_polarity` | `SAE_wdec_rank1` | 0.2183 (0.0116) | **+0.2067** | +0.2074 | -0.0833 | 0.6341 (+0.6333) | 0.1878 (+0.1754) | 3.38× |
| L07 | `has_contrast` | `CAV` | 0.0033 (0.0153) | **-0.0120** | -0.0009 | +0.0017 | 0.0000 (-0.0063) | 0.0038 (-0.0127) | 0.00× |
| L07 | `has_contrast` | `SAE_latent_zero` | 0.0017 (0.0011) | **+0.0006** | +0.0000 | -0.0017 | 0.0000 (+0.0000) | 0.0019 (+0.0006) | 0.00× |
| L07 | `has_contrast` | `SAE_wdec_rank1` | 0.0233 (0.0153) | **+0.0080** | +0.0010 | +0.0000 | 0.0145 (+0.0082) | 0.0245 (+0.0080) | 0.59× |
| L07 | `has_negation` | `CAV` | 0.0167 (0.0153) | **+0.0013** | -0.0004 | +0.0117 | 0.0336 (+0.0042) | 0.0125 (+0.0006) | 2.69× |
| L07 | `has_negation` | `SAE_latent_zero` | 0.0150 (0.0030) | **+0.0120** | +0.0012 | +0.0033 | 0.0504 (+0.0415) | 0.0062 (+0.0047) | 8.13× |
| L07 | `has_negation` | `SAE_wdec_rank1` | 0.3950 (0.0153) | **+0.3797** | +0.4024 | -0.0783 | 0.5042 (+0.4748) | 0.3680 (+0.3561) | 1.37× |
| L07 | `has_strong_polarity` | `CAV` | 0.0167 (0.0153) | **+0.0013** | -0.0002 | +0.0067 | 0.0000 (+0.0000) | 0.0179 (+0.0014) | 0.00× |
| L07 | `has_strong_polarity` | `SAE_latent_zero` | 0.0033 (0.0039) | **-0.0006** | -0.0003 | +0.0000 | 0.0000 (+0.0000) | 0.0036 (-0.0006) | 0.00× |
| L07 | `has_strong_polarity` | `SAE_wdec_rank1` | 0.1733 (0.0153) | **+0.1580** | +0.0585 | -0.0700 | 0.1220 (+0.1220) | 0.1771 (+0.1606) | 0.69× |
| L12 | `has_contrast` | `CAV` | 0.0017 (0.0018) | **-0.0002** | -0.0000 | +0.0017 | 0.0000 (-0.0005) | 0.0019 (-0.0001) | 0.00× |
| L12 | `has_contrast` | `SAE_latent_zero` | 0.0017 (0.0000) | **+0.0017** | +0.0000 | -0.0017 | 0.0000 (+0.0000) | 0.0019 (+0.0019) | 0.00× |
| L12 | `has_contrast` | `SAE_wdec_rank1` | 0.0017 (0.0018) | **-0.0002** | +0.0001 | -0.0017 | 0.0000 (-0.0005) | 0.0019 (-0.0001) | 0.00× |
| L12 | `has_negation` | `CAV` | 0.0000 (0.0018) | **-0.0018** | -0.0000 | +0.0000 | 0.0000 (-0.0062) | 0.0000 (-0.0008) | — |
| L12 | `has_negation` | `SAE_latent_zero` | 0.0033 (0.0067) | **-0.0033** | -0.0011 | +0.0000 | 0.0168 (+0.0028) | 0.0000 (-0.0049) | ∞ |
| L12 | `has_negation` | `SAE_wdec_rank1` | 0.0183 (0.0018) | **+0.0165** | +0.0014 | -0.0033 | 0.0504 (+0.0443) | 0.0104 (+0.0096) | 4.85× |
| L12 | `has_strong_polarity` | `CAV` | 0.0017 (0.0018) | **-0.0002** | -0.0000 | -0.0017 | 0.0000 (+0.0000) | 0.0018 (-0.0002) | 0.00× |
| L12 | `has_strong_polarity` | `SAE_latent_zero` | 0.0067 (0.0027) | **+0.0040** | -0.0012 | -0.0067 | 0.0000 (-0.0016) | 0.0072 (+0.0044) | 0.00× |
| L12 | `has_strong_polarity` | `SAE_wdec_rank1` | 0.0700 (0.0018) | **+0.0682** | +0.0242 | -0.0317 | 0.0732 (+0.0732) | 0.0698 (+0.0678) | 1.05× |

- **Confronto cruciale sulla specificità (`c=1` vs `c=0`):**
  - **`CAV` rank-1:** effetti molto puliti solo a **`L03` `has_negation`** (`c1=0.1092` vs `c0=0.0166`, **6.58×**, `Δacc = +0.0150` — toglierla migliora leggermente l'accuracy su `eval_df`!) e modestamente a `L03 has_strong_polarity` (`c1=0.0488` vs `c0=0.0447`, 1.09×, poco specifico!). A `L07` e `L12` i `CAV` sono quasi inerti all'ablazione (`|lift| ≤ 0.0120`). Nota il paradosso **`L07 has_strong_polarity CAV`**: altissimo `step9_max_flip_lift = +0.192` in steering, ma `ablation_flip_lift = +0.0013` (`flip_c1 = 0.0000`) — sufficiente/amplificabile se spinto, ma **non necessario** in rimozione rank-1.
  - **`SAE_latent_zero`:** effetti complessivi piccoli ma **altamente selettivi**! `L03 has_negation` (latent `4526`): `c1=0.0840` vs `c0=0.0042` (**20.0×**!), `KL_lift = +0.0097`, `Δacc = 0.0000`. `L03 has_strong_polarity` (`3134`): `c1=0.0976` vs `c0=0.0143` (**6.83×**). `L07 has_negation` (`5622`): `c1=0.0504` vs `c0=0.0062` (**8.13×**).
  - **`SAE_wdec_rank1`:** proiettare via la colonna del decoder causa **danni collaterali enormi e aspecifici**, pur restando spesso più forte su `c1`: a `L07 has_negation` (`5622`) ribalta il **39.50%** delle predizioni (`c1=50.42%`, **`c0=36.80%`**, rapporto solo **1.37×**, `KL_lift=+0.4024`, `Δacc=−0.0783`); a `L03 has_strong_polarity` (`3134`) ribalta **`c1=63.41%`** ma anche **`c0=18.78%`** (`Δacc=−0.0833`); a `L12 has_strong_polarity` (`6116`) toglie il 7% di predizioni (`c1=7.32%`, `c0=6.98%`, 1.05×, `Δacc=−0.0317`). In pratica, rimuovere globalmente una colonna `W_dec` (che è condivisa da molti token/feature in sovrapposizione) danneggia l'intera rappresentazione.

## 6. Opinione sintetica (3 bullet)

- **Cosa regge solidamente:** la dissociazione tra **encoding lineare** e **uso causale** è chiarissima e confermata da quattro segnali indipendenti (TCAV, minimal pairs, steering, ablazione): `has_contrast` ha AUC `0.90–0.96` ovunque ma è quasi inerte (`0/6` flip minimal pairs, `z < 0.6` in steering, `c1=0.000` in ablazione CAV), mentre `L12` conserva AUC `0.90–0.96` ma perde quasi ogni leva causale (`KL ≤ 0.0001` in Pareto, gradienti ~11.5× più piccoli di `L07`). Per `has_negation` a `L03`, invece, encoding e uso convergono realmente (TCAV coerente, `4/6` minimal pairs flip, steering `+0.153` con `z=+7.03`, zeroing SAE `20×` più forte su `c=1` che su `c=0`).
- **Dove il segnale è debole, confuso o ambiguo:** lo steering su `has_strong_polarity` non manipola una "intensità di polarità" neutra, ma spinge sistematicamente verso `positive` (sia `CAV` che `SAE` latent `3134`), e lo steering globale paga un prezzo distribuzionale pesante con **8/9 flip ad alto KL su frasi senza il concetto** (`"This was okay!"`, `KL=4.21`). Inoltre, le `W_dec` SAE sono direzioni altamente entangled rispetto ai singoli latenti: la loro ablazione rank-1 (`Δacc` fino a `−0.083`, `c0` fino al `36.8%`) non isola il concetto target.
- **Sorprese e anomalie da portare nell'analisi cross-modello:** (1) il **paradosso sufficienza vs necessità** di `L07 has_strong_polarity CAV` (`step9 = +0.192`, ma `ablation c1 = 0.000`); (2) la **rotazione geometrica e il ribaltamento `0→1` dei TCAV length-matched a `L12`**, dovuti a derivate minuscole che rendono il segno binario del TCAV fragilissimo; (3) l'esplosione della `firing_freq` SAE (`0.88–0.91`) nei layer medi/finali e la **stringa `summary_label` hardcoded** `"rank-1 parity vs rand"` in `table6`, da ignorare categoricamente nella generazione degli asset della relazione. **Candidato top per il report:** `L03 has_negation` vs `L03/L07 has_contrast` vs `L07 has_strong_polarity` (raccontano insieme convergenza, inerte/decodable, e sufficienza-senza-necessità).
