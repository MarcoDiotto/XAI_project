# Notes — DistilBERT Base (`lxyuan/distilbert-base-multilingual-cased-sentiments-student`)

> **Fonti dati:** 17 CSV esportati dallo Step 11 (`table1`–`table6`, `raw_tcav`, `raw_sae_causal`, `raw_layer_probing`, `raw_dose_response`, `qual2_steering_stratified_examples`), verificati con zero valori mancanti in 16/17 file (fatti salvi i 30 `NaN` attesi in `table5b_dose_response_summary.csv`: 26 in `eff_ratio_peak` e 4 in `spearman_abs_alpha_kl`). Metadati di codice verificati in `distilbert_reviewed_local.py`.

## 1. Metadati e baseline (Step 1)

- **Checkpoint:** `lxyuan/distilbert-base-multilingual-cased-sentiments-student` (6 layer, sentiment-pretrained 3 classi con mappatura `0=positive`, `1=neutral`, `2=negative` confermata da `class_idx` in `raw_tcav.csv`).
- **Target layers (`table1_target_layers.csv`):** `L02` (idx 1, profondità 0.3333), `L04` (idx 3, 0.6667), `L05` (idx 4, 0.8333), `L06` (idx 5, 1.0000).
- **Setup campionamento (`SEED=42`, `N_RANDOM_RUNS=30`):** `val_sub_df` = 300 frasi (Step 6 Pareto sweep), `eval_df` = 600 frasi dal test set (Step 3/7/8/9/10; **accuracy baseline su `eval_df` = 0.4450**, confermata da `ablation_acc - delta_acc_vs_base` in `table6`).
- **Prevalenza concetti in `eval_df` (n=600):** `has_negation` 119/600 (19.83%), `has_contrast` 69/600 (11.50%), `has_strong_polarity` 41/600 (6.83%).
- **`SAE_CONFIG` (`distilbert_reviewed_local.py` + `table4a`):** `expansion_factor=4` (`d_hidden=3072`), `l1_coeff=3e-4`, `lr=1e-3`, `batch_size=256`, `epochs=8`, `max_tokens_per_layer=24000` (val tokens: `8000`, `seed=SEED+1`), `center_activations=True`.
- **Griglie intervento:** `ALPHA_GRID = [-4, -2, -1, 1, 2, 4]` (Step 6, `PARETO_Q=0.90`); `DOSE_GRID = [-4, -2, -1, -0.5, 0.5, 1, 2, 4]` (Step 9).
- **Dataset ternario filtrato (`table1_concept_prevalence.csv`):** **102,193 frasi totali** (`train_all` 93,553 + `val_all` 4,320 + `test_all` 4,320) — identico per composizione a RoBERTa Base (discrepanza da correggere rispetto a eventuali bozze che riportano ~121,000).
  - Sbilanciamento train: `train_R1` 56.00% neutre / 17.42% neg / 26.58% pos; `train_R2` 18.74% neutre / 35.05% neg / 46.22% pos. Sia `val` che `test` sono bilanciati al 33.33% per classe.
  - `has_strong_polarity` è molto più frequente in Round 2 che in Round 1: train 18.83% vs 3.91% (4.82×), test 15.56% vs 4.78% (3.26×).

| Split | n_samples | Accuracy | Macro-F1 |
| --- | ---: | ---: | ---: |
| `test_overall` | 4,320 | 0.4387 | 0.3916 |
| `test_R1` | 3,600 | 0.4344 | 0.3836 |
| `test_R2` | 720 | 0.4597 | 0.4296 |

- Gap `test_R1 − test_R2`: **−0.0253** accuracy, **−0.0460** Macro-F1. **Comportamento opposto a RoBERTa Base**: DistilBERT Base ha performance basse vicino al caso ternario su `R1` e *migliori* su `R2` avversariale (coerente con lo shift distributivo e con il fatto che in `R2` abbonda `has_strong_polarity`, un segnale lessicale semplice).
- **Linear probing su tutti i 6 layer (`raw_layer_probing.csv`):** crescita quasi monotona da `L01` (media 0.7192) al picco netto a **`L06`** (media **0.7737**; neg 0.7671, neu 0.8167, pos 0.7373). Valori medi per layer: `L01` 0.7192 → `L02` 0.7390 → `L03` 0.7393 → `L04` 0.7472 → `L05` 0.7440 → `L06` 0.7737 (con salto marcato `+0.0297` da `L05` a `L06`).

## 2. Encoding, TCAV e controlli (Step 2–4)

### 2.1 Separabilità CAV, selectivity e controllo length-matched (`table2a_cav_selectivity_length.csv`)

| Layer | Concetto | ROC-AUC | AUC Shuffled (std) | Selectivity | `cav_cos` (std vs LM) | `std_auc` | `lm_auc` | ΔAUC (std−LM) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| L02 | `has_negation` | 0.9877 | 0.4973 (0.0090) | 0.4904 | 0.6923 | 0.9941 | 0.9902 | +0.0039 |
| L04 | `has_negation` | 0.9906 | 0.4973 (0.0083) | 0.4934 | 0.5654 | 0.9950 | 0.9943 | +0.0007 |
| L05 | `has_negation` | 0.9930 | 0.4985 (0.0091) | 0.4945 | 0.5319 | 0.9952 | 0.9922 | +0.0030 |
| L06 | `has_negation` | 0.9901 | 0.4995 (0.0089) | 0.4906 | 0.6107 | 0.9882 | 0.9850 | +0.0032 |
| L02 | `has_contrast` | 0.9543 | 0.4966 (0.0154) | 0.4577 | 0.6491 | 0.9614 | 0.9622 | -0.0008 |
| L04 | `has_contrast` | 0.9555 | 0.5009 (0.0135) | 0.4546 | 0.6012 | 0.9503 | 0.9487 | +0.0016 |
| L05 | `has_contrast` | 0.9307 | 0.5022 (0.0148) | 0.4285 | 0.5149 | 0.9287 | 0.9195 | +0.0092 |
| L06 | `has_contrast` | 0.8997 | 0.4996 (0.0140) | 0.4001 | 0.5940 | 0.9180 | 0.8929 | +0.0251 |
| L02 | `has_strong_polarity` | 0.9138 | 0.5039 (0.0149) | 0.4099 | 0.5218 | 0.9580 | 0.9512 | +0.0068 |
| L04 | `has_strong_polarity` | 0.9171 | 0.5045 (0.0188) | 0.4126 | 0.4662 | 0.9543 | 0.9599 | -0.0056 |
| L05 | `has_strong_polarity` | 0.9461 | 0.5036 (0.0155) | 0.4425 | 0.4721 | 0.9644 | 0.9651 | -0.0007 |
| L06 | `has_strong_polarity` | 0.9481 | 0.5035 (0.0166) | 0.4446 | 0.5380 | 0.9711 | 0.9742 | -0.0031 |

- Separabilità molto elevata ovunque (ROC-AUC **0.8997–0.9930**, selectivity **+0.4001–+0.4945**), stabile tra i layer (media `L02` 0.9519 → `L04` 0.9544 → `L05` 0.9566 → `L06` 0.9460). Differenze di lunghezza modeste (`len_pos − len_neg`: `has_contrast` +1.16, `has_negation` +0.78, `has_strong_polarity` +0.72 parole).
- **Decodabilità robusta** al length-matching (`|ΔAUC| ≤ 0.0251`, massimo su `L06 has_contrast`), mentre la **geometria ruota con andamento a U**: `cav_cos` medio scende da `0.6211` (`L02`) a `0.5443` (`L04`) fino al minimo `0.5063` (`L05`, range `0.4721–0.5319`), poi risale leggermente a `0.5809` (`L06`, range `0.5380–0.6107`).

### 2.2 TCAV (`raw_tcav.csv`) e controlli lessicali (`table2b_lexical_controls_by_class.csv`)

- **Significatività TCAV vs 30 CAV shuffled (`eval_df`, n=600: neg 190, neu 204, pos 206):** **29/36 test significativi** sia raw che dopo Benjamini–Hochberg FDR (`q < 0.05`). I **7 non significativi** sono:
  - `has_negation` / `negative`: `L02` (0.5053, `q=0.7751`), `L05` (0.4842, `q=0.2588`), `L06` (0.4895, `q=0.7451`).
  - `has_contrast`: `L05` / `negative` (0.4947, `q=0.5676`), `L06` / `positive` (0.4854, `q=0.7751`).
  - `has_strong_polarity`: `L04` / `negative` (0.5895, `q=0.4479`), `L04` / `neutral` (0.3382, `q=0.2457`).
- **Magnitudo del gradiente (`|mean_deriv|`) per layer:** `L02` media **0.00224** (max **0.00494**), `L04` media 0.00077 (max 0.00160; 2.92× meno di `L02`), `L05` media **0.00029** (max 0.00061; **7.62× meno** di `L02`), `L06` media 0.00045 (max 0.00107; **5.00× meno** di `L02`). Anche la varianza dei random control (`rnd_std`) sale dai layer bassi ai medi/finali: `L02` `0.2208–0.3092` vs `L04` `0.3014–0.4360`, `L05` `0.2887–0.3983`, `L06` `0.2938–0.3791`.
- **Effetti direzionali (differenza chiave rispetto a RoBERTa Base):**
  - `has_negation`: **fortemente pro-`neutral`** su *tutti* i layer (`L02` 0.9608, `L04`/`L05`/`L06` **1.0000**) e **fortemente anti-`positive`** (`L02` 0.1068, `L04` 0.1019, `L05` 0.0291, `L06` **0.0000**); su `negative` è significativo solo a `L04` (0.9368). Al contrario di RoBERTa Base, la negazione in DistilBERT Base spinge verso il *neutro* anziché verso il negativo.
  - `has_contrast`: anch'esso **pro-`neutral`** ovunque (`L02` 0.8971, `L04`/`L05`/`L06` **1.0000**) e anti-`positive` su `L02`–`L05` (0.2282 → 0.1650 → 0.0534, n.s. a `L06` 0.4854); su `negative` si inverte con la profondità (`L02` 0.3421, `L04` 0.0947, `L05` 0.4947 n.s., `L06` **0.8789**).
  - `has_strong_polarity`: **pro-`positive`** (`L02` 0.8544, `L04` 0.8544, `L05` 0.9078, `L06` 0.9369), pro-`negative` (`0.5895–0.7579`, n.s. solo a `L04`) e **anti-`neutral`** (`L02` 0.0539, `L04` 0.3382 n.s., `L05` 0.3284, `L06` 0.1618).
- **Controllo filler lessicali neutri (n=404 frasi concept-free: neg 113, neu 164, pos 127):** il CAV filler ottiene AUC molto alte (**0.9744** `L02`, **0.9768** `L04`, **0.9471** `L05`, **0.8971** `L06`) e produce `lex_ctrl_tcav>0` estremi su `neutral` (**0.9817**, **1.0000**, **1.0000**, **0.9695**) e nulli su `negative` (`0.0973` a `L02`, **0.0000** su `L04`–`L06`), mentre su `positive` oscilla fortemente (`0.2126`, `0.7402`, `0.2520`, `0.6693`). I CAV reali differiscono dal filler su **34/36** righe (sia paired che Welch, `p < 0.05`; eccezioni: `L05 has_contrast positive`, `L06 has_contrast neutral`), con scarto medio `|real−ctrl|` costante tra `0.3808` e `0.4484` per layer — confermando che il bias verso `neutral` appartiene in gran parte già al *background* lessicale del modello.
- **Controllo length-matched (`std` vs `lm`, n=600):** differenze significative su **34/36** righe (paired; 23/36 Welch; non sig. paired: `L02 has_strong_polarity negative` e `L06 has_contrast positive`). Media `|std_tcav>0 − lm_tcav>0|` per layer: **`L02` 0.0520**, **`L04` 0.1258**, **`L05` 0.1013**, **`L06` 0.2302**. **5 inversioni ampie (`|Δ| ≥ 0.30`)**:
  - `L04 has_contrast positive`: `0.1650 → 0.4903` (`+0.3253`)
  - `L05 has_negation negative`: `0.4842 → 0.8316` (`+0.3474`)
  - `L06 has_contrast negative`: `0.8789 → 0.3684` (`−0.5105`)
  - `L06 has_negation negative`: `0.4895 → 0.9789` (`+0.4894`)
  - `L06 has_strong_polarity neutral`: `0.1618 → 0.6667` (`+0.5049`)

## 3. Minimal pairs manuali (Step 5, `table3_minimal_pairs_all18.csv`)

- **Totale flip di predizione:** **6/18** (**5/6** `has_negation`, **1/6** `has_strong_polarity`, **0/6** `has_contrast`).

| Concetto | Edit | Flip | Mean max `|Δlogit|` | Mean L1 `Δlogit` | Trend osservato |
| --- | --- | ---: | ---: | ---: | --- |
| `has_negation` | removal | 3/3 | 2.131 | 4.515 | Sempre `neg → pos`, `d_pos > 0` (+0.400 a +3.732), `d_neg < 0` (−0.133 a −3.619), `d_neu < 0` (−0.301 a −0.988) |
| `has_negation` | addition | 2/3 | 1.081 | 2.178 | **Sempre `d_neu > 0`** (+0.606 a +1.229) e `d_pos < 0` (−0.594 a −1.394); `#27` flippa `neg → neu` (`d_neg = −0.429`), `#38` `pos → neu` |
| `has_contrast` | removal | 0/3 | 0.278 | 0.555 | Sempre `d_neu < 0` (−0.165 a −0.239) e `d_neg > 0` (+0.035 a +0.366); zero flip |
| `has_contrast` | addition | 0/3 | 0.630 | 1.307 | **Sempre `d_neu > 0`** (+0.221 a +0.393); `#61` (`so → but`) spinge `d_neg=+0.967, d_pos=−1.185` senza flip |
| `has_strong_polarity` | removal | 0/3 | 0.286 | 0.563 | Effetti molto deboli (`#3850` `d_neu=+0.476, d_pos=−0.537`; `#3895` segno invertito `d_pos=+0.174`) |
| `has_strong_polarity` | addition | 1/3 | 1.245 | 2.407 | Flip solo su `#11` (`neg → pos`, `d_pos=+1.132`); `#3641` rafforza `neg` (`d_neg=+2.187`); `#3600` anomalo (`d_neu=+0.416, d_pos=−0.286`) |

- **Coerenza con TCAV:** confermata in pieno la peculiare **polarizzazione verso `neutral`** di DistilBERT Base! Sia l'aggiunta di negazione (3/3 `d_neu > 0`, `#27` addirittura `negative → neutral`) che l'aggiunta di contrasto (3/3 `d_neu > 0`, rimozione 3/3 `d_neu < 0`) spingono sistematicamente sulla classe neutra, mentre la rimozione della negazione sopprime `neutral` e `negative` a favore di `positive`. I logit di `has_strong_polarity` sono molto meno reattivi rispetto a RoBERTa Base (1/6 vs 3/6 flip).

## 4. Steering additivo, Pareto e dose-response (Step 6, 7, 9)

### 4.1 Selezione Pareto e held-out test (`table5a_pareto_heldout_steering.csv`)

- **Stato selezione (24 righe = 4 layer × 3 concetti × 2 dir):** **18/24 `pareto_q_ok`**, **6/24 `non_positive_delta_fallback`** (tutti e 6 concentrati su **`has_strong_polarity` a `L04`, `L05` e `L06`**, entrambe le direzioni).
- **Distribuzione `|α|` scelti:** `1.0` in 7 casi (i 6 fallback + `L04 contrast +α`), `2.0` in 5 casi, `4.0` in **12 casi** (al bordo massimo della griglia).
- **Esiti held-out:** **11/24** con `test_flip_lift > 0` (13/24 negativi), ma **solo 5/24 oltre `2 × test_rnd_flip_std`** (tutti a `L02` e `L04`; **zero a `L05`, zero a `L06`, zero su `has_contrast`**).

| Layer | Concetto | Dir | `α` | Status | `flip` | `rnd_flip` | `flip_lift` | `z` (`lift/std`) | `KL` (`rnd_KL`) | Shift logit `(d_neg, d_neu, d_pos)` |
| --- | --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |
| L02 | `has_negation` | `+alpha` | +4.0 | ok | 0.2117 | 0.0539 | **+0.1578** | +8.67 | 0.0389 (0.0037) | (+0.07, +0.18, -0.23) |
| L02 | `has_negation` | `-alpha` | -4.0 | ok | 0.1467 | 0.0529 | **+0.0938** | +5.62 | 0.0194 (0.0038) | (-0.11, -0.11, +0.20) |
| L04 | `has_negation` | `-alpha` | -4.0 | ok | 0.1000 | 0.0301 | **+0.0699** | +4.02 | 0.0045 (0.0009) | (-0.05, -0.09, +0.12) |
| L04 | `has_negation` | `+alpha` | +4.0 | ok | 0.0717 | 0.0303 | **+0.0414** | +2.46 | 0.0049 (0.0009) | (+0.05, +0.11, -0.14) |
| L02 | `has_strong_polarity` | `+alpha` | +4.0 | ok | 0.0917 | 0.0539 | **+0.0378** | +2.08 | 0.0261 (0.0037) | (+0.09, -0.28, +0.19) |
| L02 | `has_contrast` | `-alpha` | -4.0 | ok | 0.0733 | 0.0529 | **+0.0204** | +1.22 | 0.0087 (0.0038) | (-0.03, -0.08, +0.10) |
| L02 | `has_strong_polarity` | `-alpha` | -2.0 | ok | 0.0433 | 0.0261 | **+0.0172** | +1.83 | 0.0050 (0.0009) | (-0.02, +0.09, -0.08) |
| L02 | `has_contrast` | `+alpha` | +4.0 | ok | 0.0700 | 0.0539 | **+0.0161** | +0.88 | 0.0143 (0.0037) | (-0.00, +0.08, -0.08) |
| L06 | `has_negation` | `-alpha` | -2.0 | ok | 0.0150 | 0.0088 | **+0.0062** | +0.95 | 0.0003 (0.0001) | (+0.01, -0.03, +0.03) |
| L05 | `has_negation` | `-alpha` | -4.0 | ok | 0.0200 | 0.0149 | **+0.0051** | +0.50 | 0.0004 (0.0002) | (+0.01, -0.04, +0.03) |
| L06 | `has_negation` | `+alpha` | +2.0 | ok | 0.0117 | 0.0096 | **+0.0021** | +0.30 | 0.0002 (0.0001) | (-0.00, +0.03, -0.03) |

- Gli altri 13 casi hanno tutti `test_flip_lift < 0` (da `−0.0081` a `−0.0001`). A `L05` e `L06`, lo steering CAV è praticamente inerte (`test_kl_div ≤ 0.0004` ovunque).
- **Simmetria notevole a `L02`/`L04`:** `has_negation` steering `+α` spinge esattamente verso `neutral`/`negative` e contro `positive` (e `−α` fa l'esatto opposto), mentre `L02 has_strong_polarity +4.0` è simmetricamente **anti-`neutral`** (`d_neu = −0.2826`, `d_pos = +0.1947`, `d_neg = +0.0870`) — meno sbilanciato verso il solo `positive` rispetto a RoBERTa Base.
- **Nota tecnica minore:** come in RoBERTa Base, `test_rnd_flip` in `table5a` differisce lievemente dal controllo di `table5b`/`raw_dose_response` (es. `L02 has_negation +4.0`: `test_flip_lift = +0.1578` vs `max_flip_lift = +0.1534`, identico `KL = 0.0389`).

### 4.2 Dose-response: CAV vs SAE decoder vs SAE active latent (`table5b_dose_response_summary.csv`, `raw_dose_response.csv`)

| Layer | Concetto | `cav_add` max lift (α; KL; ρ) | `sae_dec_add` max lift (α; KL; ρ) | `sae_latent_add` max lift (α; KL; ρ) | `matched_ctrl` max lift (lat. ID) |
| --- | --- | --- | --- | --- | ---: |
| L02 | `has_contrast` | +0.0158 (-4.0; 0.009; +1.0) | +0.0101 (+4.0; 0.005; +0.4) | -0.0063 (-0.5; 0.000; -1.0) | -0.0063 (1409) |
| L02 | `has_negation` | +0.1534 (+4.0; 0.039; +1.0) | +0.1601 (+4.0; 0.052; +1.0) | +0.0004 (-0.5; 0.000; -1.0) | -0.0063 (1419) |
| L02 | `has_strong_polarity` | +0.0334 (+4.0; 0.026; +0.8) | +0.0184 (+4.0; 0.008; 0.0) | -0.0029 (-0.5; 0.000; -1.0) | -0.0031 (452) |
| L04 | `has_contrast` | -0.0018 (+1.0; 0.000; -0.8) | +0.0112 (+4.0; 0.002; +0.4) | -0.0038 (-0.5; 0.000; -1.0) | -0.0038 (2062) |
| L04 | `has_negation` | +0.0656 (-4.0; 0.005; +1.0) | **+0.2795** (+4.0; 0.076; +1.0) | **+0.0978** (+4.0; 0.023; +1.0) | +0.0080 (2843) |
| L04 | `has_strong_polarity` | -0.0021 (-0.5; 0.000; -1.0) | **+0.2812** (+4.0; 0.133; +1.0) | +0.0044 (+0.5; 0.000; -1.0) | -0.0038 (1654) |
| L05 | `has_contrast` | +0.0008 (-1.0; 0.000; +0.4) | +0.0132 (-4.0; 0.001; +0.8) | +0.0038 (+4.0; 0.001; -0.8) | -0.0014 (2449) |
| L05 | `has_negation` | +0.0065 (-4.0; 0.000; +0.4) | +0.0665 (-4.0; 0.005; +1.0) | +0.0371 (+4.0; 0.003; +1.0) | +0.0002 (54) |
| L05 | `has_strong_polarity` | -0.0009 (-1.0; 0.000; -1.0) | +0.0571 (+4.0; 0.003; +1.0) | -0.0014 (-0.5; 0.000; -1.0) | -0.0014 (2348) |
| L06 | `has_contrast` | +0.0012 (-0.5; 0.000; -0.8) | +0.0871 (+4.0; 0.011; +1.0) | +0.0821 (+4.0; 0.009; +1.0) | **+0.0971** (2238) |
| L06 | `has_negation` | +0.0103 (-4.0; 0.001; +0.8) | +0.1404 (+4.0; 0.023; +1.0) | +0.0013 (+0.5; 0.000; -1.0) | +0.0021 (1434) |
| L06 | `has_strong_polarity` | -0.0004 (-0.5; 0.000; -1.0) | **+0.2121** (+4.0; 0.054; +1.0) | +0.0321 (+4.0; 0.028; +0.2) | +0.0021 (2819) |

- **Confronto metodi (media `max_flip_lift` su 12 celle):** `sae_dec_add` **+0.1114** >> `cav_add` **+0.0235** ≈ `sae_latent_add` **+0.0204** > `matched_latent_ctrl` **+0.0070** (ma **−0.0012** escludendo il singolo outlier `L06` latente `2238`!).
- **Divario enorme nei layer medio-alti (`L04`–`L06`):** mentre `cav_add` si azzera completamente a `L05`–`L06` (`max_flip_lift ≤ +0.0103`), **`sae_dec_add`** resta potentissimo — picchi a **`L04 has_strong_polarity`** (`+0.2812`, `KL=0.1333`), **`L04 has_negation`** (`+0.2795`, `KL=0.0764`) e **`L06 has_strong_polarity`** (`+0.2121`, `KL=0.0540`).
- **Esempio più pulito di `sae_latent_add` (active-only):** **`L04 has_negation` latente `899`** (`+0.0978`, `KL=0.0230`, `ρ=+1.0`, `eff_ratio=4.252` vs controllo random `2843` `+0.0080`), e secondariamente `L05 has_negation` latente `1654` (`+0.0371`, `KL=0.0032`, `ρ=+1.0`).
- **Outlier critico nel controllo random:** a **`L06 has_contrast`**, il controllo **`matched_latent_ctrl` (latente `2238`)** raggiunge **`max_flip_lift = +0.0971`** (`KL=0.0102`, `ρ=+1.0`, `eff_ratio=9.520`), **superando sia il latente target `2071` (`+0.0821`) sia `sae_dec_add` (`+0.0871`)**! Nel layer finale del SAE (collassato al 41.5% di latenti morti), un singolo latente arbitrario può produrre enorme leva sui logit.
- **Attenzione ai falsi positivi di `eff_ratio_peak`:** valori altissimi a `L04`/`L05` (`L05 strong_pol sae_dec_add`: `17.303`, `L05 neg sae_dec_add`: `14.778`, `L04 neg cav_add`: `14.578`, `L05 con sae_dec_add`: `13.200`, `L05 neg sae_latent_add`: `11.594`) derivano da denominatori `KL ≤ 0.0045` microscopici.
- **Ispezione qualitativa (`qual2_steering_stratified_examples.csv`, 24 righe):**
  - Tra i **12 casi `high_kl_flip_max`**, ben **9/12 hanno `has_concept = 0`** (3/3 off-target a `L02`!). Casi estremi a `L02`: `"I felt wonderful."` (`L02 neg +4.0`, `pos → neg`, `KL = 0.5112`), `"Was unapologetic and offered the 9 of us to sit at the bar for dinner!"` (`L02 con -4.0`, `neg → pos`, `KL = 0.2150`), `"We liked the place..."` (`L02 strong_pol +4.0`, `neu → pos`, `KL = 0.1207`). Notare che frasi ambigue vicino al bordo decisionale riappaiono più volte: `#138` (`"which really wasn't bad."`, 3× tra `L04`/`L05`), `#597` (`"So far I'm glad I did."`, 2×), `#209` (2×).
  - I **12 casi `resistant_median`** (`has_concept = 1`, zero flip) hanno `KL` mediana di **0.000207** (range `0.000012–0.009107`).

## 5. SAE, allineamento e ablazione/erasure (Step 8, 10)

### 5.1 Diagnostica SAE (`table4a_sae_diagnostics.csv`)

| Layer | `best_ep/stop_ep` | MSE | NMSE | `cos_sim` | `L0` (% su 3072) | `dead_frac` | `KL_vs_base` | `pred_agree` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| L02 | 8/8 | 0.05204 | 0.0882 | 0.9584 | 362.27 (11.79%) | 0.0000 | 0.00643 | 0.9383 |
| L04 | 5/8 | 0.07270 | 0.1082 | 0.9464 | 353.66 (11.51%) | 0.0020 | 0.00221 | 0.9683 |
| L05 | 5/8 | 0.05809 | 0.0449 | 0.9775 | 242.30 (7.89%) | **0.2178** | 0.00043 | 0.9783 |
| L06 | 2/6 | 0.01426 | 0.1383 | 0.9237 | 75.56 (2.46%) | **0.4154** | 0.00086 | 0.9733 |

- **Sparsità e stabilità nettamente peggiori rispetto a RoBERTa Base:** a `L02`/`L04` l'`L0` è pari all'**11.5–11.8%** dei 3072 latenti (~4.5× meno sparso di RoBERTa), mentre nei layer finali esplode la quota di **latenti morti** (**21.78%** a `L05`, **41.54%** a `L06`), con early-stop precocissimo a `L06` (`best_ep = 2/6`, `NMSE = 0.1383`, `cos_sim = 0.9237`). La fedeltà funzionale (`pred_agree`) resta comunque alta (`93.83%–97.83%`, `KL ≤ 0.00643`), probabilmente favorita dai gradienti piccoli e dalla confidenza modesta del modello.

### 5.2 Allineamento, zeroing e clamping (`table4b` + `raw_sae_causal.csv`)

| Layer | Concetto | Latent ID | AUC (shuf) | `cos_to_cav` | L1 Probe AUC (`nnz`) | `firing` | `zero_flip` (`rand`) | `clamp` (`flip`; `KL`) | `clamp` `(d_neg, d_neu, d_pos)` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| L02 | `has_negation` | 697 | 0.9807 (0.528) | 0.4902 | 0.9893 (30) | 0.7783 | 0.0217 (0.0003) | 9.43 (0.4917; 0.1788) | (+0.23, +0.33, -0.52) |
| L02 | `has_contrast` | 1030 | 0.9368 (0.463) | 0.1627 | 0.9809 (31) | 0.7300 | 0.0000 (0.0003) | 1.47 (0.0200; 0.0006) | (-0.02, +0.02, +0.00) |
| L02 | `has_strong_polarity` | 2858 | 0.8293 (0.526) | **0.0016** | 0.8322 (60) | 0.8750 | 0.0033 (0.0003) | 1.68 (0.0367; 0.0011) | (-0.02, -0.02, +0.04) |
| L04 | `has_negation` | 899 | **0.9898** (0.441) | 0.2795 | 0.9761 (27) | **0.9850** | **0.1167** (0.0003) | **11.64** (**0.5917**; **0.5298**) | (+0.64, +1.14, -1.56) |
| L04 | `has_contrast` | 1890 | 0.9335 (0.482) | 0.2999 | 0.9333 (38) | 0.7250 | 0.0000 (0.0000) | 2.75 (0.0300; 0.0007) | (-0.05, +0.06, -0.01) |
| L04 | `has_strong_polarity` | 2883 | 0.9059 (0.512) | 0.0901 | 0.9274 (48) | 0.7200 | 0.0017 (0.0000) | 2.58 (0.2117; 0.0475) | (-0.23, -0.24, +0.44) |
| L05 | `has_negation` | 1654 | 0.9824 (0.467) | 0.0977 | 0.9863 (22) | **1.0000** | 0.0183 (0.0003) | 8.89 (0.1133; 0.0147) | (+0.10, +0.15, -0.24) |
| L05 | `has_contrast` | 927 | 0.8753 (0.502) | 0.1912 | 0.9207 (50) | **0.9967** | 0.0017 (0.0000) | 5.51 (0.0300; 0.0015) | (-0.00, +0.08, -0.06) |
| L05 | `has_strong_polarity` | 1245 | 0.8650 (0.461) | 0.0602 | 0.9161 (38) | 0.2650 | 0.0000 (0.0000) | 2.20 (0.0317; 0.0009) | (-0.02, -0.05, +0.06) |
| L06 | `has_negation` | 1862 | 0.9638 (0.541) | 0.3434 | 0.9498 (8) | 0.8233 | 0.0050 (0.0000) | 1.88 (0.0683; 0.0046) | (+0.07, +0.08, -0.14) |
| L06 | `has_contrast` | 2071 | 0.6767 (0.497) | 0.0627 | 0.6745 (20) | 0.8317 | **0.0400** (0.0000) | 3.17 (0.0417; 0.0044) | (-0.08, +0.15, -0.06) |
| L06 | `has_strong_polarity` | 944 | 0.8353 (0.517) | 0.0630 | 0.8913 (13) | 0.7950 | 0.0033 (0.0000) | 1.79 (0.1200; 0.0076) | (-0.10, -0.08, +0.16) |

- **AUC elevata ma latenti quasi omnipresenti (non monosemantici):** un singolo latente raggiunge AUC **0.9638–0.9898** per `has_negation` su tutti i 4 layer, ma la `firing_freq` è altissima su 11/12 righe (`0.7200–1.0000`; unica eccezione `L05 has_strong_polarity` `1245` a `0.2650`). Spiccano **`L05` latente `1654` (`100.00%`)**, **`L05` latente `927` (`99.67%`)** e **`L04` latente `899` (`98.50%`)**: sono feature ad attivazione continua/biasate più che neuroni sparsi.
- **Disallineamento geometrico severo rispetto ai CAV:** `cos_to_cav` rimane tra **`0.0016`** (`L02 has_strong_polarity` `2858`, praticamente ortogonale!) e `0.4902` (`L02 has_negation` `697`), molto più basso di RoBERTa Base a `L03`.
- **Zeroing e clamping fortemente coerenti nel segno:**
  - **`has_negation`:** tutti e 4 i latenti mostrano in clamping la stessa firma (`d_neg > 0`, `d_neu > 0`, `d_pos < 0`). Il caso più spettacolare è **`L04` latente `899`**: `clamp_val = 11.64` ribalta il **59.17%** delle predizioni (`KL=0.5298`, `d_neu=+1.1424`, `d_neg=+0.6418`, `d_pos=−1.5636`), e persino il solo **zeroing** genera **`zero_flip = 0.1167`** contro `0.0003` random (**~389×**) con `zero_d_pos = +0.1346`.
  - **`has_strong_polarity`:** tutti e 4 i latenti sono coerentemente pro-`positive`, anti-`neutral`, anti-`negative` (`L04` `2883`: `clamp_flip = 21.17%`, `d_pos = +0.4437`; `L06` `944`: `12.00%`, `d_pos = +0.1640`).
  - **`has_contrast`:** clamping debole (2%–4.2%, sempre `d_neu > 0`), ma lo zeroing di `L06` `2071` raggiunge `0.0400` (vs `0.0000` random), pur con AUC modesta (`0.6767`).

### 5.3 Erasure / Ablazione e specificità `c=1` vs `c=0` (`table6_encoding_leverage_erasure.csv`)

> **BUG DA SEGNALARE NEL CODICE (`distilbert_reviewed_local.py`, riga 3834):** come in RoBERTa Base, la colonna `summary_label` assegna la stringa *hardcoded* `"rank-1 parity vs rand"` a **tutte** le 12 righe `SAE_wdec_rank1`, anche quando il lift supera di oltre **41–98 deviazioni standard** il controllo random (es. `L04 has_negation`: `lift=+0.2889`, `null_std=0.0069`, **z=+41.87**; `L02 has_negation`: **z=+43.61**; `L06 has_strong_polarity`: **z=+97.67**; `L06 has_contrast`: **z=+92.11**!). Non citare mai `summary_label` per le righe `SAE_wdec_rank1`; usare sempre i numeri grezzi (`flip_lift_vs_null`, `null_flip_std`, `c1`/`c0`).

| Layer | Concetto | Source | `ablation_flip` (`null`) | `lift_vs_null` | `kl_lift` | `Δacc_base` | `flip_c1` (`lift_c1`) | `flip_c0` (`lift_c0`) | `c1/c0` |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| L02 | `has_contrast` | `CAV` | 0.0133 (0.0061) | **+0.0073** | +0.0005 | -0.0067 | 0.0580 (+0.0551) | 0.0075 (+0.0011) | 7.73× |
| L02 | `has_contrast` | `SAE_latent_zero` | 0.0000 (0.0001) | **-0.0001** | -0.0000 | +0.0000 | 0.0000 (+0.0000) | 0.0000 (-0.0001) | — |
| L02 | `has_contrast` | `SAE_wdec_rank1` | 0.0050 (0.0061) | **-0.0011** | -0.0000 | -0.0017 | 0.0000 (-0.0029) | 0.0056 (-0.0008) | 0.00× |
| L02 | `has_negation` | `CAV` | 0.0767 (0.0061) | **+0.0706** | +0.0066 | -0.0067 | 0.2353 (+0.2252) | 0.0374 (+0.0324) | 6.29× |
| L02 | `has_negation` | `SAE_latent_zero` | 0.0217 (0.0004) | **+0.0212** | +0.0015 | +0.0033 | 0.0840 (+0.0835) | 0.0062 (+0.0058) | **13.55×** |
| L02 | `has_negation` | `SAE_wdec_rank1` | 0.1500 (0.0061) | **+0.1439** | +0.0284 | -0.0067 | 0.4118 (+0.4017) | 0.0852 (+0.0802) | 4.83× |
| L02 | `has_strong_polarity` | `CAV` | 0.0133 (0.0061) | **+0.0073** | +0.0004 | +0.0000 | 0.0000 (+0.0000) | 0.0143 (+0.0078) | 0.00× |
| L02 | `has_strong_polarity` | `SAE_latent_zero` | 0.0033 (0.0008) | **+0.0026** | +0.0001 | +0.0000 | 0.0000 (+0.0000) | 0.0036 (+0.0027) | 0.00× |
| L02 | `has_strong_polarity` | `SAE_wdec_rank1` | 0.0217 (0.0061) | **+0.0156** | +0.0011 | +0.0000 | 0.0000 (+0.0000) | 0.0233 (+0.0168) | 0.00× |
| L04 | `has_contrast` | `CAV` | 0.0033 (0.0044) | **-0.0011** | -0.0000 | -0.0033 | 0.0000 (-0.0024) | 0.0038 (-0.0009) | 0.00× |
| L04 | `has_contrast` | `SAE_latent_zero` | 0.0000 (0.0000) | **+0.0000** | +0.0000 | +0.0000 | 0.0000 (+0.0000) | 0.0000 (+0.0000) | — |
| L04 | `has_contrast` | `SAE_wdec_rank1` | 0.0067 (0.0044) | **+0.0023** | +0.0002 | +0.0000 | 0.0290 (+0.0266) | 0.0038 (-0.0009) | 7.63× |
| L04 | `has_negation` | `CAV` | 0.0283 (0.0044) | **+0.0239** | +0.0005 | +0.0017 | 0.0252 (+0.0171) | 0.0291 (+0.0256) | 0.87× |
| L04 | `has_negation` | `SAE_latent_zero` | 0.1167 (0.0024) | **+0.1142** | +0.0152 | -0.0033 | **0.3866** (+0.3838) | 0.0499 (+0.0475) | **7.75×** |
| L04 | `has_negation` | `SAE_wdec_rank1` | 0.2933 (0.0044) | **+0.2889** | +0.0742 | **-0.0517** | **0.6639** (+0.6557) | **0.2017** (+0.1982) | 3.29× |
| L04 | `has_strong_polarity` | `CAV` | 0.0017 (0.0044) | **-0.0027** | -0.0000 | -0.0017 | 0.0000 (+0.0000) | 0.0018 (-0.0029) | 0.00× |
| L04 | `has_strong_polarity` | `SAE_latent_zero` | 0.0017 (0.0000) | **+0.0017** | +0.0003 | -0.0017 | 0.0000 (+0.0000) | 0.0018 (+0.0018) | 0.00× |
| L04 | `has_strong_polarity` | `SAE_wdec_rank1` | 0.0933 (0.0044) | **+0.0889** | +0.0075 | -0.0117 | **0.0000** (+0.0000) | **0.1002** (+0.0955) | **0.00×** |
| L05 | `has_contrast` | `CAV` | 0.0017 (0.0027) | **-0.0010** | -0.0000 | -0.0017 | 0.0000 (-0.0005) | 0.0019 (-0.0011) | 0.00× |
| L05 | `has_contrast` | `SAE_latent_zero` | 0.0017 (0.0006) | **+0.0011** | +0.0000 | +0.0017 | 0.0000 (+0.0000) | 0.0019 (+0.0013) | 0.00× |
| L05 | `has_contrast` | `SAE_wdec_rank1` | 0.0667 (0.0027) | **+0.0640** | +0.0040 | -0.0017 | 0.1159 (+0.1155) | 0.0603 (+0.0573) | 1.92× |
| L05 | `has_negation` | `CAV` | 0.0017 (0.0027) | **-0.0010** | +0.0000 | -0.0017 | 0.0000 (-0.0070) | 0.0021 (+0.0005) | 0.00× |
| L05 | `has_negation` | `SAE_latent_zero` | 0.0183 (0.0061) | **+0.0122** | +0.0001 | +0.0050 | 0.0504 (+0.0482) | 0.0104 (+0.0033) | 4.85× |
| L05 | `has_negation` | `SAE_wdec_rank1` | 0.1933 (0.0027) | **+0.1907** | +0.0366 | -0.0283 | 0.2773 (+0.2703) | 0.1726 (+0.1710) | 1.61× |
| L05 | `has_strong_polarity` | `CAV` | 0.0000 (0.0027) | **-0.0027** | -0.0000 | +0.0000 | 0.0000 (+0.0000) | 0.0000 (-0.0029) | — |
| L05 | `has_strong_polarity` | `SAE_latent_zero` | 0.0000 (0.0000) | **+0.0000** | +0.0000 | +0.0000 | 0.0000 (+0.0000) | 0.0000 (+0.0000) | — |
| L05 | `has_strong_polarity` | `SAE_wdec_rank1` | 0.0050 (0.0027) | **+0.0023** | +0.0003 | -0.0017 | 0.0000 (+0.0000) | 0.0054 (+0.0025) | 0.00× |
| L06 | `has_contrast` | `CAV` | 0.0017 (0.0004) | **+0.0013** | -0.0000 | -0.0017 | 0.0000 (+0.0000) | 0.0019 (+0.0014) | 0.00× |
| L06 | `has_contrast` | `SAE_latent_zero` | 0.0400 (0.0066) | **+0.0334** | +0.0010 | -0.0150 | 0.0725 (+0.0628) | 0.0358 (+0.0296) | 2.03× |
| L06 | `has_contrast` | `SAE_wdec_rank1` | 0.0833 (0.0004) | **+0.0829** | +0.0097 | -0.0133 | 0.1884 (+0.1884) | 0.0697 (+0.0692) | 2.70× |
| L06 | `has_negation` | `CAV` | 0.0017 (0.0004) | **+0.0013** | +0.0000 | -0.0017 | 0.0000 (+0.0000) | 0.0021 (+0.0016) | 0.00× |
| L06 | `has_negation` | `SAE_latent_zero` | 0.0050 (0.0069) | **-0.0019** | -0.0004 | +0.0017 | 0.0252 (+0.0151) | 0.0000 (-0.0061) | ∞ |
| L06 | `has_negation` | `SAE_wdec_rank1` | 0.0633 (0.0004) | **+0.0629** | +0.0045 | -0.0100 | 0.1176 (+0.1176) | 0.0499 (+0.0494) | 2.36× |
| L06 | `has_strong_polarity` | `CAV` | 0.0000 (0.0004) | **-0.0004** | -0.0000 | +0.0000 | 0.0000 (+0.0000) | 0.0000 (-0.0004) | — |
| L06 | `has_strong_polarity` | `SAE_latent_zero` | 0.0033 (0.0027) | **+0.0007** | +0.0009 | +0.0000 | 0.0000 (+0.0000) | 0.0036 (+0.0007) | 0.00× |
| L06 | `has_strong_polarity` | `SAE_wdec_rank1` | 0.0883 (0.0004) | **+0.0879** | +0.0360 | -0.0067 | **0.0000** (+0.0000) | **0.0948** (+0.0944) | **0.00×** |

- **Confronto cruciale sulla specificità (`c=1` vs `c=0`):**
  - **`CAV` rank-1:** segnale netto solo a **`L02` `has_negation`** (`c1=0.2353` vs `c0=0.0374`, **6.29×**, `lift=+0.0706`). A `L04` `has_negation`, pur mantenendo `lift=+0.0239`, **perde completamente selettività** (`c1=0.0252` vs `c0=0.0291`, **0.87×**!). A `L05`–`L06` tutti i CAV sono inerti (`|lift| ≤ 0.0027`).
  - **`SAE_latent_zero`:** ancora una volta è l'intervento **più specifico**: **`L02` `has_negation`** (`697`, `c1=0.0840` vs `c0=0.0062`, **13.55×**), **`L04` `has_negation`** (`899`, `c1=0.3866` vs `c0=0.0499`, **7.75×**, `lift=+0.1142`, **z=+40.79**!) e `L05` `has_negation` (`1654`, `c1=0.0504` vs `c0=0.0104`, **4.85×**).
  - **`SAE_wdec_rank1`:** conferma l'enorme entanglement delle colonne del decoder (`L04 has_negation` `899`: `c1=66.39%`, **`c0=20.17%`**, `Δacc=−0.0517`; `L05 has_negation` `1654`: `c1=27.73%`, **`c0=17.26%`**, 1.61×, `Δacc=−0.0283`).
  - **Risultato clamoroso su `has_strong_polarity`:** in **tutte e 12 le righe** (tutti i 4 layer × tutti e 3 i metodi), **`ablation_flip_c1 = 0.0000`**! Anche nei casi di grande spinta in steering e ablazione globale (`L04 SAE_wdec_rank1`: `step9=+0.281`, `ablation_flip=0.0933`; `L06 SAE_wdec_rank1`: `step9=+0.212`, `ablation_flip=0.0883`), **il 100% dei flip in ablazione avviene su frasi *senza* il concetto (`c0=10.02%` e `c0=9.48%`)**!

## 6. Opinione sintetica (3 bullet)

- **Cosa regge solidamente:** la dissociazione tra **encoding lineare** e **uso causale** si conferma pienamente anche in un modello compatto, multilingue e poco accurato (43.87%): **`has_negation` a `L02` e `L04`** concentra la quasi totalità della leva causale reale (TCAV coerente, `5/6` flip minimal pairs, steering CAV `z=+8.67` a `L02`, zeroing SAE `13.55×` a `L02` e **`0.3866` vs `0.0499` / `7.75×` a `L04`**, clamping `59.17%` a `L04`), ma con una **firma semantica invertita rispetto a RoBERTa Base**: la negazione spinge fortemente verso **`neutral`** (oltre che contro `positive`). Al contrario, **`has_contrast`** conserva AUC `0.90–0.96` ovunque ma è quasi inerte (`0/6` flip minimal pairs, `0` steering Pareto `> 2σ`), e i **CAV a `L05`–`L06`** perdono ogni efficacia causale (`KL ≤ 0.0004`).
- **Dove il segnale è debole, confuso o ambiguo:** l'addestramento SAE di DistilBERT Base mostra chiari segnali di instabilità e sottodimensionamento della sparsità (`L0` fino all'**11.8%** a `L02`, **21.8%–41.5% di latenti morti** a `L05`–`L06`, `cos_to_cav` crollato fino a **`0.0016`**, `firing_freq` fino al **98.5%–100.0%**), e lo steering globale resta fortemente off-target (**9/12** `high_kl_flip_max` su `has_concept=0`, `3/3` a `L02`). Ancora più netto il caso di **`has_strong_polarity`**: **0% di flip `c=1` in tutte le 12 righe di `table6`**, anche quando la rimozione di `W_dec` ribalta il ~9–10% delle frasi *senza* il concetto.
- **Sorprese e anomalie da portare nell'analisi cross-modello:** (1) **`test_R2 > test_R1`** (`0.4597` vs `0.4344`), opposto a RoBERTa Base; (2) **negazione e contrasto fortemente pro-`neutral`** in TCAV, minimal pairs, steering e clamping — in netto contrasto con la spinta pro-`negative` di RoBERTa Base; (3) il **controllo random `L06 has_contrast` latente `2238` (`+0.0971`)**, che batte il latente target `2071` (`+0.0821`) e `sae_dec_add` (`+0.0871`); (4) il paradosso estremo di **`L04`/`L06 has_strong_polarity SAE_wdec_rank1`** (`step9 = +0.281/+0.212`, ma **`ablation_flip_c1 = 0.0000`** con `c0 = 10.0%/9.5%`); (5) lo stesso bug di `summary_label` hardcoded (`"rank-1 parity vs rand"`) alla riga 3834 di `distilbert_reviewed_local.py`, da ignorare categoricamente. **Candidati top per il report:** `L02`/`L04 has_negation` (convergenza causale + shift verso `neutral` cross-modello), `L04`/`L06 has_strong_polarity` (100% effetto collaterale `c=0` in erasure) e `L06 has_contrast` latente random `2238` (monito sull'instabilità dei SAE finali).