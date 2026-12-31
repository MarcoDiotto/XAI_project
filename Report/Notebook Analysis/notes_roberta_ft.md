# Notes — RoBERTa-FT (`roberta_dynasent_ft_5070/final_model`)

> **Fonti dati:** 17 CSV esportati dallo Step 11 (`table1`–`table6`, `raw_tcav`, `raw_sae_causal`, `raw_layer_probing`, `raw_dose_response`, `qual2_steering_stratified_examples`), verificati con zero valori mancanti su 16/17 file (unici `NaN` attesi: **22** in `table5b_dose_response_summary.csv` — `21` in `eff_ratio_peak` e `1` in `spearman_abs_alpha_kl` per `L12 has_strong_polarity matched_latent_ctrl`, latente `3280`, con `max_kl_div = 0.0`). Metadati di codice verificati in `roberta_reviewed_local_finetuned_model.py` e `roberta_full_nb_from_finetuning_final.py`.

## 1. Metadati e baseline (Step 1)

- **Checkpoint:** `Finetuned Models/roberta_dynasent_ft_5070/final_model` (12 layer, 3 classi: `negative`, `neutral`, `positive`), fine-tuning su DynaSent a partire da `cardiffnlp/twitter-roberta-base-sentiment-latest`.
- **Target layers (`table1_target_layers.csv`):** `L03` (idx 2, profondità 0.2500), `L07` (idx 6, 0.5833), `L12` (idx 11, 1.0000).
- **Setup campionamento (`SEED=42`):** `val_sub_df` = 300 frasi (Step 6 Pareto sweep), `eval_df` = 600 frasi dal test set (Step 3/7/8/9/10; **accuracy baseline su `eval_df` = 0.7833**, verificata da `ablation_acc − delta_acc_vs_base` in `table6`, `+0.0067` rispetto a `test_overall`).
- **Prevalenza concetti in `eval_df` (n=600):** `has_negation` 119/600 (19.83%), `has_contrast` 69/600 (11.50%), `has_strong_polarity` 41/600 (6.83%).
- **`SAE_CONFIG` (`roberta_reviewed_local_finetuned_model.py` + `table4a`):** `expansion_factor=8` (`d_hidden=6144`), `l1_coeff=5e-4`, `lr=3e-4`, `batch_size=512`, `epochs=20`, `max_tokens_per_layer=100000`, `center_activations=True`.
- **Griglie intervento:** `ALPHA_GRID = [-4, -2, -1, 1, 2, 4]` (Step 6, `PARETO_Q=0.90`); `DOSE_GRID = [-4, -2, -1, -0.5, 0.5, 1, 2, 4]` (Step 9).
- **Dataset ternario filtrato (`table1_concept_prevalence.csv`):** **102,193 frasi totali** (`train_all` 93,553 + `val_all` 4,320 + `test_all` 4,320) — confermata la stessa discrepanza rispetto alla bozza di Methodology (~121,000).
  - Sbilanciamento train: `train_R1` 56.00% neutre / 17.42% neg / 26.58% pos; `train_R2` 18.74% neutre / 35.05% neg / 46.22% pos. `val` e `test` sono bilanciati al 33.33% per classe.
  - `has_strong_polarity` in Round 2 vs Round 1: train 18.83% vs 3.91% (**4.82×**), test 15.56% vs 4.78% (**3.26×**).

| Split | n_samples | Accuracy | Δ vs Base | Macro-F1 | Δ vs Base |
| --- | ---: | ---: | ---: | ---: | ---: |
| `test_overall` | 4,320 | 0.7766 | +0.1250 | 0.7744 | +0.1249 |
| `test_R1` | 3,600 | 0.7975 | +0.1364 | 0.7947 | +0.1353 |
| `test_R2` | 720 | 0.6722 | +0.0680 | 0.6705 | +0.0675 |

- Gap `test_R1 − test_R2`: **+0.1253** accuracy, **+0.1242** Macro-F1 (più che **raddoppiato** rispetto a RoBERTa Base: `+0.0569` / `+0.0564`). Il fine-tuning guadagna il doppio su R1 rispetto al Round 2 avversariale.
- **Linear probing su tutti i 12 layer (`raw_layer_probing.csv`):** crescita da `L01` (media 0.7806, `+0.0053` vs Base) al picco a **`L10`** (media **0.8998**, **`+0.0331`** vs Base; neg 0.9011, neu 0.9148; pos raggiunge il massimo a `L11` con 0.8871). Media ai layer target: `L03` 0.8148 (`+0.0057`), `L07` 0.8782 (`+0.0266`), `L12` 0.8936 (`+0.0338`).

## 2. Encoding, TCAV e controlli (Step 2–4)

### 2.1 Separabilità CAV, selectivity e controllo length-matched (`table2a_cav_selectivity_length.csv`)
| Layer | Concetto | ROC-AUC | AUC Shuffled (std) | Selectivity | `cav_cos` (std vs LM) | `std_auc` | `lm_auc` | ΔAUC (std−LM) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| L03 | `has_negation` | 0.9936 | 0.4987 (0.0088) | 0.4949 | 0.7491 | 0.9935 | 0.9937 | -0.0002 |
| L07 | `has_negation` | 0.9803 | 0.4980 (0.0089) | 0.4823 | 0.5915 | 0.9830 | 0.9673 | +0.0157 |
| L12 | `has_negation` | 0.8895 | 0.4994 (0.0087) | 0.3902 | 0.3489 | 0.9037 | 0.8609 | +0.0428 |
| L03 | `has_contrast` | 0.9655 | 0.4961 (0.0152) | 0.4694 | 0.6892 | 0.9639 | 0.9544 | +0.0095 |
| L07 | `has_contrast` | 0.9499 | 0.4977 (0.0123) | 0.4522 | 0.5700 | 0.9674 | 0.9490 | +0.0184 |
| L12 | `has_contrast` | 0.8114 | 0.4981 (0.0142) | 0.3133 | 0.2908 | 0.8088 | 0.8332 | -0.0244 |
| L03 | `has_strong_polarity` | 0.9482 | 0.5008 (0.0196) | 0.4475 | 0.5634 | 0.9699 | 0.9656 | +0.0043 |
| L07 | `has_strong_polarity` | 0.9100 | 0.5038 (0.0180) | 0.4062 | 0.4613 | 0.9404 | 0.9409 | -0.0005 |
| L12 | `has_strong_polarity` | 0.9009 | 0.5008 (0.0199) | 0.4001 | 0.2982 | 0.9099 | 0.8983 | +0.0116 |

- Separabilità alta ai layer iniziali/medi, ma in calo netto a `L12` rispetto a Base: media ROC-AUC **`L03` 0.9691** (vs Base 0.9676) → **`L07` 0.9467** (vs 0.9617) → **`L12` 0.8673** (vs 0.9352, **−0.0679**). Differenze di lunghezza minime (`len_pos−len_neg` da +0.71 a +1.12 parole).
- Decodabilità ancora robusta al length-matching (`|ΔAUC| ≤ 0.0428`), ma **rotazione geometrica ancora più marcata che in Base**: `cav_cos` scende da `0.5634–0.7491` (media `0.6672` a `L03`) a `0.4613–0.5915` (media `0.5409` a `L07`) fino a **`0.2908–0.3489`** (media `0.3126` a `L12`). Il fine-tuning sembra comprimere la geometria di `L12` verso lo spazio di decisione del task, attenuando le direzioni concettuali pure.

### 2.2 TCAV (`raw_tcav.csv`) e controlli lessicali (`table2b_lexical_controls_by_class.csv`)
- **Significatività TCAV vs 30 CAV shuffled:** **21/27 test significativi** sia raw che dopo Benjamini–Hochberg FDR (`q < 0.05`; in Base erano 25/27). I 6 non significativi (FDR):
  - `L03 has_negation negative` (`tcav_frac>0 = 0.5000`, `q = 0.9185`)
  - `L07 has_negation negative` (`0.5211`, `q = 0.1148`)
  - `L03 has_contrast positive` (`0.4903`, `q = 0.6415`)
  - `L03 has_strong_polarity negative` (`0.4895`, `q = 0.4632`)
  - `L07 has_strong_polarity positive` (`0.5680`, `q = 0.1842`)
  - `L12 has_strong_polarity positive` (`0.4709`, `q = 0.0677`)
- **Magnitudo del gradiente (`|mean_deriv|`) per layer:** `L03` media 0.00188 (max 0.00440), `L07` media 0.00182 (max 0.00404 — **~2.7× più piccola** di Base), `L12` media **0.00043** (max 0.00090 — **4.21× più piccola** di `L07`). Anche qui la varianza dei random control esplode a `L12` (`rnd_std = 0.3948–0.4793` contro `0.0914–0.1598` a `L03` e `0.1841–0.2617` a `L07`), producendo collassi binari a `0.0000` o `1.0000`.
- **Effetti direzionali principali:**
  - `has_negation`: nettamente **anti-`neutral`** ovunque (`L03` 0.1667, `L07` 0.3088, `L12` 0.0000); anti-`positive` da `L07` (0.3447) a `L12` (0.0437); pro-`negative` statisticamente significativo solo a `L12` (1.0000, mentre a `L03`–`L07` è ~0.50–0.52).
  - `has_strong_polarity`: chiaramente **anti-`neutral`** (`L03` 0.2451, `L07` 0.1127, `L12` 0.0000), pro-`positive` a `L03` (0.7621) e pro-`negative` a `L07` (0.6789) / `L12` (0.9579).
  - `has_contrast`: misto/instabile a `L03`–`L07` (`L07 positive = 0.8641`, `neutral = 0.1814`), collassa a **`1.0000` su tutte e 3 le classi a `L12`** (derivate minuscole `0.00033–0.00090`).
- **Controllo filler lessicali neutri:** `lex_ctrl_auc` = **0.9813** (`L03`), **0.9174** (`L07`), **0.7682** (`L12`). `lex_ctrl_tcav>0` molto marcati a `L12` (`neg 0.9381`, `neu 0.0061`, `pos 1.0000`) e `L07 pos 0.8661` (`L03`: `neg 0.3451`, `neu 0.6159`, `pos 0.3386`; `L07`: `neg 0.3363`, `neu 0.4207`). I CAV reali differiscono dal controllo filler su **26/27** righe (paired, `p<0.05`; unico non sig: `L03 has_contrast negative`, `p=0.14978`; 23/27 Welch), con scarti medi `|real−ctrl|` pari a `L03` 0.2422, `L07` 0.2167, `L12` 0.2964.
- **Controllo length-matched (`std` vs `lm`):** significativo su **25/27** righe (paired, `p<0.05`; non sig: `L03 has_contrast neutral` `p=0.11141`, `L07 has_strong_polarity positive` `p=0.43178`; 18/27 Welch). Scarti medi `|std−lm|` molto più contenuti a `L12` rispetto a Base (`0.1806` vs `0.4494`), `L03` 0.0672, `L07` 0.1208. Le **3 inversioni `|Δ| ≥ 0.30`** riguardano tutte `has_contrast`: `L07 positive` (`0.8641→0.4854`), `L12 negative` (**`1.0000→0.0579`**, `Δ=+0.9421`), `L12 positive` (`1.0000→0.6311`).

## 3. Minimal pairs manuali (Step 5, `table3_minimal_pairs_all18.csv`)

- **Totale flip di predizione:** **6/18** (`5/6` per `has_negation`, `1/6` per `has_strong_polarity`, **`0/6` per `has_contrast`**; in Base erano `7/18`: `4/6`, `3/6`, `0/6`).

| Concetto | Edit | Flip | Mean max `|Δlogit|` | Mean L1 `Δlogit` | Trend osservato |
| --- | --- | ---: | ---: | ---: | --- |
| `has_negation` | removal | 3/3 | 4.616 | 9.715 | Sempre enorme `d_neg < 0` (−4.008 a −5.021) e `d_pos > 0` (+2.949 a +5.002) |
| `has_negation` | addition | 2/3 | 4.711 | 9.641 | Sempre enorme `d_neg > 0` (+3.562 a +5.729) e `d_pos < 0` (−2.766 a −5.906); `#3601` resta `neutral` |
| `has_strong_polarity` | removal | 0/3 | 0.954 | 1.933 | Sempre `d_neu > 0` (+0.256 a +1.430); `#3850`/`#3904` partivano già `negative` |
| `has_strong_polarity` | addition | 1/3 | 2.555 | 5.056 | Sempre `d_neu < 0` (−1.216 a −4.214), `d_neg > 0` (+0.808 a +3.667), `d_pos > 0` (+0.425 a +1.190); unico flip `#3641` (`neu→neg`) |
| `has_contrast` | removal | 0/3 | 0.309 | 0.610 | Logit quasi immobili (max 0.490) |
| `has_contrast` | addition | 0/3 | 1.237 | 2.374 | Nessun flip, ma spinta negativa raddoppiata vs Base (0.648→1.237): `d_neg` +0.175 a +1.515, `d_pos` −0.022 a −1.962 |

- **Effetto del fine-tuning:** la sensibilità lessicale a **`has_negation`** si amplifica nettamente (`mean max |Δlogit|` da ~3.23–3.38 a **~4.62–4.71**, `L1` quasi **10**), mentre **`has_strong_polarity`** diventa molto meno incline a ribaltare la classe (`3/6 → 1/6`). `has_contrast` resta `0/6` flip, pur mostrando un lieve bias pro-`negative` più marcato in aggiunta (`#3621` `d_neg=+1.515`, `#3633` `d_neg=+1.375, d_pos=−1.962`).

## 4. Steering additivo, Pareto e dose-response (Step 6, 7, 9)

### 4.1 Selezione Pareto e held-out test (`table5a_pareto_heldout_steering.csv`)
- **Stato selezione:** 15/18 `pareto_q_ok`, **3/18 `non_positive_delta_fallback`** (`L03 contrast +α`, `L12 contrast +α`, `L12 strong_pol +α`).
- **Distribuzione `|α|` scelti:** `1.0` in 6 casi, `2.0` in 4 casi, `4.0` in 8 casi.
- **Esiti held-out:** **10/18** con `test_flip_lift > 0`, ma **solo `1/18` oltre `2 × test_rnd_flip_std`** (contro **5/18** in Base!): lo steering lineare globale con CAV diventa molto meno efficace dopo il fine-tuning.

| Layer | Concetto | Dir | `α` | Status | `flip` | `rnd_flip` | `flip_lift` | `z` (`lift/std`) | `KL` (`rnd_KL`) | Shift logit `(d_neg, d_neu, d_pos)` |
| --- | --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |
| L03 | `has_negation` | `+alpha` | +4.0 | ok | 0.1583 | 0.0751 | **+0.0832** | **+4.27** | 0.1254 (0.0390) | (+0.03, -0.12, +0.09) |
| L07 | `has_negation` | `+alpha` | +4.0 | ok | 0.0783 | 0.0500 | **+0.0283** | +1.83 | 0.0301 (0.0179) | (+0.25, +0.01, -0.29) |
| L03 | `has_negation` | `-alpha` | -4.0 | ok | 0.0950 | 0.0764 | **+0.0186** | +0.81 | 0.0722 (0.0439) | (-0.08, +0.34, -0.27) |
| L03 | `has_strong_polarity` | `-alpha` | -4.0 | ok | 0.0900 | 0.0764 | **+0.0136** | +0.59 | 0.0605 (0.0439) | (-0.00, +0.33, -0.34) |
| L07 | `has_strong_polarity` | `-alpha` | -2.0 | ok | 0.0267 | 0.0225 | **+0.0042** | +0.55 | 0.0045 (0.0046) | (-0.01, +0.12, -0.08) |
| L12 | `has_strong_polarity` | `-alpha` | -2.0 | ok | 0.0067 | 0.0025 | **+0.0042** | +1.56 | 0.0000 (0.0001) | (-0.01, +0.03, +0.00) |
| L07 | `has_contrast` | `+alpha` | +4.0 | ok | 0.0533 | 0.0500 | **+0.0033** | +0.21 | 0.0235 (0.0179) | (-0.15, -0.09, +0.31) |
| L12 | `has_negation` | `-alpha` | -4.0 | ok | 0.0067 | 0.0046 | **+0.0021** | +0.58 | 0.0001 (0.0003) | (-0.01, +0.02, +0.02) |

- Gli altri 10 casi hanno `test_flip_lift` compreso tra `−0.0075` e `+0.0013` (`8` negativi; tutti e 6 i casi `L12` restano con `KL ≤ 0.0001`).
- **Nota tecnica minore (identica a Base):** `test_rnd_flip` in `table5a` differisce leggermente da `rnd_flip` in `raw_dose_response.csv` su tutte le 18 righe (max `|Δ| = 0.0024`), pur con `flip_rate` e `KL` perfettamente identici (`max |Δ| = 0.0`).

### 4.2 Dose-response: CAV vs SAE decoder vs SAE active latent (`table5b_dose_response_summary.csv`, `raw_dose_response.csv`)
| Layer | Concetto | `cav_add` max lift (α; KL; ρ) | `sae_dec_add` max lift (α; KL; ρ) | `sae_latent_add` max lift (α; ρ) | `matched_ctrl` max lift |
| --- | --- | --- | --- | --- | ---: |
| L03 | `has_contrast` | +0.0000 (+0.5; 0.000; -0.8) | +0.0091 (+4.0; 0.045; -0.4) | -0.0061 (-0.5; -1.0) | -0.0050 |
| L03 | `has_negation` | +0.0808 (+4.0; 0.125; +1.0) | +0.1158 (+4.0; 0.188; +1.0) | -0.0033 (+0.5; -1.0) | -0.0033 |
| L03 | `has_strong_polarity` | +0.0192 (-2.0; 0.016; +0.4) | +0.1306 (-4.0; 0.212; +1.0) | -0.0011 (-0.5; -1.0) | -0.0044 |
| L07 | `has_contrast` | +0.0048 (-2.0; 0.005; +0.0) | +0.0094 (+4.0; 0.046; +1.0) | -0.0049 (-0.5; -1.0) | -0.0033 |
| L07 | `has_negation` | +0.0261 (+4.0; 0.030; +0.8) | **+0.2328** (+4.0; 0.309; +1.0) | **+0.0444** (+4.0; +0.8) | -0.0016 |
| L07 | `has_strong_polarity` | +0.0061 (+4.0; 0.016; +0.2) | +0.1144 (+4.0; 0.150; +1.0) | +0.0000 (+0.5; -1.0) | -0.0016 |
| L12 | `has_contrast` | +0.0003 (+1.0; 0.000; -0.8) | +0.0092 (+2.0; 0.000; +1.0) | +0.0075 (+2.0; -0.4) | +0.0037 |
| L12 | `has_negation` | +0.0024 (-4.0; 0.000; -0.8) | **+0.0753** (+4.0; 0.035; +1.0) | **+0.0753** (+4.0; +1.0) | +0.0042 |
| L12 | `has_strong_polarity` | +0.0043 (-2.0; 0.000; +0.6) | +0.0973 (-4.0; 0.038; +1.0) | +0.0012 (+0.5; -1.0) | -0.0005 |

- **Confronto metodi (media `max_flip_lift` su 9 celle):** `sae_dec_add` **+0.0882** (`+2.9%` vs Base `+0.0857`) >> `cav_add` **+0.0160** (**−69.8%** vs Base `+0.0529`!) > `sae_latent_add` **+0.0126** > `matched_latent_ctrl` **−0.0013**. In particolare, il picco CAV di Base (`L07 has_strong_polarity`: `+0.1917`) collassa a **`+0.0061`**.
- **Picco assoluto:** `L07 has_negation sae_dec_add` (latente `5754`) a `α=+4.0` → **`flip_lift = +0.2328`**, `flip_rate = 0.2850`, `KL = 0.3094`, con forte shift pro-`negative` (`d_neg = +1.640, d_neu = −0.790, d_pos = −0.900`).
- **Stesso bias semantico di `has_strong_polarity` su tutti e 3 i layer:** per `sae_dec_add` (`5803` a `L03`, `3950` a `L07`, `6060` a `L12`), `α=+4.0` spinge sempre fortemente **pro-`positive` / anti-`neutral`** (`L03`: `d_pos=+0.587, d_neu=−0.340`; `L07`: `+0.799 / −0.692`; `L12`: `+0.485 / −0.554`) e `α=−4.0` l'opposto, con `d_neg` sempre quasi fermo (`|d_neg| ≤ 0.172`). Nessuna "magnitudo neutra" neppure dopo fine-tuning.
- **Perturbazione asimmetrica ad alta dose su `L03 has_negation sae_dec_add`:** tra `α=+0.5` e `+2.0`, `d_neg` cresce monotonamente (`+0.025 → +0.050 → +0.095`), ma a `α=+4.0` (nonostante `flip_rate = 0.1933` e `KL = 0.1875`) i logit medi collassano quasi a zero (`d_neg=+0.023, d_neu=−0.006, d_pos=+0.007`), indice di effetti bidirezionali fuori distribuzione.
- **Scoperta chiave su `sae_latent_add`:** diversamente da Base, emergono **due latenti di negazione attivamente manovrabili**:
  - **`L12 has_negation` latente `3089`** (`firing_freq = 99.67%`!): `sae_latent_add` raggiunge **`+0.0753`** (`KL = 0.0344`, `ρ = +1.0`, `eff_ratio = 2.189`) — **identico al decimale** a `sae_dec_add` (`+0.0753`, `KL = 0.0348`, `eff_ratio = 2.164`) — con shift pulitamente antisimmetrico (`−4`: `d_neg=−0.425`; `+4`: `d_neg=+0.498`).
  - **`L07 has_negation` latente `5754`** (`firing_freq = 85.67%`): **`+0.0444`** (`KL = 0.0613`, `ρ = +0.8`, `eff_ratio = 0.724`, `d_neg=+0.511` a `+4.0`).
  - Negli altri casi `sae_latent_add` e `matched_latent_ctrl` restano con `Spearman = −1.0` perché agiscono sui soli token attivi (es. `L03 has_negation` latente `2707`: `flip_rate 0.0033 → 0.0333`) mentre `rnd_flip` su *tutti* i token non-padding sale molto più rapidamente (`0.0067 → 0.0775`).
- **Ispezione qualitativa (`qual2_steering_stratified_examples.csv`):**
  - Anche qui **8/9 casi `high_kl_flip_max` hanno `has_concept = 0`** (es. `L03 strong_pol -4.0` `#186`, `KL=2.1440`, `pos→neg`; `L07 contrast -4.0` `#280`, `KL=1.0110`, `pos→neg`; `L07 negation +4.0` `#403`, `KL=0.8188`, `pos→neg`).
  - **Unica eccezione con `has_concept = 1`, che è anche il picco KL assoluto:** `L03 has_negation -4.0`, `#255` (`"the only time I did not like it was when we ordered it on New Year's Eve."`, `gold=negative`, `pred_before=positive → pred_after=negative`, **`KL = 3.2959`**, `d_neg=+3.02, d_pos=−3.39`): paradossalmente la spinta `−α` ha *corretto* la classificazione iniziale.
  - I **9 casi `resistant_median`** (`has_concept=1`, nessun flip) hanno `KL` mediana di **0.000079** (range `0.000003–0.031527`).

## 5. SAE, allineamento e ablazione/erasure (Step 8, 10)

### 5.1 Diagnostica SAE (`table4a_sae_diagnostics.csv`)
| Layer | `best_ep/stop_ep` | MSE | NMSE | `cos_sim` | `L0` (% su 6144) | `dead_frac` | `KL_vs_base` | `pred_agree` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| L03 | 20/20 | 0.03009 | 0.0477 | 0.9757 | 159.11 (2.59%) | 0.0010 | 0.03768 | **0.9317** |
| L07 | 8/12 | 0.04855 | 0.0580 | 0.9705 | 219.52 (3.57%) | 0.0184 | 0.03348 | **0.9267** |
| L12 | 7/11 | 0.05584 | 0.0889 | 0.9555 | 216.43 (3.52%) | 0.0008 | 0.00186 | **0.9850** |

- Rispetto a Base, la **`pred_agreement` migliora su tutti e 3 i layer** (`L03` `+0.0234`, `L07` `+0.0234`, `L12` `+0.0100`) e i **dead latent calano nettamente** (`L07`: `0.0500→0.0184`, `L12`: `0.0360→0.0008`). Tuttavia gli SAE usano attivazioni sensibilmente **meno sparse** (`L0` sale a `2.59–3.57%` contro `2.29–2.80%` di Base) e la ricostruzione a `L12` peggiora leggermente (`NMSE 0.0620 → 0.0889`, `cos_sim 0.9696 → 0.9555`).

### 5.2 Allineamento, zeroing e clamping (`table4b` + `raw_sae_causal.csv`)
| Layer | Concetto | Latent ID | AUC (shuf) | `cos_to_cav` | L1 Probe AUC (`nnz`) | `firing` | `zero_flip` (`rand`) | `clamp` (`flip`; `KL`) | `clamp` `(d_neg, d_neu, d_pos)` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| L03 | `has_negation` | 2707 | **0.9984** (0.543) | 0.5986 | 0.9994 (14) | 0.6667 | 0.0183 (0.0000) | 9.28 (0.4467; 0.7332) | (+0.88, +0.37, -1.20) |
| L03 | `has_contrast` | 4780 | 0.9015 (0.495) | 0.6378 | 0.9912 (20) | 0.3200 | 0.0000 (0.0003) | 3.48 (0.0683; 0.0308) | (-0.08, +0.20, -0.14) |
| L03 | `has_strong_polarity` | 5803 | 0.9543 (0.496) | 0.3012 | 0.9995 (38) | 0.7550 | 0.0083 (0.0000) | 2.85 (0.1267; 0.1290) | (-0.14, -0.26, +0.46) |
| L07 | `has_negation` | 5754 | 0.9876 (0.425) | 0.4522 | 0.9772 (35) | 0.8567 | 0.0267 (0.0000) | 6.03 (0.4967; 0.7713) | (+2.36, -1.10, -1.33) |
| L07 | `has_contrast` | 2735 | 0.9100 (0.485) | 0.5360 | 0.9615 (31) | 0.5150 | 0.0000 (0.0000) | 4.20 (0.0633; 0.0500) | (+0.01, -0.27, +0.24) |
| L07 | `has_strong_polarity` | 3950 | 0.8987 (0.461) | 0.1651 | 0.9650 (49) | 0.8317 | 0.0050 (0.0000) | 3.36 (0.1300; 0.1013) | (-0.08, -0.57, +0.66) |
| L12 | `has_negation` | **3089** | 0.7797 (0.387) | 0.0671 | 0.7923 (90) | **0.9967** | **0.1450** (0.0000) | **14.36** (0.1567; 0.1631) | (+1.69, -0.86, -0.90) |
| L12 | `has_contrast` | 2950 | 0.7046 (0.543) | 0.1363 | 0.7652 (59) | 0.8983 | 0.0000 (0.0000) | 2.33 (0.0117; 0.0004) | (-0.06, +0.04, -0.02) |
| L12 | `has_strong_polarity` | 6060 | 0.8286 (0.427) | 0.0323 | 0.9473 (41) | 0.3267 | 0.0000 (0.0000) | 4.30 (0.0883; 0.0443) | (+0.05, -0.54, +0.49) |

- Verificata identità numerica esatta tra `table4b` e `raw_sae_causal` su tutte le metriche `clamp_*` e tra `raw_sae_causal.zero_flip` e `table6.ablation_flip` (`SAE_latent_zero`).
- **Il caso eclatante `L12 has_negation` latente `3089`:** AUC mediocre (`0.7797`, `cos_to_cav = 0.0671`, sonda L1 con 90 nnz e AUC `0.7923`), MA **attivo sul 99.67% delle frasi** con attivazione estrema (`clamp_val = 14.36`) e **`zero_flip = 0.1450`** (vs `0.0000`, `zero_d_pos = +0.4408`). Non è un rivelatore sparso e puro di negazione: agisce piuttosto come **un canale quasi-globale pro-`negative` all'ultimo layer** che correla moderatamente con la negazione.
- **Clamping direzionale molto più pulito che in Base su `has_negation`:** sia `L03` (`2707`: `44.67%` flip, `d_neg=+0.88, d_pos=−1.20`) sia soprattutto `L07` (`5754`: `49.67%` flip, `d_neg=+2.36, d_neu=−1.10, d_pos=−1.33`) spingono coerentemente verso `negative`. Su `has_strong_polarity` tutti e tre i latenti (`5803`, `3950`, `6060`) spingono sempre `d_pos > 0, d_neu < 0`.

### 5.3 Erasure / Ablazione e specificità `c=1` vs `c=0` (`table6_encoding_leverage_erasure.csv`)
> **BUG CONFERMATO NEL CODICE (`roberta_reviewed_local_finetuned_model.py`, riga 3842):** anche qui `summary_label` assegna la stringa *hardcoded* `"rank-1 parity vs rand"` a **tutte** le 9 righe `SAE_wdec_rank1`, inclusa `L12 has_negation` (**`z = +144.31`**) e `L07 has_negation` (**`z = +47.12`**)! Inoltre, la soglia `z_lift > 0.02` classifica `L03 has_negation SAE_latent_zero` come `"latent ablation ~ ctrl"` nonostante `z = +22.25` e `c1/c0 = ∞×`! Non citare mai `summary_label` per `SAE_wdec_rank1` (e trattarla con cautela anche per `SAE_latent_zero`).

| Layer | Concetto | Source | `ablation_flip` (`null`) | `lift_vs_null` (`z`) | `kl_lift` | `Δacc_base` | `flip_c1` (`lift_c1`) | `flip_c0` (`lift_c0`) | `c1/c0` |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| L03 | `has_contrast` | `CAV` | 0.0083 (0.0082) | +0.0001 (+0.01) | +0.0000 | -0.0033 | 0.0000 (-0.0014) | 0.0094 (+0.0003) | 0.00× |
| L03 | `has_contrast` | `SAE_latent_zero` | 0.0000 (0.0000) | +0.0000 (—) | +0.0012 | +0.0000 | 0.0000 (+0.0000) | 0.0000 (+0.0000) | — |
| L03 | `has_contrast` | `SAE_wdec_rank1` | 0.0400 (0.0082) | +0.0318 (+4.75) | +0.0166 | +0.0100 | 0.0145 (+0.0130) | 0.0433 (+0.0342) | 0.33× |
| L03 | `has_negation` | `CAV` | 0.0200 (0.0082) | +0.0118 (+1.76) | +0.0042 | -0.0017 | 0.0672 (+0.0518) | 0.0083 (+0.0019) | **8.10×** |
| L03 | `has_negation` | `SAE_latent_zero` | 0.0183 (0.0006) | +0.0178 (+22.25) | +0.0130 | +0.0000 | **0.0924** (+0.0919) | **0.0000** (-0.0006) | **∞×** |
| L03 | `has_negation` | `SAE_wdec_rank1` | 0.2217 (0.0082) | +0.2134 (+31.85) | +0.3782 | -0.1150 | 0.4034 (+0.3880) | 0.1767 (+0.1703) | 2.28× |
| L03 | `has_strong_polarity` | `CAV` | 0.0133 (0.0082) | +0.0051 (+0.76) | +0.0003 | -0.0017 | 0.0000 (+0.0000) | 0.0143 (+0.0055) | 0.00× |
| L03 | `has_strong_polarity` | `SAE_latent_zero` | 0.0083 (0.0007) | +0.0077 (+7.00) | +0.0010 | +0.0050 | 0.0244 (+0.0244) | 0.0072 (+0.0064) | 3.39× |
| L03 | `has_strong_polarity` | `SAE_wdec_rank1` | 0.1633 (0.0082) | +0.1551 (+23.15) | +0.1486 | -0.0483 | 0.2195 (+0.2195) | 0.1592 (+0.1504) | 1.38× |
| L07 | `has_contrast` | `CAV` | 0.0033 (0.0058) | -0.0024 (-0.49) | -0.0001 | +0.0000 | 0.0000 (+0.0000) | 0.0038 (-0.0028) | 0.00× |
| L07 | `has_contrast` | `SAE_latent_zero` | 0.0000 (0.0002) | -0.0002 (-0.33) | +0.0004 | +0.0000 | 0.0000 (+0.0000) | 0.0000 (-0.0003) | — |
| L07 | `has_contrast` | `SAE_wdec_rank1` | 0.0483 (0.0058) | +0.0426 (+8.69) | +0.0169 | -0.0050 | 0.0580 (+0.0580) | 0.0471 (+0.0406) | 1.23× |
| L07 | `has_negation` | `CAV` | 0.0050 (0.0058) | -0.0008 (-0.16) | +0.0002 | +0.0017 | 0.0084 (-0.0014) | 0.0042 (-0.0006) | 2.00× |
| L07 | `has_negation` | `SAE_latent_zero` | 0.0267 (0.0006) | +0.0261 (+32.63) | +0.0108 | -0.0067 | **0.1092** (+0.1070) | **0.0062** (+0.0061) | **17.61×** |
| L07 | `has_negation` | `SAE_wdec_rank1` | 0.2367 (0.0058) | +0.2309 (+47.12) | +0.4015 | -0.1233 | 0.4202 (+0.4104) | 0.1913 (+0.1865) | 2.20× |
| L07 | `has_strong_polarity` | `CAV` | 0.0050 (0.0058) | -0.0008 (-0.16) | -0.0003 | -0.0017 | 0.0000 (+0.0000) | 0.0054 (-0.0008) | 0.00× |
| L07 | `has_strong_polarity` | `SAE_latent_zero` | 0.0050 (0.0008) | +0.0042 (+3.82) | +0.0008 | -0.0033 | 0.0000 (+0.0000) | 0.0054 (+0.0045) | 0.00× |
| L07 | `has_strong_polarity` | `SAE_wdec_rank1` | 0.1267 (0.0058) | +0.1209 (+24.67) | +0.0910 | -0.0433 | 0.0732 (+0.0732) | 0.1306 (+0.1244) | 0.56× |
| L12 | `has_contrast` | `CAV` | 0.0000 (0.0008) | -0.0008 (-0.62) | -0.0000 | +0.0000 | 0.0000 (+0.0000) | 0.0000 (-0.0009) | — |
| L12 | `has_contrast` | `SAE_latent_zero` | 0.0000 (0.0004) | -0.0004 (-0.40) | +0.0000 | +0.0000 | 0.0000 (+0.0000) | 0.0000 (-0.0005) | — |
| L12 | `has_contrast` | `SAE_wdec_rank1` | 0.0200 (0.0008) | +0.0192 (+14.77) | +0.0034 | +0.0050 | 0.0000 (+0.0000) | 0.0226 (+0.0217) | 0.00× |
| L12 | `has_negation` | `CAV` | 0.0000 (0.0008) | -0.0008 (-0.62) | -0.0000 | +0.0000 | 0.0000 (-0.0014) | 0.0000 (-0.0006) | — |
| L12 | `has_negation` | `SAE_latent_zero` | **0.1450** (0.0007) | +0.1443 (+55.50) | +0.1855 | **-0.0933** | 0.2353 (+0.2336) | **0.1227** (+0.1222) | 1.92× |
| L12 | `has_negation` | `SAE_wdec_rank1` | **0.1883** (0.0008) | +0.1876 (+144.31) | +0.3147 | **-0.1333** | 0.3025 (+0.3011) | **0.1601** (+0.1595) | 1.89× |
| L12 | `has_strong_polarity` | `CAV` | 0.0000 (0.0008) | -0.0008 (-0.62) | -0.0000 | +0.0000 | 0.0000 (+0.0000) | 0.0000 (-0.0008) | — |
| L12 | `has_strong_polarity` | `SAE_latent_zero` | 0.0000 (0.0002) | -0.0002 (-0.33) | +0.0002 | +0.0000 | 0.0000 (+0.0000) | 0.0000 (-0.0002) | — |
| L12 | `has_strong_polarity` | `SAE_wdec_rank1` | 0.0417 (0.0008) | +0.0409 (+31.46) | +0.0417 | +0.0067 | 0.0000 (+0.0000) | 0.0447 (+0.0439) | 0.00× |

- **Confronto sulla specificità (`c=1` vs `c=0`):**
  - **`CAV` rank-1:** quasi completamente inerte a `L07`–`L12` (`|lift| ≤ 0.0024`, `c1=0.0000` su 5/6 righe); unica traccia specifica è `L03 has_negation` (`c1=0.0672` vs `c0=0.0083`, **8.10×**, `z=+1.76`, `Δacc=−0.0017`).
  - **`SAE_latent_zero`:** **chirurgia perfetta su `has_negation` ai layer `L03`–`L07`**, molto meno a `L12`!
    - `L03` (`2707`): `c1 = 0.0924` vs **`c0 = 0.0000`** (**`∞×`**, zero errori indotti sulle 481 frasi senza negazione, `Δacc = 0.0000`).
    - `L07` (`5754`): `c1 = 0.1092` vs `c0 = 0.0062` (**17.61×**, `Δacc = −0.0067`).
    - `L12` (`3089`): effetto enorme (`0.1450`, `z=+55.50`, `Δacc = −0.0933`), **ma aspecifico** (`c1=0.2353` vs `c0=0.1227`, solo **1.92×**), coerente con `firing_freq = 99.67%`.
  - **`SAE_wdec_rank1`:** anche qui la rimozione globale della colonna del decoder distrugge fortemente la rappresentazione (`Δacc` fino a **−0.1333** a `L12 has_negation`, **−0.1233** a `L07 has_negation`, **−0.1150** a `L03 has_negation`, con `c0` tra `16.01%` e `19.13%`).

## 6. Opinione sintetica (3 bullet)

- **Cosa regge solidamente:** il fine-tuning su DynaSent **potenzia la robustezza globale ma polarizza la dissociazione encoding vs uso**: `test_overall` sale di **`+0.1250`** (ma il gap `R1−R2` raddoppia a `+0.1253`), `has_negation` domina ancor di più sui minimal pairs (`5/6` flip, `L1 ≈ 9.7`) e mostra **necessità chirurgica nei singoli latenti SAE a `L03`–`L07`** (`2707`: `c1=0.0924` vs `c0=0.0000`; `5754`: `17.61×`), mentre `has_contrast` resta totalmente inerte causalmente (`0/6` flip, `0` steering sig., `0` ablazione CAV/latent). Al contempo lo steering lineare CAV **crolla** rispetto a Base (`5/18 → 1/18` oltre `2σ`; `cav_add` medio `max_flip_lift` **`−69.8%`**, da `+0.0529` a `+0.0160`).
- **Dove il segnale è debole, confuso o ambiguo:** `has_strong_polarity` si conferma un artefatto di polarità positiva/anti-neutra su tutti e tre i layer (non intensità simmetrica), `L12` subisce sia un calo di decodabilità CAV (`0.9352→0.8673`, `cos` `0.29–0.35`) sia il collasso dei TCAV di `has_contrast` a `1.0000`, e lo steering globale paga ancora un pesante danno collaterale (`8/9` `high_kl_flip_max` su frasi `has_concept=0`). Le `W_dec` SAE restano fortemente entangled (`Δacc` fino a `−0.1333`).
- **Sorprese e anomalie da portare nell'analisi cross-modello:** (1) **`L12 has_negation` latente `3089`** — AUC mediocre (`0.7797`), ma **`firing_freq = 99.67%`**, `clamp_val = 14.36`, `zero_flip = 0.1450` (`z=+55.50`, `c1/c0` solo `1.92×`, `Δacc=−0.0933`), e parità esatta tra `sae_dec_add` e `sae_latent_add` (`+0.0753`, `eff_ratio ≈ 2.18`): classico esempio di *feature omnidirezionale/sentiment-bias* nascosta dietro un'etichetta concettuale; (2) **il crollo selettivo di `L07 has_strong_polarity CAV`** (da `+0.1917` in Base a `+0.0061` in FT) e del `L12` `cav_cos`; (3) **`L03 has_negation -4.0` `#255`** (`KL=3.2959`, unico `has_concept=1` tra i max KL, dove la sottrazione ha corretto il segno) e il **bug `summary_label` hardcoded** `"rank-1 parity vs rand"` (che nasconde **`z = +144.31`** su `L12 has_negation`!). **Candidato top per il confronto Base vs FT:** `L03/L07/L12 has_negation` (mostra la transizione da *feature chirurgica* a `L03`/`L07` a *canale globale pro-negative* a `L12`) affiancato al crollo di `cav_add` su `L07 has_strong_polarity`.