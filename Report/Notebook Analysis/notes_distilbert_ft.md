# Notes — DistilBERT Fine-Tuned (`distilbert-ft-5070`)

> **Fonti dati:** 17 CSV esportati dallo Step 11 (`table1`–`table6`, `raw_tcav`, `raw_sae_causal`, `raw_layer_probing`, `raw_dose_response`, `qual2_steering_stratified_examples`), tutti riferiti a `DistilBERT-FT`, con zero valori mancanti eccetto i 29 `NaN` attesi in `table5b_dose_response_summary.csv` (25 in `eff_ratio_peak` con `kl_at_max_flip_lift ≤ 0.0009` / `max_flip_lift ≤ 0.0065` e 4 in `spearman_abs_alpha_kl` con `max_kl_div = 0.0`). Metadati di codice verificati in `distilbert_ternary_cleaned_full_nb_from_finetuning_final.py` e, per la logica del template di Step 11 (`summary_label` e `PARETO_Q`), in `distilbert_reviewed_local.py`. Nota: non è stato eseguito un audit riga per riga delle curve interne di `raw_dose_response.csv` oltre al cross-check diretto con `table5a` e alle sintesi in `table5b`.

## 1. Metadati e baseline (Step 1)

- **Checkpoint/identificativo:** `MODEL_TAG = "distilbert-ft-5070"`, `MODEL_STATE = "finetuned"`, directory locale `../Artifacts/distilbert_dynasent_ft_5070/final_model` (architettura DistilBERT 6 layer, classificazione ternaria con `CLASS_MAP = {'negative': 0, 'neutral': 1, 'positive': 2}`). Gli iperparametri del training di fine-tuning (epoche, lr, batch size) non sono riportati nello script ispezionato né nella bozza di Methodology.
- **Target layers (`table1_target_layers.csv`):** `L02` (idx 1, profondità `0.3333`), `L04` (idx 3, `0.6667`), `L05` (idx 4, `0.8333`), `L06` (idx 5, `1.0000`).
- **Setup campionamento (`SEED=42`):** nei CSV esportati `eval_df` di Step 7/9/10 ha **`n = 600`** frasi dal test set (verificato da `n_c1 + n_c0 = 600` in `table6`; lo script più vecchio `distilbert_ternary_cleaned_full_nb_from_finetuning_final.py` usa invece `TEST_SUB_SIZE = min(300, ...)` — discrepanza da tenere presente se si cita il codice). **Accuracy baseline su `eval_df` (n=600) = `0.6783`** (407/600; verificata da `ablation_acc - delta_acc_vs_base` in `table6`, range `0.6783–0.6784` per arrotondamento).
- **Prevalenza concetti in `eval_df` (n=600):** `has_negation` 119/600 (`19.83%`), `has_contrast` 69/600 (`11.50%`), `has_strong_polarity` 41/600 (`6.83%`).
- **`SAE_CONFIG` (`distilbert_ternary_cleaned_full_nb_from_finetuning_final.py` + `table4a`):** `expansion_factor = 4` (`d_hidden = 3072`), `l1_coeff = 3e-4`, `lr = 1e-3`, `batch_size = 256`, `epochs = 8`, `max_tokens_per_layer = 24000`, `center_activations = True`.
- **Griglie intervento:** `ALPHA_GRID = [-4, -2, -1, 1, 2, 4]` (Step 6; `PARETO_Q = 0.90` nel template `distilbert_reviewed_local.py`); `DOSE_GRID = [-4, -2, -1, -0.5, 0.5, 1, 2, 4]` (Step 9).
- **Dataset ternario filtrato (`table1_concept_prevalence.csv`):** **102,193 frasi totali** (`train_all` 93,553 + `val_all` 4,320 + `test_all` 4,320) — stessa discrepanza rispetto ai ~121,000 della bozza di Methodology.
  - Sbilanciamento train: `train_R1` 56.00% neutre / 17.42% neg / 26.58% pos; `train_R2` 18.74% neutre / 35.05% neg / 46.22% pos. `val` e `test` bilanciati al `33.33%` per classe.
  - Rapporto prevalenza Round 2 / Round 1: `has_strong_polarity` **`4.82×`** in train (`18.83%` vs `3.91%`) e **`3.26×`** in test (`15.56%` vs `4.78%`); `has_negation` `1.05×` train / `1.34×` test; `has_contrast` `1.14×` train / `1.12×` test.

| Split | n_samples | Accuracy | Macro-F1 |
| --- | ---: | ---: | ---: |
| `test_overall` | 4,320 | 0.6866 | 0.6800 |
| `test_R1` | 3,600 | 0.6989 | 0.6911 |
| `test_R2` | 720 | 0.6250 | 0.6234 |

- Gap `test_R1 − test_R2`: **`+0.0739`** accuracy, **`+0.0677`** Macro-F1 (il divario tra Round 1 e Round 2 avversariale è ancora più netto rispetto a RoBERTa Base, nonostante l'accuracy complessiva più alta).
- **Linear probing su tutti i 6 layer (`raw_layer_probing.csv`):** crescita quasi monotona da `L01` (media `0.7510`) al picco a **`L06`** (media **`0.8456`**; neg `0.8445`, neu `0.8659`, pos `0.8265`), con lieve flessione a `L05` (`0.8223` vs `L04` `0.8266`).

| Layer | Profondità | `negative` | `neutral` | `positive` | Media |
| --- | ---: | ---: | ---: | ---: | ---: |
| L01 | 0.1667 | 0.7247 | 0.7904 | 0.7378 | 0.7510 |
| L02 | 0.3333 | 0.7563 | 0.8197 | 0.7417 | 0.7726 |
| L03 | 0.5000 | 0.7950 | 0.8360 | 0.7567 | 0.7959 |
| L04 | 0.6667 | 0.8143 | 0.8536 | 0.8118 | 0.8266 |
| L05 | 0.8333 | 0.8170 | 0.8432 | 0.8068 | 0.8223 |
| L06 | 1.0000 | 0.8445 | 0.8659 | 0.8265 | 0.8456 |

## 2. Encoding, TCAV e controlli (Step 2–4)

### 2.1 Separabilità CAV, selectivity e controllo length-matched (`table2a_cav_selectivity_length.csv`)

| Layer | Concetto | ROC-AUC | AUC Shuffled (std) | Selectivity | `cav_cos` (std vs LM) | `std_auc` | `lm_auc` | ΔAUC (std−LM) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| L02 | `has_negation` | 0.9919 | 0.4991 (0.0089) | 0.4928 | 0.7382 | 0.9940 | 0.9909 | +0.0031 |
| L04 | `has_negation` | 0.9921 | 0.5002 (0.0089) | 0.4918 | 0.6205 | 0.9940 | 0.9930 | +0.0010 |
| L05 | `has_negation` | 0.9882 | 0.4998 (0.0090) | 0.4884 | 0.5596 | 0.9917 | 0.9907 | +0.0010 |
| L06 | `has_negation` | 0.9761 | 0.5002 (0.0087) | 0.4759 | 0.5691 | 0.9803 | 0.9831 | -0.0028 |
| L02 | `has_contrast` | 0.9679 | 0.4959 (0.0155) | 0.4720 | 0.6880 | 0.9652 | 0.9486 | +0.0166 |
| L04 | `has_contrast` | 0.9582 | 0.4979 (0.0137) | 0.4603 | 0.5818 | 0.9423 | 0.9443 | -0.0020 |
| L05 | `has_contrast` | 0.9248 | 0.4969 (0.0134) | 0.4279 | 0.4886 | 0.9116 | 0.9169 | -0.0053 |
| L06 | `has_contrast` | 0.8913 | 0.5006 (0.0120) | 0.3908 | 0.5213 | 0.8983 | 0.8785 | +0.0198 |
| L02 | `has_strong_polarity` | 0.9230 | 0.5002 (0.0152) | 0.4228 | 0.5548 | 0.9538 | 0.9600 | -0.0062 |
| L04 | `has_strong_polarity` | 0.9347 | 0.5018 (0.0167) | 0.4328 | 0.4701 | 0.9781 | 0.9762 | +0.0019 |
| L05 | `has_strong_polarity` | 0.9539 | 0.5046 (0.0188) | 0.4494 | 0.4981 | 0.9726 | 0.9491 | +0.0235 |
| L06 | `has_strong_polarity` | 0.9568 | 0.5020 (0.0204) | 0.4548 | 0.5482 | 0.9672 | 0.9444 | +0.0228 |

- Separabilità lineare elevatissima ovunque (**ROC-AUC `0.8913–0.9921`**, selectivity **`+0.3908–+0.4928`**), con `has_strong_polarity` che **cresce** andando in profondità (`0.9230 → 0.9568`), mentre `has_negation` e `has_contrast` calano leggermente. Medie per layer: `L02` `0.9609`, `L04` `0.9617`, `L05` `0.9556`, `L06` `0.9414`.
- Differenze di lunghezza moderate (`len_pos_mean − len_neg_mean`: `+0.71` per polarità forte, `+0.99` negazione, `+1.12` contrasto). La **decodabilità** è molto stabile al length-matching (`|ΔAUC| ≤ 0.0235`), mentre la **direzione geometrica** ruota apprezzabilmente già da `L04`: `cav_cos` medio `L02` `0.6603` (`0.5548–0.7382`) → `L04` `0.5575` (`0.4701–0.6205`) → `L05` `0.5154` (`0.4886–0.5596`) → `L06` `0.5462` (`0.5213–0.5691`).

### 2.2 TCAV (`raw_tcav.csv`) e controlli lessicali (`table2b_lexical_controls_by_class.csv`)

- **Significatività TCAV vs random control:** **32/36 test significativi** sia raw che dopo Benjamini–Hochberg FDR (`q < 0.05`). I 4 non significativi sono:
  - `L04 has_negation negative` (`tcav_frac>0 = 0.4737`, `q = 0.8731`)
  - `L04 has_strong_polarity positive` (`0.5583`, `q = 0.1745`)
  - `L06 has_contrast negative` (`0.6579`, `q = 0.0704`)
  - `L06 has_strong_polarity neutral` (`0.5049`, `q = 0.3344`)
- **Magnitudo del gradiente (`|mean_deriv|`) e rumore (`rnd_std`) per layer:** decadimento fortissimo con la profondità:
  - `L02`: media **`0.00372`** (max `0.00965`), `rnd_std` `0.2094–0.2733` (media `0.24884`)
  - `L04`: media **`0.00171`** (max `0.00437`), `rnd_std` `0.2909–0.3550` (media `0.31490`)
  - `L05`: media **`0.00036`** (max `0.00058`), `rnd_std` `0.2516–0.3487` (media `0.31571`)
  - `L06`: media **`0.00028`** (max `0.00066`), `rnd_std` `0.2630–0.3845` (media `0.33617`)
  - Rapporti `|deriv|` medio: **`L02/L06 = 13.07×`**, **`L04/L06 = 6.01×`**.
- **Anomalia direzionale marcata nei TCAV (`tcav_frac>0`):**
  - `has_negation`: a `L02` punta debolmente verso `negative` (`0.5842`) e lontano da `neutral` (`0.3284`) / `positive` (`0.3641`), ma da **`L04` a `L06` si ribalta fortemente pro-`positive`** (`0.9757`, `0.9515`, `0.9854`!) e anti-`neutral` (`0.0098`, `0.0343`, `0.1176`) — in netto contrasto con l'effetto semantico osservato nei minimal pairs!
  - `has_contrast`: fortemente pro-`positive` da `L02` a `L06` (`0.6068 → 0.9320 → 0.9903 → 0.8738`), anti-`negative` (`0.0895`, `0.0368`) e anti-`neutral` (`0.1225`, `0.1667`) a `L04–L05`, poi ribaltato pro-`neutral` a `L06` (`0.9412`).
  - `has_strong_polarity`: chiaramente **anti-`neutral`** a `L02–L05` (`0.0294`, `0.0392`, `0.1225`, poi `0.5049` n.s. a `L06`), pro-`negative` (`0.8053–0.9842`) e pro-`positive` (`0.9320` a `L02`, `0.9854` a `L06`, più blando a `L04–L05`).
- **Controllo filler lessicali neutri (n=404 frasi concept-free):** il CAV filler raggiunge AUC altissime (`L02` `0.9797`, `L04` `0.9727`, `L05` `0.9052`, `L06` `0.8873`) e genera `lex_ctrl_tcav>0` estremi su `neutral` (`0.9451`, `0.9634`, `0.9695`, `0.7744`) e su `negative` da `L04` in poi (`0.8673`, `0.7611`, `0.9735`). I CAV reali differiscono significativamente dal controllo filler su **33/36** righe (sia paired che Welch, `p < 0.05`; eccezioni paired: `L04 has_strong_polarity neg`, `p=0.535`; `L05 has_negation neg`, `p=0.866`; `L06 has_contrast pos`, `p=0.359`). Media `|real − lex_ctrl|`: `L02` `0.6502`, `L04` `0.6310`, `L05` `0.6617`, `L06` `0.3502`.
- **Controllo length-matched (`std` vs `lm`, n=600):** differenze significative su **32/36** righe (paired; **27/36** Welch). Scarto medio `|std_tcav>0 − lm_tcav>0|`: `L02` `0.1072`, `L04` `0.0928`, `L05` `0.1047`, **`L06` `0.2141`**. Ben **7 righe con `|Δ| ≥ 0.30`** (soprattutto `has_contrast` e `L06`):
  - `L02 has_contrast positive`: `0.6068 → 0.2961` (`−0.3107`)
  - `L04 has_contrast negative`: `0.0895 → 0.5105` (`+0.4210`)
  - `L05 has_contrast neutral`: `0.1667 → 0.6225` (`+0.4558`)
  - `L06 has_contrast negative`: `0.6579 → 1.0000` (`+0.3421`)
  - `L06 has_negation negative`: `0.3211 → 0.7211` (`+0.4000`)
  - `L06 has_negation neutral`: `0.1176 → 0.4951` (`+0.3775`)
  - `L06 has_strong_polarity neutral`: `0.5049 → 0.1275` (`−0.3774`)

## 3. Minimal pairs manuali (Step 5, `table3_minimal_pairs_all18.csv`)

- **Totale flip di predizione:** **7/18** (`5/6` per `has_negation`, `2/6` per `has_strong_polarity`, **`0/6` per `has_contrast`**). Tutte le 6 coppie di `table3_minimal_pairs_main6.csv` sono un sottoinsieme verificato delle 18.

| Concetto | Edit | Flip | Mean max `|Δlogit|` | Mean L1 `Δlogit` | Range `(d_neg, d_neu, d_pos)` |
| --- | --- | ---: | ---: | ---: | --- |
| `has_negation` | removal | 3/3 | 2.908 | 5.946 | `d_neg`: −4.827..−1.659; `d_neu`: +0.059..+0.716; `d_pos`: +1.261..+4.398 |
| `has_negation` | addition | 2/3 | 2.542 | 5.218 | `d_neg`: +1.749..+3.468; `d_neu`: −2.064..−0.123; `d_pos`: −2.410..−1.009 |
| `has_strong_polarity` | removal | 1/3 | 1.224 | 2.381 | `d_neg`: −0.805..+0.480; `d_neu`: +0.537..+1.303; `d_pos`: −1.933..+0.125 |
| `has_strong_polarity` | addition | 1/3 | 2.785 | 5.435 | `d_neg`: −1.680..+2.537; `d_neu`: −2.385..−1.371; `d_pos`: −0.828..+4.447 |
| `has_contrast` | removal | 0/3 | 0.454 | 0.932 | `d_neg`: −0.521..+0.604; `d_neu`: −0.204..+0.591; `d_pos`: −0.453..+0.059 |
| `has_contrast` | addition | 0/3 | 1.211 | 2.430 | `d_neg`: +0.290..+1.788; `d_neu`: −0.533..+0.506; `d_pos`: −1.556..−0.133 |

- **Semantica impeccabile sui minimal pairs, in contrasto con i TCAV di `L04–L06`:** `has_negation` rimuove sistematicamente `negative` (`#4086`, `#4273`, `#402`: `3/3` flip verso `positive`, fino a `d_neg = −4.827, d_pos = +4.398`) e aggiunge `negative` (`#38`, `#3601`: `pos→neg`; `#27`: `neu→neu` con `d_neg = +1.749`).
- `has_strong_polarity` agisce chiaramente sull'asse `neutral` vs estremi: `addition` abbassa sempre `d_neu` (`−1.371` a `−2.385`), spingendo `d_pos` (`#11`: `neg→pos`, `+4.447`) o `d_neg` (`#3641`: `+2.537`); `removal` alza sempre `d_neu` (`+0.537` a `+1.303`, flip `#3904` `pos→neu`).
- `has_contrast` resta `0/6` flip, ma in `addition` mostra uno shift sistematico **negativo** non trascurabile (`#61` `so→but`: `d_neg=+0.897, d_pos=−1.556`; `#3621` `insert_although_clause`: `d_neg=+1.788, d_pos=−1.389`), opposto al `tcav_frac>0` pro-`positive` visto a `L04–L06`.

## 4. Steering additivo, Pareto e dose-response (Step 6, 7, 9)

### 4.1 Selezione Pareto e held-out test (`table5a_pareto_heldout_steering.csv`)

- **Stato selezione:** **20/24 `pareto_q_ok`**, **4/24 `non_positive_delta_fallback`** (tutti su layer finali: `L05 has_contrast +α`, `L05 has_strong_polarity +α`, `L06 has_contrast ±α`).
- **Distribuzione `|α|` scelti:** `1.0` (4 casi, tutti i fallback), `2.0` (3 casi), **`4.0` (17/24 casi, al bordo massimo della griglia)**.
- **Esiti held-out:** **15/24** con `test_flip_lift > 0`, ma **solo 6/24 oltre `2 × test_rnd_flip_std`** (4 a `L02`, 2 a `L04`, zero a `L05/L06`, zero su `has_contrast`). A `L05` e `L06` lo steering CAV è praticamente inerte (`test_kl_div ≤ 0.0005`, `|test_flip_lift| ≤ 0.0046`).

| Layer | Concetto | Dir | `α` | Status | `flip` | `rnd_flip` | `flip_lift` | `z` (`lift/std`) | `KL` (`rnd_KL`) | Shift logit `(d_neg, d_neu, d_pos)` |
| --- | --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |
| L02 | `has_strong_polarity` | `+alpha` | +4.0 | ok | 0.2150 | 0.0659 | **+0.1491** | +7.61 | 0.1119 (0.0147) | (+0.26, -0.74, +0.42) |
| L02 | `has_strong_polarity` | `-alpha` | -4.0 | ok | 0.1983 | 0.0671 | **+0.1312** | +6.87 | 0.1109 (0.0151) | (-0.26, +0.73, -0.38) |
| L02 | `has_negation` | `+alpha` | +4.0 | ok | 0.1567 | 0.0659 | **+0.0908** | +4.63 | 0.0842 (0.0147) | (+0.44, -0.15, -0.35) |
| L04 | `has_negation` | `-alpha` | -4.0 | ok | 0.0850 | 0.0306 | **+0.0544** | +3.63 | 0.0164 (0.0031) | (+0.00, +0.26, -0.25) |
| L04 | `has_negation` | `+alpha` | +4.0 | ok | 0.0833 | 0.0300 | **+0.0533** | +3.86 | 0.0172 (0.0030) | (-0.02, -0.26, +0.27) |
| L02 | `has_negation` | `-alpha` | -4.0 | ok | 0.1067 | 0.0671 | **+0.0396** | +2.07 | 0.0401 (0.0151) | (-0.07, +0.06, +0.01) |
| L02 | `has_contrast` | `-alpha` | -4.0 | ok | 0.1017 | 0.0671 | +0.0346 | +1.81 | 0.0279 (0.0151) | (-0.05, +0.26, -0.21) |
| L04 | `has_strong_polarity` | `-alpha` | -4.0 | ok | 0.0483 | 0.0306 | +0.0177 | +1.18 | 0.0030 (0.0031) | (-0.07, +0.10, -0.03) |
| L02 | `has_contrast` | `+alpha` | +2.0 | ok | 0.0467 | 0.0330 | +0.0137 | +1.21 | 0.0056 (0.0035) | (+0.02, -0.10, +0.08) |
| L04 | `has_contrast` | `+alpha` | +4.0 | ok | 0.0433 | 0.0300 | +0.0133 | +0.96 | 0.0040 (0.0030) | (-0.08, -0.04, +0.13) |

- Gli altri 14 casi hanno tutti `|test_flip_lift| ≤ 0.0050` (con 9 negativi; `L04 has_strong_polarity +4.0` chiude in fondo a `−0.0050`).
- **Inversione di segno per `has_negation` tra `L02` e `L04`:** a `L02`, `+4.0` spinge semanticamente verso **`negative`** (`d_neg=+0.44, d_pos=−0.35`); a `L04`, **`+4.0` spinge invece verso `positive` / anti-`neutral`** (`d_neg=−0.02, d_neu=−0.26, d_pos=+0.27`), rispecchiando fedelmente il ribaltamento del TCAV di `L04` (`0.9757` pro-`positive`)!
- **Pulizia di `has_strong_polarity` a `L02`:** a differenza di RoBERTa Base (che spingeva verso `positive`), qui `+4.0` e `−4.0` sono quasi perfettamente simmetrici sull'asse **estremi vs `neutral`** (`+4.0`: `d_neu=−0.74, d_neg=+0.26, d_pos=+0.42`; `−4.0`: `d_neu=+0.73, d_neg=−0.26, d_pos=−0.38`)!
- **Nota tecnica minore:** nel cross-check `table5a` vs `raw_dose_response.csv`, `test_flip_rate` e `test_kl_div` coincidono esattamente (`max diff = 0.0000`), mentre `test_rnd_flip` differisce al massimo di `0.0017` (es. `L02 +4.0`: `0.0659` vs `0.0676`), generando scarti `≤ 0.0017` in `flip_lift`.

### 4.2 Dose-response: CAV vs SAE decoder vs SAE active latent (`table5b_dose_response_summary.csv`)

| Layer | Concetto | `cav_add` max lift (α; KL; ρ) | `sae_dec_add` max lift (α; KL; ρ) | `sae_latent_add` max lift (α; KL; ρ) | `matched_ctrl` max lift (α; ρ) |
| --- | --- | --- | --- | --- | --- |
| L02 | `has_contrast` | +0.0343 (-4.0; 0.028; +1.0) | +0.0174 (+4.0; 0.018; +1.0) | -0.0055 (+0.5; 0.000; -1.0) | -0.0038 (+0.5; -1.0) |
| L02 | `has_negation` | +0.0891 (+4.0; 0.084; +1.0) | +0.0293 (-4.0; 0.028; +1.0) | -0.0037 (-0.5; 0.000; -1.0) | -0.0053 (-0.5; -1.0) |
| L02 | `has_strong_polarity` | +0.1474 (+4.0; 0.112; +1.0) | +0.1041 (+4.0; 0.063; +1.0) | +0.0021 (+1.0; 0.000; -1.0) | -0.0055 (+0.5; -1.0) |
| L04 | `has_contrast` | +0.0130 (+4.0; 0.004; +0.95) | +0.0004 (+0.5; 0.000; -1.0) | -0.0013 (+0.5; 0.000; -1.0) | -0.0029 (-0.5; -1.0) |
| L04 | `has_negation` | +0.0540 (-4.0; 0.016; +1.0) | +0.0004 (-0.5; 0.000; -0.8) | -0.0013 (+0.5; 0.000; -1.0) | -0.0012 (-0.5; -1.0) |
| L04 | `has_strong_polarity` | +0.0173 (-4.0; 0.003; +0.2) | +0.0814 (+4.0; 0.030; +1.0) | +0.0781 (+4.0; 0.027; +1.0) | -0.0013 (+0.5; -1.0) |
| L05 | `has_contrast` | +0.0033 (+0.5; 0.000; -1.0) | +0.0381 (-4.0; 0.004; +1.0) | +0.0148 (+4.0; 0.003; +1.0) | -0.0000 (-0.5; -1.0) |
| L05 | `has_negation` | +0.0065 (+4.0; 0.000; +0.4) | +0.0682 (+4.0; 0.012; +1.0) | +0.0648 (+4.0; 0.011; +1.0) | +0.0015 (+4.0; -1.0) |
| L05 | `has_strong_polarity` | +0.0031 (-4.0; 0.001; +1.0) | +0.0281 (+4.0; 0.004; +1.0) | +0.0000 (-0.5; 0.000; -1.0) | -0.0017 (-0.5; -1.0) |
| L06 | `has_contrast` | +0.0001 (+0.5; 0.000; -1.0) | +0.0405 (-4.0; 0.006; +1.0) | +0.0090 (+4.0; 0.002; +0.8) | +0.0001 (+0.5; -1.0) |
| L06 | `has_negation` | +0.0023 (+4.0; 0.000; -0.4) | +0.0105 (-4.0; 0.002; +1.0) | +0.0040 (+4.0; 0.001; -0.4) | +0.0140 (+4.0; +0.8) |
| L06 | `has_strong_polarity` | +0.0001 (+0.5; 0.000; -1.0) | +0.1523 (+4.0; 0.046; +1.0) | +0.0640 (+4.0; 0.024; +1.0) | +0.0273 (+4.0; +0.8) |

- **Confronto metodi (media `max_flip_lift` su 12 celle):** `sae_dec_add` **`+0.0476`** > `cav_add` **`+0.0309`** > `sae_latent_add` **`+0.0188`** >> `matched_latent_ctrl` **`+0.0018`**. Pattern opposto rispetto ai layer: **`cav_add` domina a `L02`, mentre `sae_dec_add` e `sae_latent_add` diventano efficaci da `L04` a `L06`** (dove `cav_add` muore!).
- **Picco assoluto:** `L06 has_strong_polarity sae_dec_add` (latente `906`, `α=+4.0`) → **`flip_lift = +0.1523`**, `KL = 0.0456`, `eff_ratio = 3.340` — anche con un `cos_to_cav` quasi nullo (`0.0463`)! Anche `sae_latent_add` raggiunge `+0.0781` (`L04` latente `913`), `+0.0648` (`L05` latente `1512`) e `+0.0640` (`L06` latente `906`), probabilmente aiutato dalla **firing frequency quasi del 100%** di questi latenti (`0.583–1.000`) che rende `active_latent` quasi equivalente a `non_pad`.
- **Anomalie sui controlli `matched_latent_ctrl` a `L06`:**
  - A **`L06 has_negation`**, il controllo casuale latente `2808` (`+0.0140`, `KL=0.0017`, `eff_ratio=8.235`, `ρ=+0.8`) **batte nettamente il latente target `211`** (`+0.0040`, `ρ=−0.4`).
  - A **`L06 has_strong_polarity`**, anche il controllo latente `2100` ottiene `+0.0273` (`KL=0.0059`, `eff_ratio=4.627`, `ρ=+0.8`). I layer finali SAE contengono quindi direzioni ad altissima leva sui logit anche fuori dal concetto target.
- **Falsi positivi / valori inflazionati di `eff_ratio_peak`:** `L05 has_contrast sae_dec_add` tocca `eff_ratio = 10.026` su un denominatore molto piccolo (`+0.0381 / 0.0038`), e `L06 has_negation sae_dec_add` `7.000` (`+0.0105 / 0.0015`).
- **Ispezione qualitativa (`qual2_steering_stratified_examples.csv`, 24 esempi):**
  - Tra i **12 casi `high_kl_flip_max`**, **ben 10/12 hanno `has_concept = 0`** (solo i due casi di `L04`, `#282` `never` e `#587` `wonderful`, contengono il concetto!). Casi eclatanti a `L02`: `"Huge fan of Korean BBQ."` (`gold=pos`, `matched=NONE`, `L02 strong_pol −4.0` → `neu`, **`KL = 1.6887`**, `d_neu=+2.13, d_pos=−2.63`); `"I felt wonderful."` (`gold=pos`, `matched=NONE`, `L02 neg +4.0` → `neg`, **`KL = 1.2486`**, `d_neg=+2.88, d_pos=−2.45`). Compaiono outlier ricorrenti tra layer diversi: `#140` (`"Donna Hill killed it this morning in spin!"`) in `L04 contrast` e `L05 neg`, `#101` (`"OM NOM FRIGGIN NOM!!!!"`) in `L06 neg` e `L06 contrast`.
  - I **12 casi `resistant_median`** hanno tutti `has_concept = 1`, zero flip e `KL` mediana **`0.002436`** (range `0.000002–0.019370`).

## 5. SAE, allineamento e ablazione/erasure (Step 8, 10)

### 5.1 Diagnostica SAE (`table4a_sae_diagnostics.csv`)

| Layer | `best_ep/stop_ep` | MSE | NMSE | `cos_sim` | `L0` (% su 3072) | `dead_frac` | `KL_vs_base` | `pred_agree` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| L02 | 8/8 | 0.05819 | 0.0957 | 0.9550 | 364.03 (11.85%) | 0.0000 | 0.02177 | 0.9267 |
| L04 | 1/5 | 0.17461 | 0.2516 | 0.8710 | 320.53 (10.43%) | 0.0114 | 0.02441 | 0.9033 |
| L05 | 3/7 | 0.09702 | 0.0826 | 0.9576 | 278.21 (9.06%) | 0.0947 | 0.00153 | 0.9800 |
| L06 | 2/6 | 0.02359 | 0.1133 | 0.9344 | 134.32 (4.37%) | 0.1077 | 0.00119 | 0.9783 |

- Rispetto a RoBERTa Base (che usa un SAE più grande `exp=8, max_tokens=100k`), i SAE qui (`exp=4, max_tokens=24k, epochs=8`) sono **molto meno sparsi** (`L0` `4.37–11.85%` vs `2.3–2.8%`) e mostrano un punto critico netto a **`L04`**: **`best_epoch = 1/5`**, `NMSE = 0.2516`, `cos_sim = 0.8710`, `pred_agreement = 0.9033` (peggior ricostruzione e fedeltà del suite!). I layer finali (`L05`, `L06`) preservano molto bene le predizioni (`98.00%` / `97.83%`, `KL ≤ 0.00153`) ma con **`dead_latent_frac` ≈ `9.5–10.8%`**.

### 5.2 Allineamento, zeroing e clamping (`table4b` + `raw_sae_causal.csv`)

| Layer | Concetto | Latent ID | AUC (shuf) | `cos_to_cav` | L1 Probe AUC (`nnz`) | `firing` | `zero_flip` (`rand`) | `clamp` (`flip`; `KL`) | `clamp` `(d_neg, d_neu, d_pos)` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| L02 | `has_negation` | 2600 | 0.9660 (0.525) | 0.2632 | 0.9898 (39) | 0.9150 | 0.0033 (0.0007) | 2.02 (0.0317; 0.0042) | (-0.03, -0.03, +0.04) |
| L02 | `has_contrast` | 147 | 0.9320 (0.501) | 0.3233 | 0.9985 (32) | 0.5450 | 0.0017 (0.0013) | 2.34 (0.0467; 0.0060) | (+0.01, -0.13, +0.11) |
| L02 | `has_strong_polarity` | 2858 | 0.8265 (0.519) | 0.0070 | 0.8940 (67) | 0.9033 | 0.0000 (0.0010) | 1.66 (0.0633; 0.0102) | (+0.09, -0.19, +0.08) |
| L04 | `has_negation` | 1310 | 0.9189 (0.439) | 0.0812 | 0.9957 (57) | 0.9267 | 0.0000 (0.0013) | 2.72 (0.0117; 0.0010) | (+0.07, -0.00, -0.06) |
| L04 | `has_contrast` | 858 | 0.8086 (0.537) | 0.0424 | 0.9665 (67) | 0.5150 | 0.0000 (0.0000) | 1.00 (0.0050; 0.0001) | (+0.00, -0.00, +0.01) |
| L04 | `has_strong_polarity` | 913 | 0.8696 (0.493) | 0.0304 | 0.9236 (55) | **1.0000** | 0.0367 (0.0007) | 3.65 (0.0550; 0.0120) | (+0.07, -0.24, +0.15) |
| L05 | `has_negation` | 1512 | 0.9190 (0.428) | 0.1748 | 0.9944 (45) | **1.0000** | 0.0400 (0.0003) | 6.52 (0.0900; 0.0195) | (+0.19, -0.36, +0.13) |
| L05 | `has_contrast` | 1115 | 0.7969 (0.516) | 0.0695 | 0.8948 (67) | **0.9967** | 0.0083 (0.0000) | 3.45 (0.0233; 0.0019) | (+0.04, +0.08, -0.10) |
| L05 | `has_strong_polarity` | 97 | 0.8438 (0.462) | 0.0321 | 0.9575 (50) | 0.4567 | 0.0017 (0.0083) | 2.34 (0.0233; 0.0012) | (-0.05, -0.04, +0.08) |
| L06 | `has_negation` | 211 | 0.8643 (0.484) | 0.1678 | 0.9674 (34) | 0.7333 | 0.0050 (0.0000) | 1.01 (0.0033; 0.0001) | (+0.03, -0.02, -0.02) |
| L06 | `has_contrast` | 861 | 0.7646 (0.521) | 0.0341 | 0.8803 (26) | 0.5217 | 0.0000 (0.0057) | 1.00 (0.0067; 0.0003) | (+0.04, -0.05, +0.02) |
| L06 | `has_strong_polarity` | 906 | 0.8688 (0.482) | 0.0463 | 0.9537 (19) | 0.5833 | 0.0100 (0.0003) | 2.29 (0.0767; 0.0107) | (+0.05, -0.23, +0.17) |

- **Allineamento geometrico modesto rispetto al CAV:** `cos_to_cav` non supera mai **`0.3233`** (`L02 has_contrast`) e crolla fino a **`0.0070`** (`L02 has_strong_polarity`). Ciononostante i singoli latenti hanno buona AUC (`0.7646–0.9660`) e le sonde L1 usano `19–67` latenti (`AUC 0.8803–0.9985`).
- **Attivazioni quasi omnipresenti (non monosemantiche/sparse):** **`firing_freq` = `1.0000` (100% delle frasi)** per `L04` latente `913` e `L05` latente `1512`, `0.9967` per `L05` latente `1115`, e minimo `0.4567` su tutto il suite. Sono coordinate dense di sfondo più che rilevatori sparsi di concetto.
- **Zeroing vs Clamping:** lo zeroing supera nettamente il random solo in **`L04` `913`** (`0.0367` vs `0.0007`, `zero_d_pos = −0.0926`), **`L05` `1512`** (`0.0400` vs `0.0003`, `zero_d_pos = −0.0747`) e modestamente `L06` `906` (`0.0100` vs `0.0003`). Nel clamping, `L05` `1512` (`clamp_val = 6.52`, `flip = 0.0900`, `KL = 0.0195`) sopprime fortemente `neutral` (`−0.3579`) e spinge sia `neg` (`+0.1896`) che `pos` (`+0.1295`) — si comporta come un amplificatore di *salienza/polarità non-neutra*, non di sola negazione! Analogo pattern anti-`neutral` in `L04` `913` (`−0.2407`) e `L06` `906` (`−0.2305`).

### 5.3 Erasure / Ablazione e specificità `c=1` vs `c=0` (`table6_encoding_leverage_erasure.csv`)

> **BUG DA SEGNALARE NEL CODICE (`distilbert_reviewed_local.py`, riga 3834):** la colonna `summary_label` assegna la stringa *hardcoded* `"rank-1 parity vs rand"` a **tutte e 12** le righe `SAE_wdec_rank1`, inclusa `L05 has_negation` (latente `1512`, `lift = +0.1397`, `null_std = 0.0017`, **`z ≈ +82`**!) e `L06 has_strong_polarity` (`906`, `lift = +0.0690`, `null_std = 0.0009`, **`z ≈ +76.7`**!). Non usare mai `summary_label` nelle tabelle/figure finali; leggere sempre i valori grezzi.

| Layer | Concetto | Source | `ablation_flip` (`null`) | `lift_vs_null` | `kl_lift` | `Δacc_base` | `flip_c1` (`lift_c1`) | `flip_c0` (`lift_c0`) | `c1/c0` |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| L02 | `has_contrast` | `CAV` | 0.0117 (0.0057) | +0.0060 | +0.0009 | +0.0017 | 0.0290 (+0.0198) | 0.0094 (+0.0042) | 3.09× |
| L02 | `has_contrast` | `SAE_latent_zero` | 0.0017 (0.0011) | +0.0006 | +0.0000 | +0.0017 | 0.0145 (+0.0116) | 0.0000 (-0.0009) | ∞ |
| L02 | `has_contrast` | `SAE_wdec_rank1` | 0.0050 (0.0057) | -0.0007 | +0.0002 | +0.0017 | 0.0145 (+0.0053) | 0.0038 (-0.0014) | 3.82× |
| L02 | `has_negation` | `CAV` | 0.0367 (0.0057) | **+0.0310** | +0.0070 | -0.0050 | 0.0924 (+0.0854) | 0.0229 (+0.0175) | 4.03× |
| L02 | `has_negation` | `SAE_latent_zero` | 0.0033 (0.0018) | +0.0016 | +0.0001 | -0.0033 | 0.0084 (+0.0056) | 0.0021 (+0.0006) | 4.00× |
| L02 | `has_negation` | `SAE_wdec_rank1` | 0.0367 (0.0057) | **+0.0310** | +0.0029 | -0.0050 | 0.1092 (+0.1022) | 0.0187 (+0.0134) | 5.84× |
| L02 | `has_strong_polarity` | `CAV` | 0.0233 (0.0057) | +0.0177 | +0.0019 | +0.0050 | 0.0244 (+0.0146) | 0.0233 (+0.0179) | 1.05× |
| L02 | `has_strong_polarity` | `SAE_latent_zero` | 0.0000 (0.0024) | -0.0024 | +0.0001 | +0.0000 | 0.0000 (-0.0065) | 0.0000 (-0.0021) | — |
| L02 | `has_strong_polarity` | `SAE_wdec_rank1` | 0.0467 (0.0057) | **+0.0410** | +0.0053 | -0.0200 | 0.0244 (+0.0146) | 0.0483 (+0.0429) | 0.51× |
| L04 | `has_contrast` | `CAV` | 0.0067 (0.0030) | +0.0037 | +0.0001 | +0.0033 | 0.0145 (+0.0068) | 0.0056 (+0.0033) | 2.59× |
| L04 | `has_contrast` | `SAE_latent_zero` | 0.0000 (0.0004) | -0.0004 | -0.0000 | +0.0000 | 0.0000 (-0.0019) | 0.0000 (-0.0003) | — |
| L04 | `has_contrast` | `SAE_wdec_rank1` | 0.0000 (0.0030) | -0.0030 | -0.0000 | +0.0000 | 0.0000 (-0.0077) | 0.0000 (-0.0024) | — |
| L04 | `has_negation` | `CAV` | 0.0183 (0.0030) | +0.0153 | +0.0010 | +0.0017 | 0.0252 (+0.0210) | 0.0166 (+0.0139) | 1.52× |
| L04 | `has_negation` | `SAE_latent_zero` | 0.0000 (0.0004) | -0.0004 | +0.0000 | +0.0000 | 0.0000 (+0.0000) | 0.0000 (-0.0006) | — |
| L04 | `has_negation` | `SAE_wdec_rank1` | 0.0017 (0.0030) | -0.0013 | +0.0002 | -0.0017 | 0.0084 (+0.0042) | 0.0000 (-0.0027) | ∞ |
| L04 | `has_strong_polarity` | `CAV` | 0.0017 (0.0030) | -0.0013 | +0.0000 | -0.0017 | 0.0000 (-0.0098) | 0.0018 (-0.0007) | 0.00× |
| L04 | `has_strong_polarity` | `SAE_latent_zero` | 0.0367 (0.0029) | **+0.0338** | +0.0040 | +0.0000 | **0.0000** (-0.0065) | **0.0394** (+0.0367) | **0.00×** |
| L04 | `has_strong_polarity` | `SAE_wdec_rank1` | 0.0450 (0.0030) | **+0.0420** | +0.0058 | +0.0017 | **0.0000** (-0.0098) | **0.0483** (+0.0458) | **0.00×** |
| L05 | `has_contrast` | `CAV` | 0.0050 (0.0020) | +0.0030 | -0.0000 | +0.0017 | 0.0290 (+0.0242) | 0.0019 (+0.0003) | 15.26× |
| L05 | `has_contrast` | `SAE_latent_zero` | 0.0083 (0.0042) | +0.0041 | -0.0002 | -0.0017 | 0.0145 (+0.0106) | 0.0075 (+0.0033) | 1.93× |
| L05 | `has_contrast` | `SAE_wdec_rank1` | 0.0667 (0.0020) | **+0.0647** | +0.0073 | +0.0000 | 0.0870 (+0.0821) | 0.0640 (+0.0624) | 1.36× |
| L05 | `has_negation` | `CAV` | 0.0017 (0.0020) | -0.0003 | -0.0000 | -0.0017 | 0.0000 (-0.0020) | 0.0021 (+0.0001) | 0.00× |
| L05 | `has_negation` | `SAE_latent_zero` | 0.0400 (0.0051) | **+0.0349** | +0.0033 | -0.0133 | 0.0924 (+0.0868) | 0.0270 (+0.0220) | 3.42× |
| L05 | `has_negation` | `SAE_wdec_rank1` | 0.1417 (0.0020) | **+0.1397** | +0.0559 | -0.0350 | 0.2521 (+0.2501) | 0.1143 (+0.1123) | 2.21× |
| L05 | `has_strong_polarity` | `CAV` | 0.0017 (0.0020) | -0.0003 | -0.0000 | +0.0017 | 0.0000 (-0.0024) | 0.0018 (-0.0002) | 0.00× |
| L05 | `has_strong_polarity` | `SAE_latent_zero` | 0.0017 (0.0000) | +0.0017 | +0.0001 | -0.0017 | 0.0244 (+0.0244) | 0.0000 (+0.0000) | ∞ |
| L05 | `has_strong_polarity` | `SAE_wdec_rank1` | 0.0117 (0.0020) | +0.0097 | +0.0019 | -0.0017 | 0.0244 (+0.0220) | 0.0107 (+0.0088) | 2.28× |
| L06 | `has_contrast` | `CAV` | 0.0000 (0.0010) | -0.0010 | -0.0000 | +0.0000 | 0.0000 (-0.0010) | 0.0000 (-0.0010) | — |
| L06 | `has_contrast` | `SAE_latent_zero` | 0.0000 (0.0001) | -0.0001 | +0.0000 | +0.0000 | 0.0000 (+0.0000) | 0.0000 (-0.0001) | — |
| L06 | `has_contrast` | `SAE_wdec_rank1` | 0.0050 (0.0010) | +0.0040 | +0.0007 | +0.0017 | 0.0145 (+0.0135) | 0.0038 (+0.0028) | 3.82× |
| L06 | `has_negation` | `CAV` | 0.0000 (0.0010) | -0.0010 | +0.0000 | +0.0000 | 0.0000 (-0.0003) | 0.0000 (-0.0012) | — |
| L06 | `has_negation` | `SAE_latent_zero` | 0.0050 (0.0027) | +0.0023 | -0.0002 | -0.0017 | 0.0084 (+0.0056) | 0.0042 (+0.0015) | 2.00× |
| L06 | `has_negation` | `SAE_wdec_rank1` | 0.0133 (0.0010) | +0.0123 | +0.0005 | -0.0050 | 0.0336 (+0.0333) | 0.0083 (+0.0071) | 4.05× |
| L06 | `has_strong_polarity` | `CAV` | 0.0017 (0.0010) | +0.0007 | +0.0000 | +0.0017 | 0.0000 (-0.0016) | 0.0018 (+0.0008) | 0.00× |
| L06 | `has_strong_polarity` | `SAE_latent_zero` | 0.0100 (0.0018) | +0.0082 | +0.0011 | +0.0050 | 0.0000 (-0.0033) | 0.0107 (+0.0091) | 0.00× |
| L06 | `has_strong_polarity` | `SAE_wdec_rank1` | 0.0700 (0.0010) | **+0.0690** | +0.0402 | **+0.0167** | 0.0488 (+0.0472) | 0.0716 (+0.0706) | 0.68× |

- **Confronto sulla specificità (`c=1` vs `c=0`):**
  - **`CAV` rank-1:** solo **`L02 has_negation`** raggiunge vera etichetta `"encoding + leverage"` (`lift = +0.0310`, `z ≈ +9.4`, `c1 = 0.0924` vs `c0 = 0.0229`, **`4.03×`**, `Δacc = −0.0050`). Paradosso sufficienza-vs-necessità a **`L02 has_strong_polarity`**: steering molto alto (`step9 = +0.147`), ma ablazione debole e aspecifica (`c1 = 0.0244` vs `c0 = 0.0233`, **`1.05×`**, `Δacc = +0.0050`). A `L05`/`L06` tutti i `CAV` sono inerti (`|lift| ≤ 0.0030`).
  - **`SAE_latent_zero`:** le uniche 2 righe etichettate `"latent necessity > ctrl"` raccontano storie opposte: **`L05 has_negation` (`1512`)** è moderatamente selettiva (`c1 = 0.0924` vs `c0 = 0.0270`, **`3.42×`**, `Δacc = −0.0133`, `firing=1.000`), mentre **`L04 has_strong_polarity` (`913`)** colpisce **esclusivamente frasi senza il concetto (`c1 = 0.0000`, `c0 = 0.0394`)** — prova schiacciante che è una feature di sfondo aspecifica!
  - **`SAE_wdec_rank1`:** effetti enormi ma poco specifici sui layer alti (`L05 has_negation` `1512`: `14.17%` flip, `c1=25.21%`, `c0=11.43%`, `2.21×`, `Δacc=−0.0350`; `L05 has_contrast` `1115`: `6.67%`, `c1=8.70%`, `c0=6.40%`, `1.36×`; `L06 has_strong_polarity` `906`: `7.00%`, `c1=4.88%`, `c0=7.16%`, `0.68×`, e toglierla **aumenta** l'accuracy di `+0.0167`!).

## 6. Opinione sintetica (3 bullet)

- **Cosa regge solidamente:** il fine-tuning porta l'accuracy da test complessivo a **`0.6866`** (gap `R1−R2` di `+0.0739`) e concentra la leva causale dei `CAV` nei layer precoci (**`L02`** e solo parzialmente **`L04`**, con `L05–L06` del tutto inerti in steering: `KL ≤ 0.0005`). **`L02 has_negation`** è l'unico punto di convergenza piena tra encoding (`AUC 0.992`), semanticità nei minimal pairs (`5/6` flip coerenti), steering (`+0.0908`, `z=+4.63`, `d_neg=+0.44`) e ablazione selettiva (`CAV` `c1/c0 = 4.03×`, `W_dec` `5.84×`); inoltre **`L02 has_strong_polarity`** riesce a steering simmetricamente l'asse *estremi vs `neutral`* (`+4.0`: `d_neu=−0.74`, `−4.0`: `d_neu=+0.73`), più pulito che in RoBERTa Base, pur restando poco necessario in ablazione CAV (`c1/c0 = 1.05×`).
- **Dove il segnale è debole, confuso o ambiguo:** i **SAE** (`exp=4`, `max_tokens=24k`, `L0` `4.4–11.9%`) risultano molto meno puliti e sparsi del previsto, con `L04` fermo a `best_epoch=1/5` (`NMSE=0.252`), `cos_to_cav ≤ 0.323` ovunque e latenti target con **`firing_freq` fino al `100%`**. Lo steering ad alta KL resta fortemente fuori target (**10/12 `high_kl_flip_max` su frasi con `has_concept = 0`**), e persino la `"latent necessity > ctrl"` di `L04 has_strong_polarity` (`913`) colpisce **`0.00%` di frasi `c=1` contro `3.94%` di frasi `c=0`**.
- **Sorprese e anomalie da portare nell'analisi cross-modello:** (1) la **netta inversione di segno di `has_negation` tra `L02` e `L04`** (sia in TCAV che in steering Pareto: pro-`negative` a `L02`, pro-`positive`/anti-`neutral` a `L04`, in aperto disaccordo coi minimal pairs!); (2) il **ribaltamento causale tra metodi lungo la profondità**: `CAV` domina a `L02` e muore a `L05–L06`, mentre i latenti/decoder SAE acquisiscono forte leva proprio a `L05–L06` (con persino il controllo random `2808` che batte il latente target `211` a `L06 has_negation`: `+0.0140` vs `+0.0040`, e `L06 has_strong_polarity W_dec` che **migliora** l'accuracy di `+0.0167` quando viene rimosso); (3) il solito **bug `summary_label` hardcoded** `"rank-1 parity vs rand"` in `table6` (maschera effetti enormi come `L05 has_negation` con `lift=+0.1397`, `z ≈ +82`). **Candidato top per il report:** `L02 vs L04 has_negation` (mostra la rotazione/inversione del segno interno) affiancato a `L04 has_strong_polarity` latente `913` (esempio didattico di *falsa necessità* con `c1=0.00%`).