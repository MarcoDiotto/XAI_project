# Cross-Model Asset Build — Audit Checks

## 1. Loaded Artifacts & Bug Guards
- **RoBERTa Base** `table6.summary_label` dropped on load (observed `SAE_wdec_rank1` labels: `['rank-1 parity vs rand']`); `z_vs_null` and `c1/c0` recomputed numerically.
- **RoBERTa Base** (`RB`): loaded `9` required + `6` optional CSVs from `RoBERTa`; layers `['L03', 'L07', 'L12']` (aligned E/M/F: `{'Early': 'L03', 'Mid': 'L07', 'Final': 'L12'}`).
- **RoBERTa-FT** `table6.summary_label` dropped on load (observed `SAE_wdec_rank1` labels: `['rank-1 parity vs rand']`); `z_vs_null` and `c1/c0` recomputed numerically.
- **RoBERTa-FT** (`RFT`): loaded `9` required + `6` optional CSVs from `RoBERTa_ft_5070`; layers `['L03', 'L07', 'L12']` (aligned E/M/F: `{'Early': 'L03', 'Mid': 'L07', 'Final': 'L12'}`).
- **DistilBERT Base** `table6.summary_label` dropped on load (observed `SAE_wdec_rank1` labels: `['rank-1 parity vs rand']`); `z_vs_null` and `c1/c0` recomputed numerically.
- **DistilBERT Base** (`DB`): loaded `9` required + `6` optional CSVs from `DistilBERT`; layers `['L02', 'L04', 'L05', 'L06']` (aligned E/M/F: `{'Early': 'L02', 'Mid': 'L04', 'Final': 'L06'}`).
- **DistilBERT-FT** `table6.summary_label` dropped on load (observed `SAE_wdec_rank1` labels: `['rank-1 parity vs rand']`); `z_vs_null` and `c1/c0` recomputed numerically.
- **DistilBERT-FT** (`DFT`): loaded `9` required + `6` optional CSVs from `DistilBERT_ft_5070`; layers `['L02', 'L04', 'L05', 'L06']` (aligned E/M/F: `{'Early': 'L02', 'Mid': 'L04', 'Final': 'L06'}`).

## 2. Dataset Size Verification (`table1_concept_prevalence.csv`)
- **RoBERTa Base**: `102,193` total (train_all=93,553, val_all=4,320, test_all=4,320) — **OK (matches 102,193)**
- **RoBERTa-FT**: `102,193` total (train_all=93,553, val_all=4,320, test_all=4,320) — **OK (matches 102,193)**
- **DistilBERT Base**: `102,193` total (train_all=93,553, val_all=4,320, test_all=4,320) — **OK (matches 102,193)**
- **DistilBERT-FT**: `102,193` total (train_all=93,553, val_all=4,320, test_all=4,320) — **OK (matches 102,193)**

## 3. `class_idx` Mapping Check (`raw_tcav.csv`)
- **RoBERTa Base**: `0=negative, 1=neutral, 2=positive`
- **RoBERTa-FT**: `0=negative, 1=neutral, 2=positive`
- **DistilBERT Base**: `0=positive, 1=neutral, 2=negative`
- **DistilBERT-FT**: `0=negative, 1=neutral, 2=positive`
- **Warning (handled safely)**: `class_idx` integer encoding differs across models. `build_report_assets.py` never indexes by `class_idx`.

## 4. `table5a` vs `raw_dose_response` Consistency Check
- **RoBERTa Base**: max `|Δtest_flip_rate|` = `0.00000`, max `|Δkl_div|` = `0.00000`, max `|Δrnd_flip|` = `0.00430` (table5a kept strictly separate from dose-response).
- **RoBERTa-FT**: max `|Δtest_flip_rate|` = `0.00000`, max `|Δkl_div|` = `0.00000`, max `|Δrnd_flip|` = `0.00240` (table5a kept strictly separate from dose-response).
- **DistilBERT Base**: max `|Δtest_flip_rate|` = `0.00000`, max `|Δkl_div|` = `0.00000`, max `|Δrnd_flip|` = `0.00520` (table5a kept strictly separate from dose-response).
- **DistilBERT-FT**: max `|Δtest_flip_rate|` = `0.00000`, max `|Δkl_div|` = `0.00000`, max `|Δrnd_flip|` = `0.00170` (table5a kept strictly separate from dose-response).

## 5. Pareto Steering & Qualitative Off-Target Summary
- **RoBERTa Base**: Pareto ok `12/18` (fallback `6`), `lift>0`: `11/18`, `>2σ`: `5/18`, `|α|=4`: `8/18`; `qual2 high_kl_flip_max` off-target (`has_concept=0`): **`8/9`**
- **RoBERTa-FT**: Pareto ok `15/18` (fallback `3`), `lift>0`: `10/18`, `>2σ`: `1/18`, `|α|=4`: `8/18`; `qual2 high_kl_flip_max` off-target (`has_concept=0`): **`8/9`**
- **DistilBERT Base**: Pareto ok `18/24` (fallback `6`), `lift>0`: `11/24`, `>2σ`: `5/24`, `|α|=4`: `12/24`; `qual2 high_kl_flip_max` off-target (`has_concept=0`): **`9/12`**
- **DistilBERT-FT**: Pareto ok `20/24` (fallback `4`), `lift>0`: `15/24`, `>2σ`: `6/24`, `|α|=4`: `17/24`; `qual2 high_kl_flip_max` off-target (`has_concept=0`): **`10/12`**

## 6. SAE Diagnostics Snapshot (excluded from Table 1 by design)
- **RoBERTa Base**: L03: NMSE=0.0558, L0=2.29%, dead=0.02%, ep=20/20, KL=0.03984, agree=0.9083 | L07: NMSE=0.0507, L0=2.80%, dead=5.00%, ep=10/14, KL=0.03203, agree=0.9033 | L12: NMSE=0.0620, L0=2.53%, dead=3.60%, ep=6/10, KL=0.00185, agree=0.9750
- **RoBERTa-FT**: L03: NMSE=0.0477, L0=2.59%, dead=0.10%, ep=20/20, KL=0.03768, agree=0.9317 | L07: NMSE=0.0580, L0=3.57%, dead=1.84%, ep=8/12, KL=0.03348, agree=0.9267 | L12: NMSE=0.0889, L0=3.52%, dead=0.08%, ep=7/11, KL=0.00186, agree=0.9850
- **DistilBERT Base**: L02: NMSE=0.0882, L0=11.79%, dead=0.00%, ep=8/8, KL=0.00643, agree=0.9383 | L04: NMSE=0.1082, L0=11.51%, dead=0.20%, ep=5/8, KL=0.00221, agree=0.9683 | L05: NMSE=0.0449, L0=7.89%, dead=21.78%, ep=5/8, KL=0.00043, agree=0.9783 | L06: NMSE=0.1383, L0=2.46%, dead=41.54%, ep=2/6, KL=0.00086, agree=0.9733
- **DistilBERT-FT**: L02: NMSE=0.0957, L0=11.85%, dead=0.00%, ep=8/8, KL=0.02177, agree=0.9267 | L04: NMSE=0.2516, L0=10.43%, dead=1.14%, ep=1/5, KL=0.02441, agree=0.9033 | L05: NMSE=0.0826, L0=9.06%, dead=9.47%, ep=3/7, KL=0.00153, agree=0.9800 | L06: NMSE=0.1133, L0=4.37%, dead=10.77%, ep=2/6, KL=0.00119, agree=0.9783

## 7. Notable Erasure Anomalies (`table6`, recomputed numerically)
- **RoBERTa Base** max `SAE_wdec_rank1`: `L07 has_negation` (id `5622`): lift=`+0.3797`, z=`+32.18`, c1=`0.5042`, c0=`0.3680`, Δacc=`-0.0783`.
- **RoBERTa-FT** max `SAE_wdec_rank1`: `L07 has_negation` (id `5754`): lift=`+0.2309`, z=`+47.12`, c1=`0.4202`, c0=`0.1913`, Δacc=`-0.1233`.
- **RoBERTa-FT** low-specificity `SAE_latent_zero`: `L12 has_negation` (id `3089`): lift=`+0.1443`, c1=`0.2353`, c0=`0.1227`.
- **DistilBERT Base** max `SAE_wdec_rank1`: `L04 has_negation` (id `899`): lift=`+0.2889`, z=`+41.87`, c1=`0.6639`, c0=`0.2017`, Δacc=`-0.0517`.
- **DistilBERT-FT** max `SAE_wdec_rank1`: `L05 has_negation` (id `1512`): lift=`+0.1397`, z=`+82.18`, c1=`0.2521`, c0=`0.1143`, Δacc=`-0.0350`.
- **DistilBERT-FT** low-specificity `SAE_latent_zero`: `L04 has_strong_polarity` (id `913`): lift=`+0.0338`, c1=`0.0000`, c0=`0.0394`.
