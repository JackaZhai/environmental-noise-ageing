# Independent brain age at first MRI

Template 4B estimates one brain age. It takes the age at MRI, a percentile profile covering the 1,705 imaging-derived phenotypes (IDPs) and a reference table. Clinical and cognitive history do not enter the message. Health records are used locally to screen reference participants. Template 4A estimates the seven clinical ages separately.

The study used Qwen3.8-Flash-Next with temperature zero, thinking disabled and a strict structured response. The model identifier and output budgets are in `config/analysis.yaml`. The MRI command runs offline. All participant inputs, request text, responses, linkage files and estimates belong in approved storage outside the repository. Use a fresh directory for each command.

## Prepare one row per scan

Set `WORK` to an approved working directory. Supply the following UTF-8 files.

| File | Contents |
| --- | --- |
| `scans.csv` | One numeric `eid` per first imaging visit, `sex_code` (0 female, 1 male), date `53-2.0`, age in years `21003-2.0`, fields `12188-2.0`, `134-2.0`, `135-2.0` and all 1,705 instance-2 IDPs. Retain full precision for the quality fields. |
| `catalog.csv` | Export the Supplementary Data 1 worksheet with its original column headings and descriptions. The alternative five-column format is `field_id,slot,block,udi_instance2,label`. The loader verifies slot numbers, labels, field IDs and instance suffixes against the reviewed layout. |
| `events.csv` | One positive record per row with `eid,source,code,date`. Use ISO dates. Follow the source mapping below. A participant can have zero or more events. |
| `folds.csv` | One `eid,paper_fold_1to5` row per participant with the original study calibration assignment. This is a separate partition from the imaging reference folds. |

For hospital records, pair field 41270 codes with 41280 dates at matching array indices and use source `hospital`. Use `registry` for paired 40006 and 40005 records. For fields 20001, 20002 and 6150, use the field number as the source and the corresponding visit date (field 53, visits 0 through 2). For `first`, use the three-character ICD-10 stem as the code and read its first-report date from these instance-0 fields.

| ICD-10 stems in order | Date fields in order |
| --- | --- |
| F00, F01, F02, F03, F20, F31 | 130836, 130838, 130840, 130842, 130874, 130892 |
| G20, G30, G35, G40, G45 | 131022, 131036, 131042, 131048, 131056 |
| I60, I61, I62, I63, I64 | 131360, 131362, 131364, 131366, 131368 |

Use information available through the MRI date. Preserve the first-report date markers. The screening code treats 1902-02-02 and 1903-03-03 as pre-existing and flags 1900-01-01, 1901-01-01, 1909-09-09 and 2037-07-07 as indeterminate. Exact disease and self-report code sets are in [reference.py](../src/noise_agegap_pipeline/brain/reference.py).

```bash
python scripts/brain_age.py prepare \
  --scans "$WORK/scans.csv" --catalog "$WORK/catalog.csv" \
  --events "$WORK/events.csv" --paper-folds "$WORK/folds.csv" \
  --out "$WORK/prepared" --write-requests
```

The parent sample contained 48,710 participants with noise data and first-scan age. Sort by numeric ID and assign imaging folds using the NumPy generator seeded with 20261223 and the permutation modulo five before filtering. For a previously filtered cohort, supply the saved `imaging_fold` values (0–4). Keep participants with sex recorded and at least 1,364 finite IDPs. The study sample spanned ages 45–83.

| Sequential filter | Retained |
| --- | ---: |
| Prediction cohort | 42,970 |
| Operator-confirmed completion, 12188 = 1 | 36,947 |
| Both defect counts and at least one motion measure | 36,943 |
| Available motion measures 25741 and 25742 and the sum of 26568 and 26599 at or below their respective 99th percentiles | 36,118 |
| Both interview counts 134 and 135 nonnegative | 32,506 |
| No prespecified neurological history | 30,785 |
| No prespecified major psychiatric history | 30,677 |
| No indeterminate first-report dates for the screened conditions | 30,677 |

Calculate each quality limit from available observations in the prediction cohort before exclusions. The observed limits were 0.3260348, 0.3697887 and 122, respectively. Only the reference distribution uses the screened subset.

Within each sex, pool eligible references from the four other imaging folds. Each valid observation receives 100 times the fraction below it plus half the fraction tied, rounded to an integer. Missing observations remain `NA`. The profile has 482 rows across 17 sections, including 46 quality measures. The reference table reports median unrounded percentiles for 14 measures in six age bands (45–54, 55–59, 60–64, 65–69, 70–74 and 75–83). Its support check requires 501 valid reference observations per measure and band by default.

Preparation writes `screen.json`, `reference.csv` and `private_link.csv`. Only `--write-requests` creates `requests.jsonl`. A random request key links each message to its participant locally. The message itself remains sensitive. Recreating the linkage file changes the keys, so retain the matched original for replay.

## Recover and calibrate estimates

For archived batch results, resolve retries by request key, verify successful completion and retain exactly one accepted response per key. Export one JSON object per line with `custom_id` and `content`, where content is the returned message string. The [parser](../src/noise_agegap_pipeline/brain/matrix.py) requires a nonempty `inference process` and a positive integer `brain age`. It accepts either key order and unwraps a single complete object in a one-element array, following historical retrieval. The original 256-token budget was raised to 1,024 for 20 truncated and 11 malformed responses. The latter retries also used a format reminder.

```bash
python scripts/brain_age.py collect --link "$WORK/prepared/private_link.csv" \
  --responses "$WORK/accepted.jsonl" --out "$WORK/recovered"

# Alternative entry point for saved ages
python scripts/brain_age.py calibrate --input "$WORK/saved_ages.csv" \
  --out "$WORK/recalibrated"
```

Saved ages require `eid,sex_code,age_at_mri,brain_age,paper_fold_1to5`. If the original calibration labels are unavailable, the preparation command also accepts `--fold-master` in place of `--paper-folds`. Supply the full original row order with `eid,sex_code,chronological_age,mri_age`, the seven `t{1,2,3}_{domain}_age` columns per track in [calibration.py](../src/noise_agegap_pipeline/brain/calibration.py) and `t3_brain_age`. The generator seeded with 20261103 replays the original assignments before restricting to the prediction cohort.

Both paths produce `brain_estimates.csv`. Raw gap is predicted age minus age at MRI. Fit predicted age on an intercept, centered MRI age, its square, sex and the age-by-sex interaction. Fit on four study folds of the full prediction cohort and subtract the held-out expected age from the prediction. The primary outcome is `brain_cal_gap_oof`. The separate linear sensitivity outcome is `brain_gap_linear_age`.

## Link to the shared analyses

Use the [pipeline instructions](usage.md) with `input_agegap_state` set to `residualized`. Point `brain_estimates` in a private paths file to the recovered CSV. The loader matches on `eid`, checks MRI membership and available sex and age fields, then replaces the nervous-system phenotype while preserving the calibrated clinical gaps. Keep baseline age in `chronological_age`. Supply `townsend_imaging` when the imaging noise model uses the archived imaging deprivation variable. The clinical AgeGap file needs the MRI date `53-2.0` for nervous-system follow-up. Use `nervous` in the endpoint system column. Retain centre field `54-0.0` for regional censoring.

For Figure 6c, supply the Figure 6b primary high-noise estimates with `organ,factor,standardized_beta,p_value` and the confidence limits. The command verifies all 128 pairs, applies Benjamini–Hochberg across the family and selects the two most negative slopes per phenotype. Significance does not determine rank.

```bash
python scripts/brain_age.py fig6c --input "$WORK/figure6b.csv" --out "$WORK/figure6c"
```
