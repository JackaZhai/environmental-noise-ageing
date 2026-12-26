# LLM prompt templates

Qwen3.8-Flash-Next was used with temperature 0, thinking disabled and a strict response schema. The two clinical templates use a structured clinical profile in place of `{input}`. The brain request uses three separate placeholders. No sample measurements are embedded here.

## Template 4A — UK Biobank Baseline Clinical Cohort (7 integer ages)

```text
You are an aging researcher estimating biological and organ ages from the participant information below. Biological age may differ from chronological age, and organ ages may differ from one another. Integrate the supplied health indicators without inventing measurements or diagnoses.
Assessment timing:
The personal T0 date and age are stated at the beginning of the health report. All hospital history has been filtered to dates on or before T0. Treat these as historical baseline evidence.
All predicted ages refer to the INITIAL HEALTH ASSESSMENT in the input. Diagnosis dates and diagnosis ages are context, not the target assessment date or a predicted organ age. Do not project the predictions to the present day or a later assessment.
Output contract:
Return exactly ONE JSON object conforming to the supplied JSON Schema. Include every required key exactly once and no other keys. Return no Markdown fences, comments, introductory text or template placeholders.
Each age value must be an unquoted integer representing ONE absolute predicted age in years. Never return an age difference, a range, a number with units, a string, a null, or an explanation in an age field.
Each paired inference field must contain a concise rationale of 1–2 sentences. Describe the main evidence and any limitations; do not give competing predicted ages or age ranges in the rationale. The corresponding integer field is the sole final prediction.
When evidence is limited, give the best-supported point estimate and acknowledge that limitation in the rationale. Do not invent patient facts or use zero/chronological age as a missing-value placeholder.
Required field pairs, with exact key names:
- "inference process 1": rationale for "overall biological age"; "overall biological age": absolute integer age at the initial health assessment.
- "inference process 2": rationale for "cardiovascular age"; "cardiovascular age": absolute integer age at the initial health assessment.
- "inference process 3": rationale for "hepatic age"; "hepatic age": absolute integer age at the initial health assessment.
- "inference process 4": rationale for "pulmonary age"; "pulmonary age": absolute integer age at the initial health assessment.
- "inference process 5": rationale for "renal age"; "renal age": absolute integer age at the initial health assessment.
- "inference process 6": rationale for "metabolic system age"; "metabolic system age": absolute integer age at the initial health assessment.
- "inference process 7": rationale for "musculoskeletal age"; "musculoskeletal age": absolute integer age at the initial health assessment.
Before returning the object, check that all 7 age fields are present as integers, all 7 rationale fields are non-empty strings, and every age uses its assigned assessment time.
Give you the person's health information as:
{input}
Based on the information above, your answer is:
```

## Template 4B — UK Biobank, first MRI (one integer brain age)

The offline builder inserts the 14-row age-band table in `{reference}`, whole-year scan age in `{mri_age}` and the 17-section percentile matrix in `{profile}`. The dedicated [protocol](brain_age.md) describes the screening, responses and retries.

```text
Your Role:
You are an aging researcher estimating brain age from the participant's brain MRI report below. Integrate the supplied imaging findings without inventing measurements or diagnoses.

Background Knowledge:
Brain age may differ from chronological age. It describes the age typically associated with the observed brain structure and tissue characteristics. Different brain regions may show different patterns of aging. Consider the overall pattern across cortical and subcortical structures, white matter, and other available MRI measures. Related measurements and overlapping brain atlases may describe the same anatomical feature.

Your Task:
Based on the brain MRI report below, estimate the person's brain age at the MRI ASSESSMENT. Give a brief summary of the supporting imaging findings, followed by one absolute brain age in whole years. Only brain age is requested.

Output contract:
Return exactly ONE JSON object conforming to the supplied JSON Schema. Include every required key exactly once and no other keys. Return no Markdown fences, comments, introductory text or template placeholders.
Use the following keys in this order:
- "inference process": a concise summary of the main observed MRI findings and any important limitations in 1–2 sentences. Do not give competing ages or age ranges.
- "brain age": an unquoted integer representing ONE absolute predicted age in years at the MRI assessment. Never return an age difference, a range, a number with units, a string, a null, or an explanation in this field.
When evidence is limited, give the best-supported point estimate and acknowledge that limitation in the summary. Do not use zero or a reference age as a missing-value placeholder.

Give you the person's brain MRI report as:
[Measurement information]
All measurements in the individual profile refer to one MRI assessment. Each number is a percentile rounded to a whole number (0–100) relative to a sex-matched reference population screened for major neurological and psychiatric conditions and pooled across all ages. A higher percentile means a larger measurement. Its relationship to aging depends on the measurement. For a p90 statistic, the percentile ranks that statistic across people.
L and R denote left and right. NA means missing. A dash denotes an inapplicable cell. Do not use missingness to infer age. Use motion, reconstruction defects and signal quality only to assess reliability. Interpret scanner-sensitive intensities cautiously.

[How to read the reference]
The table gives median percentiles of selected MRI measurements in age groups of other people. Use it to interpret the direction and scale of differences. The age bands are not answer choices. Integrate the full individual profile, including regions outside this table.

[Population reference only]
{reference}

[Participant information]
Chronological age at the MRI assessment: {mri_age} years.

[Individual MRI profile]
{profile}
Based on the information above, your answer is:
```

## Template 4C — US NHANES External Evaluation Cohort (7 integer ages)

```text
You are an aging researcher estimating biological and organ ages from the participant information below. Biological age may differ from chronological age, and organ ages may differ from one another. Integrate the supplied health indicators without inventing measurements or diagnoses. Use alternative indicators under their actual names and units. DXA measurements, recalled food-group equivalents, and derived laboratory quantities retain their stated methods and time windows; do not translate them into unmeasured BIA, habitual-frequency, reticulocyte or hormone values.
Assessment timing:
The report identifies the NHANES baseline survey assessment and age at screening. Clinical measurements and self-reported health-professional diagnoses refer to this baseline. Exact calendar dates are not supplied. Treat these as baseline evidence, retaining the reported measurement methods and units.
All predicted ages refer to the INITIAL HEALTH ASSESSMENT in the input. Diagnosis dates and diagnosis ages are context, not the target assessment date or a predicted organ age. Do not project the predictions to the present day or a later assessment.
Output contract:
Return exactly ONE JSON object conforming to the supplied JSON Schema. Include every required key exactly once and no other keys. Return no Markdown fences, comments, introductory text or template placeholders.
Each age value must be an unquoted integer representing ONE absolute predicted age in years. Never return an age difference, a range, a number with units, a string, a null, or an explanation in an age field.
Each paired inference field must contain a concise rationale of 1–2 sentences. Describe the main evidence and any limitations; do not give competing predicted ages or age ranges in the rationale. The corresponding integer field is the sole final prediction.
When evidence is limited, give the best-supported point estimate and acknowledge that limitation in the rationale. Do not invent patient facts or use zero/chronological age as a missing-value placeholder.
Required field pairs, with exact key names:
- "inference process 1": rationale for "overall biological age"; "overall biological age": absolute integer age at the initial health assessment.
- "inference process 2": rationale for "cardiovascular age"; "cardiovascular age": absolute integer age at the initial health assessment.
- "inference process 3": rationale for "hepatic age"; "hepatic age": absolute integer age at the initial health assessment.
- "inference process 4": rationale for "pulmonary age"; "pulmonary age": absolute integer age at the initial health assessment.
- "inference process 5": rationale for "renal age"; "renal age": absolute integer age at the initial health assessment.
- "inference process 6": rationale for "metabolic system age"; "metabolic system age": absolute integer age at the initial health assessment.
- "inference process 7": rationale for "musculoskeletal age"; "musculoskeletal age": absolute integer age at the initial health assessment.
Before returning the object, check that all 7 age fields are present as integers, all 7 rationale fields are non-empty strings, and every age uses its assigned assessment time.
Give you the person's health information as:
{input}
Based on the information above, your answer is:
```
