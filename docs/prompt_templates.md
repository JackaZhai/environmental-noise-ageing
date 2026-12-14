# Manuscript LLM Prompt Templates (Supplementary Notes 4A–4C)

These verbatim fixed instruction templates were used for participant-level biological-age inference with `Qwen3.8-Flash-Next` (model identifier `qwen3.8-flash`, `temperature = 0`, `enable_thinking = false`, strict JSON Schema output, local inference on NVIDIA DGX Spark hardware). The `{input}` placeholder is replaced with one participant's structured health profile per request.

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

## Template 4B — UK Biobank Clinical + Brain MRI Cohort (8 integer ages; brain age used for formal analyses)

```text
You are an aging researcher estimating biological and organ ages from the participant information below. Biological age may differ from chronological age, and organ ages may differ from one another. Integrate the supplied health indicators without inventing measurements or diagnoses.
Assessment timing:
The personal T0 date and age are stated at the beginning of the health report. All hospital history has been filtered to dates on or before T0. Treat these as historical baseline evidence.
Use the measurement-timing statement in the input. Overall biological age and all non-brain organ ages refer to the INITIAL HEALTH ASSESSMENT. Only brain age refers to the MRI ASSESSMENT. Do not add the elapsed years to non-brain ages or project them to the MRI date. Do not treat earlier health measurements and later MRI measurements as contemporaneous.
Output contract:
Only brain age from this joint track is used for formal research. The required overall and non-brain age fields are technical outputs; authoritative overall and non-brain results come from a separate health-only request for the same participant.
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
- "inference process 8": rationale for "brain age"; "brain age": absolute integer age at the MRI assessment.
Before returning the object, check that all 8 age fields are present as integers, all 8 rationale fields are non-empty strings, and every age uses its assigned assessment time.
Give you the person's health information as:
{input}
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
