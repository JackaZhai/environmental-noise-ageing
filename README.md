# Residential road traffic noise and multi-organ biological age gaps in UK Biobank

## Abstract

Road traffic noise is associated with diverse adverse health outcomes, yet how chronic exposure relates to biological aging across organ systems remains unclear. We applied a large language model (LLM)-based framework integrating multidimensional clinical data to derive overall and system-specific biological-age gaps (AgeGaps) in the UK Biobank (97,374 participants, including 42,970 with a brain MRI-derived nervous-system AgeGap) and in 5,338 US National Health and Nutrition Examination Survey (NHANES) participants. In the UK primary model (*n* = 95,136), cardiovascular AgeGap was higher among participants with both daytime and nighttime noise levels ≥60 dB than among those with both levels <60 dB (β = 0.171 years, 95% confidence interval [CI] 0.053–0.290, Bonferroni-adjusted *P* = 0.038). Among 89,062 participants with complete data on deprivation and air pollution, the estimated difference was 0.192 years before and 0.227 years after additional adjustment (95% CI 0.098–0.357, adjusted *P* = 0.004). In exploratory comparisons across six somatic systems, evidence for heterogeneity depended on adjustment (global *P* = 0.201 in the primary model and 0.00077 in the expanded model). Daytime and nighttime levels were nearly perfectly correlated. None of 21 associations with self-reported noise in NHANES passed false discovery rate correction. Cardiovascular AgeGap was associated with subsequent ischemic heart disease and heart failure. VTCN1 was the only protein associated with high 24-hour noise after correction in the primary models. Among UK participants with high 24-hour exposure, higher exercise, sleep and dietary scores were associated with lower cardiovascular AgeGap. These findings link jointly elevated daytime and nighttime traffic noise to a modest difference in cardiovascular AgeGap.

## Analysis workflow

The Python package, `noise_agegap_pipeline`, provides ten modules:

| Module | Purpose |
| --- | --- |
| `data_preparation` | Cohort assembly, covariate recoding, and noise-profile definitions |
| `age_inference` | Biological-age inference using the saved prompt and an OpenAI-compatible API |
| `agegap_phenotyping` | AgeGap construction and phenotype evaluation |
| `noise_agegap` | Noise–AgeGap association models |
| `robustness` | Robustness and sensitivity analyses |
| `correlation_structure` | Inter-system AgeGap correlation and structure analyses |
| `clinical_outcomes` | Incident-disease risk sets and Cox models |
| `proteomics` | Noise–protein and protein–AgeGap association analyses |
| `bridge_enrichment` | Exploratory bridge-protein prioritization and enrichment audit |
| `reporting` | Analysis-table and figure-source-data export |

The primary noise profiles use a 60 dB threshold for daytime and nighttime exposure:

| Profile | Daytime noise | Nighttime noise |
| --- | --- | --- |
| NC | <60 dB | <60 dB |
| ND | ≥60 dB | <60 dB |
| NN | ≥60 dB | ≥60 dB |

The separate Low/High contrast uses `Lden <60 dB` versus `Lden ≥60 dB`; the historical `L24h` alias is recorded in `config/fields.yaml`.

## Repository structure

```text
config/                     Analysis settings, UK Biobank field mappings,
                            saved inference prompt, and example input paths
docs/                       Usage, example documentation, and package provenance
examples/example_01/        Fictional input.json / output.json pair
examples/example_02/        Fictional input.json / output.json pair
examples/example_03/        Fictional input.json / output.json pair
scripts/                    Pipeline entry point, synthetic-data generator,
                            legacy-comparison tool, and R helpers
src/noise_agegap_pipeline/  Modular Python implementation
tests/                      Data-contract and statistical-consistency tests
requirements.txt            Supported Python dependency ranges
requirements-tested.txt     Verified direct dependency versions
pyproject.toml              Package metadata and command-line entry point
FILE_MANIFEST_SHA256.txt     SHA-256 checksums for the distributed files
```

## Installation

Python 3.9 or later is required. From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-tested.txt
python -m pip install -e .
```

On Windows, activate the environment with `.venv\Scripts\activate`.

The installation above uses the dependency versions verified for this package. `requirements.txt` and `pyproject.toml` record the supported version ranges.

R with `survival` is required for the configured Cox proportional-hazards diagnostics. The separate enrichment step uses R with `clusterProfiler` and `qvalue`.

## Quick start with synthetic data

Run these commands from the repository root:

```bash
# Generate synthetic inputs.
python scripts/make_synthetic_test_data.py --output-dir tests/fixtures

# Inspect the available modules and check the input paths.
python scripts/run_pipeline.py list
python scripts/run_pipeline.py check --paths config/paths.example.yaml

# Execute the reduced workflow (19 bootstrap replicates).
python scripts/run_pipeline.py run --paths config/paths.example.yaml --smoke

# Run the automated tests.
python -m pytest -q
```

The smoke workflow writes to `results/smoke/`, including timestamped run manifests with input/output hashes and software versions. It excludes live LLM inference. Generated inputs, results, and the local environment are ignored by Git.

For individual modules, controlled-data configuration, LLM inference, and the separate R enrichment command, see [the usage guide](docs/usage.md).

## Data and inference examples

UK Biobank participant-level data are accessed separately through the [UK Biobank access process](https://www.ukbiobank.ac.uk/enable-your-research/apply-for-access). Study-result reproduction requires authorized participant data and the study-specific inputs described in the manuscript Methods.

The three input/output pairs in `examples/` are hand-authored fictional schema examples. Generated test fixtures are also synthetic. See [the inference-example documentation](docs/inference_output_examples.md) for the complete field schema.

## Data protection and release checks

The distribution contains code, field mappings, documentation, and three fictional schema examples. Participant-level UK Biobank data, individual AgeGaps, clinical-event dates, protein measurements, inference responses, and local run manifests must remain in the authorized research environment. UK Biobank field identifiers in the configuration describe variables; the configuration supplies no participant measurements.

Use the reviewed distribution manifest to check or rebuild the release:

```bash
python scripts/audit_distribution.py
python scripts/audit_distribution.py --build ../environmental-noise-ageing.zip
```

The release tool accepts only the files and SHA-256 hashes recorded in `FILE_MANIFEST_SHA256.txt`, checks their allowed paths and formats, and excludes all other local files. Review any content change before updating the manifest. Git ignore rules provide an additional barrier for local data and outputs. Upload the reviewed release contents rather than the wider research workspace.

Live LLM inference transmits the structured health profile to the configured API endpoint. Use authorized saved age estimates for controlled-data analyses unless the endpoint and transmission are covered by the applicable UK Biobank agreement and institutional approvals. The noise-field exclusion check is an exposure-blinding safeguard; privacy review covers all participant fields.

See [the data-safety audit](docs/ukb_data_safety.md) for the checked contents and data-flow findings.

## LLM configuration

Current manuscript inference uses **`Qwen3.8-Flash-Next`** (API call identifier `qwen3.8-flash` in `config/analysis.yaml`), `temperature = 0`, `enable_thinking = false`, strict JSON Schema structured outputs, and local deployment on NVIDIA DGX Spark hardware with no task-specific fine-tuning. Residential noise fields, air-pollution indicators, deprivation indices, proteomics, and post-baseline diagnoses are excluded from all inference profiles. API credentials (when invoking an OpenAI-compatible local or authorized endpoint) are read from `LLM_API_KEY` and `LLM_BASE_URL` in the local environment.

- **Manuscript prompt templates (Supplementary Notes 4A, 4B, 4C):** Verbatim track-specific English prompts used for the UK Biobank baseline clinical cohort (7 integer ages), UK Biobank clinical + brain MRI cohort (8 integer ages; brain age used for formal analyses), and US NHANES external evaluation cohort (7 integer ages) are archived in [docs/prompt_templates.md](docs/prompt_templates.md).
- **Historical configuration note:** An earlier exploratory repository release configured `DeepSeek-V3-0324` (`temperature = 0.1`) together with the legacy 8-key prompt schema in `config/prompt.txt` and fictional schema fixtures in `examples/`. That earlier configuration was superseded prior to final manuscript inference; `config/prompt.txt` and `examples/` are retained solely for backwards compatibility with the synthetic schema unit tests.

Live inference requires explicit selection of `age_inference` together with `--invoke-api`. Default runs use saved age estimates or AgeGaps according to `config/analysis.yaml`.

## Contact

For questions about the code, please open a GitHub issue. Questions about the study or access to study-specific materials should be directed to the corresponding authors listed in the manuscript.
