# Residential road traffic noise and multi-organ biological age gaps in UK Biobank

## Abstract

Road traffic noise is associated with diverse adverse health outcomes, yet how chronic exposure relates to biological aging across organ systems remains unclear. We applied a large language model (LLM)-based framework using clinical profiles and, for brain age, MRI measurements and age at imaging to derive overall and system-specific biological-age gaps (AgeGaps) in the UK Biobank (97,373 participants with somatic AgeGaps and 42,970 with a neuroimaging-derived nervous-system AgeGap) and in 5,338 US National Health and Nutrition Examination Survey (NHANES) participants. In the UK Biobank, cardiovascular AgeGap was higher among participants with both daytime and nighttime noise levels ≥60 dB than among those with both levels <60 dB (β = 0.171 years, 95% confidence interval [CI] 0.052–0.290, Bonferroni-adjusted P = 0.039). This difference persisted after additional adjustment for neighborhood deprivation and air pollution (β = 0.224 years, 95% CI 0.095–0.353, Bonferroni-adjusted P = 0.005). A directionally consistent association between occupational very loud noise and cardiovascular AgeGap was also observed in NHANES (β = 0.388 years, P = 0.016). Noise-exposure profiles were associated with distinct patterns of incident disease, while system-specific AgeGaps were associated with corresponding incident outcomes. Proteomic analyses identified VTCN1 as a noise-associated protein, while exploratory pathway analyses suggested immune- and vascular-related molecular processes. Lifestyle–AgeGap associations were broadly concordant across the two cohorts, with higher physical activity and sleep scores linked to lower AgeGaps among noise-exposed participants. These findings indicate that road traffic noise is associated with selective rather than uniform patterns of biological aging across physiological systems, with cardiovascular AgeGap showing the most consistent relationship. A multisystem biological-age framework may provide a complementary physiological perspective for understanding the health implications of chronic environmental noise.

## Analysis workflow

Start with the [independent MRI workflow](docs/brain_age.md) to prepare or replay the brain phenotype before running the shared analysis modules.

The Python package, `noise_agegap_pipeline`, provides ten modules:

| Module | Purpose |
| --- | --- |
| `data_preparation` | Cohort assembly, covariate recoding, and noise-profile definitions |
| `age_inference` | Clinical age inference with Template 4A. The MRI track uses the separate offline entry point below. |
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

## Clinical and MRI age estimation

The manuscript uses **Qwen3.8-Flash-Next**. Template 4A returns seven ages from baseline clinical profiles. The independent brain request, Template 4B, receives the age at the first MRI, a sex-specific reference table and 1,705 MRI measurement positions. Template 4C covers the seven clinical phenotypes in NHANES. The clinical profiles, cognitive test scores and residential exposures are absent from the brain prompt.

The revised brain estimates used batch inference on Alibaba Cloud Model Studio in Beijing. This repository supports offline preparation and replay. It ships no credentials, private IDs, reference measurements, personal profiles or responses. The MRI commands never make API calls. Clinical API use still requires explicit authorization and the opt-in flag in the [usage guide](docs/usage.md).

See the [V1-B workflow and file definitions](docs/brain_age.md) and [prompt templates](docs/prompt_templates.md). The eight-output examples are historical parser fixtures only. For the publication analysis, supply the original seven clinical AgeGaps and the calibrated MRI results in a separate file. The generic synthetic smoke run exercises the software without reproducing the study sample.

## Contact

For questions about the code, please open a GitHub issue. Questions about the study or access to study-specific materials should be directed to the corresponding authors listed in the manuscript.
