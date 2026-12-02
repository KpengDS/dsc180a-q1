# Order and Selection Sensitivity in In-Context Learning

Individual UC San Diego DSC 180A Quarter 1 research project based on
[Order Matters: Rethinking Prompt Construction in In-Context Learning](https://arxiv.org/abs/2511.09700).
I study how AG News classification accuracy varies when eight training
demonstrations are reordered, compared with replacing the demonstration set
under a shared positional permutation. No model training is performed.

The completed **Qwen2.5-1.5B Base 10×10×500 experiment** contains 50,000 verified
predictions. This is an explicitly documented adaptation, not exact numerical
replication of the paper.

- [Final research report](report/final_report.md) and [printable PDF](output/pdf/dsc180a_q1_final_report.pdf)
- [Methodology](report/methodology.md), [frozen Base protocol](report/base_smoke_protocol.md), and [resume design](report/resume_support.md)

## Results

| Base experiment | Sets × permutations × articles | Mean accuracy | Order (pp) | Selection (pp) | Selection/order | Parse failures |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Pilot | 2×3×10 | 73.33% | 4.71405 | 0.00000 | 0.00000 | 0/60 |
| Intermediate | 5×5×100 | 71.36% | 2.28182 | 1.50924 | 0.66142 | 28/2,500 |
| Base 200 | 5×5×200 | 71.92% | 2.16867 | 1.61177 | 0.74321 | 9/5,000 |
| Final | 10×10×500 | **74.24%** | **2.22293** | **2.26122** | **1.01722** | **500/50,000** |

Final accuracy is 37,120/50,000. All 500 unique articles (125 per class) recur
across 100 configurations. Order sensitivity is the mean row standard deviation
of the accuracy matrix; selection sensitivity is the mean column standard
deviation, both with population `ddof=0`. The ratio is selection/order, or null
when order is zero. These are descriptive measures, not significance tests.

The published Qwen2.5-1.5B/AG News row reports 0.911 and 0.729 percentage points
for order and selection (Appendix Table 4); their calculated ratio is 0.80022.
The adapted reproduction has similar order and selection magnitudes internally,
but does not reproduce those absolute values. See the report for protocol differences.

Saved-prediction inference took 50,677.225 seconds (14h 4m 37s). Elapsed wall time
was 176,027.406 seconds (48h 53m 47s), including intentional pauses and five
execution attempts. It is not a continuous-runtime benchmark. Smaller studies
use different test samples, so their aggregate comparisons are not fully paired.

## Repository structure

```text
src/                    Dataset, prompt/parser, model runtime, design, runner, audit
experiments/            Pinned JSON configurations (base_final.json is 10×10×500)
tests/                  Offline unit and mocked integration tests
scripts/                Resume compatibility launcher and report builders
report/                 Final report, figures, aggregate analysis, historical notes
output/pdf/             Printable final report
results/                Small plans, manifests, CSVs, summaries and environments
requirements.txt        Direct inference dependency pins
requirements-report.txt Optional isolated report-build dependencies
```

Large raw predictions, checksummed journals, runtime source snapshots, detailed
local audits, model weights, datasets, caches, virtual environments, and secrets
stay local and ignored. Existing results are preserved. Small result files are
retained for inspection; a fresh clone cannot audit historical raw records unless
those records are separately supplied or the run is reproduced.

## Setup

Use Python **3.11–3.13**; the recorded inference environment used **3.13.1**.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

Tests use mocked inference and do not download or run a model. Direct pins include
PyTorch 2.7.1, Transformers 4.52.4, Datasets 3.6.0 and Hugging Face Hub 0.33.4.
Per-run `environment.txt` files record transitive packages; `requirements.txt` is
not a full environment lock.

Pinned identities:

- Model: `Qwen/Qwen2.5-1.5B@8faed761d45a263340a0528343f099c05c9a4323`.
- Dataset: `fancyzhx/ag_news@eb185aade064a813bc0b7f42de02595523103ca4`.

The tested system was an M3 MacBook Air with 16 GB unified memory, MPS/BF16,
batch size one. BF16 weights need roughly 3 GB plus runtime memory. First use
downloads public weights and data into ignored `models/` and `data/` directories.
CPU/FP32 is supported by the runner but changes the recorded numerical protocol;
identical results across devices and software versions are not guaranteed.

Dataset inspection only:

```bash
python -m src.inspect_ag_news --revision eb185aade064a813bc0b7f42de02595523103ca4
```

## Reproduce experiments

These commands **run inference**. Choose a fresh output path; existing directories
are not overwritten. Always pass the Base configuration explicitly.

```bash
# Paired small Base pilot: 60 predictions
python -m src.experiment --config experiments/base_pilot.json \
  --paired-plan results/pilot/plan.json --output-dir results/reproduced_base_pilot

# Intermediate: 2,500 predictions
python -m src.experiment --config experiments/base_intermediate.json \
  --output-dir results/reproduced_base_intermediate

# Base 200: 5,000 predictions
python -m src.experiment --config experiments/base_200.json \
  --output-dir results/reproduced_base_200

# Final: 50,000 predictions; caffeinate is a macOS utility
caffeinate -i python -m src.experiment --config experiments/base_final.json \
  --output-dir results/reproduced_final
```

All use seed 180, two training examples per class, canonical alphabetical
label/text sorting, shared unique positional permutations, and common stratified
test articles sampled without replacement. The plain Base prompt ends in `Label:`;
articles are JSON-quoted and truncated to 1,000 characters. Greedy single-beam
generation permits 12 new tokens. First newline/EOS closes the completion.
Only exact canonical class names, ignoring case and surrounding whitespace,
are accepted. Invalid outputs count as incorrect. No chat template is used.

### Interrupt and resume

Send Ctrl+C to the Python experiment process and wait for its graceful exit.
Repeat the same configuration and output path with this launcher:

```bash
caffeinate -i python scripts/resume_json_metadata.py \
  --config experiments/base_final.json --output-dir results/reproduced_final --resume
```

The launcher only normalizes runtime metadata to its saved JSON representation
(tuple labels become lists). It does not edit the original runner or remove
validation checks. Resume validates configuration, plan, pipeline hashes,
environment, runtime, completed records and checksums before appending, skips
completed predictions, and rejects inconsistencies. Do not alter the environment
or pipeline between attempts. Writer locks prevent concurrent writers. Predictions
are fsynced incrementally and aggregate files are written atomically.

### Offline verification

After a reproduced run completes, with the pinned dataset/tokenizer cached:

```bash
python -m src.verify_base_results results/reproduced_final
```

This loads no model weights and performs no inference. It verifies all record
keys, ground truth, reconstructed prompts/token counts, decoded outputs, strict
parser decisions, correctness, timing, CSV results and independently calculated
summary metrics. This audit expects the recorded MPS/BF16 Base protocol. It writes
a new `verification.json` and refuses to overwrite an existing one. Original local
verification passed for all 50,000 records and 100 configurations. The public
[analysis aggregate](report/final_analysis.json) records the audit outcome and
hashes of its source artifacts; it does not replace the full local audit.

## Build the report without inference

Keep report dependencies separate from the recorded inference environment:

```bash
python3 -m venv .venv-report
.venv-report/bin/python -m pip install -r requirements-report.txt
.venv-report/bin/python scripts/build_final_report.py
```

The builder reads `report/final_report.md` and the shipped verified aggregate
`report/final_analysis.json`; it creates PNG/SVG figures and the PDF. It does not
load datasets, tokenizers, or weights. Refreshing the aggregate with
`python scripts/prepare_final_analysis.py` additionally requires the original
local audit files. Historical result notes and the checkpoint report are preserved.

## Limitations

One seed, one English dataset and one small Base model do not support general
claims. Shared articles and crossed configurations create dependence; 50,000
outcomes are not 50,000 independent examples. No statistical significance or
equivalence is claimed. The strict parser remains unchanged despite invalid
aliases such as `Science/Tech`.

The final design dimensions match Section 3, but the paper describes oversampling
for balance whereas this project samples without replacement. Its exact prompt,
parser, per-class demonstration allocation, seed/indices, truncation, checkpoint,
numerical settings, sorting details and `ddof` are unconfirmed. Section 4 ordering
optimization is outside scope. The Instruct pilot used different prompt/parser
protocols and does not isolate a model-only effect.

## AI Usage Statement

AI coding assistants (Claude Code, GitHub Copilot, and Gemini/Antigravity) were
used to assist with boilerplate code structuring, unit test generation, debugging,
and report formatting. All experimental design, execution, verification, and
final analysis were reviewed and validated by Kangxin Peng.
