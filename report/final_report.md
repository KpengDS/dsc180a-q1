# Order and Selection Sensitivity in Eight-Shot AG News Classification

Individual research project | Author: Kangxin Peng | Domain D25 | Mentor: Prof. Jingbo Shang | UC San Diego DSC 180A, Quarter 1

## Abstract

In-context learning (ICL) enables pretrained language models to classify text from a few labeled demonstrations inside the prompt without updating model parameters, yet accuracy remains sensitive to both which examples are selected and how they are ordered. This project measures demonstration selection and ordering sensitivity using a controlled, crossed 10×10×500 factorial design on AG News with the pretrained `Qwen/Qwen2.5-1.5B` Base model. Ten balanced eight-shot demonstration sets (two examples per class) and ten shared positional permutations were evaluated on the exact same 500 stratified held-out test articles (125 per class), producing 50,000 verified predictions.

Across the 100 configurations, verified mean accuracy was **74.24%** (37,120 / 50,000 correct), spanning **67.0% to 81.0%** (a 14.0 percentage-point spread). Using population standard deviations (`ddof=0`), average within-set **order sensitivity** was **2.22293 percentage points** (`0.02222930`) and average across-set **selection sensitivity** was **2.26122 percentage points** (`0.02261217`), yielding a **selection/order ratio of 1.01722**. Ordering and selection sensitivities are therefore nearly equal in magnitude within this adapted design (differing by 0.03829 pp, or 1.72% relative), whereas both exceed the published `Qwen2.5-1.5B` / AG News row in Li et al. [1] (0.911 pp order, 0.729 pp selection, calculated ratio 0.80022). All 50,000 predictions ran under a frozen plain-text completion protocol (`base-completion-v1`) on Apple MPS (BF16, greedy decoding) with checksummed resume across five attempts and passed full offline audit verification; 500 invalid completions (1.00%) remained scored as incorrect without post hoc relaxation.

## 1. Introduction and Motivation

### 1.1 Prompt Construction Sensitivity in In-Context Learning

Few-shot prompting conditions a frozen pretrained language model on a brief task instruction and a small sequence of labeled demonstrations. Because no gradient updates occur, prompt construction serves as the sole mechanism for task specification. Prior studies have shown that few-shot classification accuracy can shift substantially when the same demonstrations are reordered or when one valid training sample is substituted for another. If arbitrary prompt ordering introduces large variance, single-prompt evaluations can misstate a model's true capability and confound comparisons across models or methods.

Li et al. [1], in *Order Matters: Rethinking Prompt Construction in In-Context Learning*, propose a controlled crossed design to separate two sources of prompt variance: **demonstration selection** (which training examples appear in the prompt) and **demonstration ordering** (how a fixed set of examples is arranged sequentially before the query). Instead of sampling independent random permutations separately for each demonstration set—which mixes set effects with ad hoc ordering noise—Li et al. [1] define a deterministic canonical ordering and apply a shared list of positional permutations across every selected set.

### 1.2 Research Scope and Questions

This Quarter 1 individual project implements and audits an adapted, reproducible version of the Section 3 AG News sensitivity study from Li et al. [1] using the open-weight Base checkpoint `Qwen/Qwen2.5-1.5B` on local Apple Silicon hardware. No model training or development-split ordering optimization (Section 4 of [1]) is performed. The study addresses four research questions:

1. **RQ1 (Order Sensitivity):** When an eight-shot, class-balanced AG News demonstration set is held fixed, how much does classification accuracy vary across shared random permutations of those eight demonstrations?
2. **RQ2 (Selection Sensitivity):** When the positional permutation rule is held fixed, how much does accuracy vary across distinct balanced demonstration sets?
3. **RQ3 (Relative Magnitude & Literature Alignment):** Are order and selection sensitivities comparable in magnitude within this 10×10×500 design, and how closely do their values and ratio match the published `Qwen2.5-1.5B` / AG News row in Appendix Table 4 of Li et al. [1]?
4. **RQ4 (Output Compliance & Reproducibility):** How frequently does a frozen strict Base completion parser reject outputs, what failure modes occur, and can a multi-day 50,000-prediction local workload be safely resumed and audited offline?

### 1.3 Operationalizing the Crossed Evaluation Matrix

Let `S` denote the number of distinct demonstration sets `{s_0, ..., s_{S-1}}` drawn from the training split and sorted into canonical order, and let `P` denote the number of unique positional permutations `{p_0, ..., p_{P-1}}` over `k = 8` demonstration slots. Evaluating every `(s_i, p_j)` pair on a common held-out test sample `D_eval` of size `N_test` produces an `S × P` accuracy matrix `A` with entries `A[i, j]` in `[0, 1]`. Row `i` varies positional ordering for a fixed demonstration set `s_i`, while column `j` varies demonstration selection under a shared positional rule `p_j`. Because all 100 configurations evaluate the exact same `N_test` articles, prediction outcomes across cells are correlated; row and column standard deviations therefore summarize observed operational dispersion rather than independent ANOVA variance components.

## 2. Experimental Design and Frozen Base Protocol

### 2.1 Dataset Isolation and 10×10×500 Crossed Design

All experiments use the pinned Hugging Face AG News release (`fancyzhx/ag_news`, commit `eb185aade064a813bc0b7f42de02595523103ca4`), comprising 120,000 training articles and 7,600 test articles across four labels: **World** (0), **Sports** (1), **Business** (2), and **Sci/Tech** (3). Strict split isolation is enforced in `src/design.py`: candidate demonstrations are drawn exclusively from `train`, evaluation queries come exclusively from `test`, and no test results were ever used to select demonstrations, filter permutations, or relax parsing rules.

The final configuration (`experiments/base_final.json`) specifies `S = 10`, `P = 10`, and `N_test = 500` (`50,000` predictions). Separate 64-bit random streams (`selection`, `ordering`, `test`) are derived via SHA-256 from master seed `180` (`stream_seed(180, name)`). Using independent hash-derived streams guarantees that expanding `S` or `P` preserves the exact prefix of smaller runs without perturbing the permutation list or test sample:

- **Demonstration Selection & Canonical Order:** Each set draws `per_class = 2` examples per class without replacement (`selection="balanced"`), rejecting duplicate multisets. Although sets are allowed to overlap, inspecting `results/base_10x10_500/plan.json` shows all 10 sampled sets are pairwise disjoint (0 shared articles across all 45 set pairs, covering 80 unique training articles). Each set is sorted into canonical order (`canonical_indices`) by alphabetical class name (`Business`, `Sci/Tech`, `Sports`, `World`), then by **full untruncated** article text using case-sensitive Python Unicode code-point order, tie-broken by integer dataset index.
- **Shared Permutations & Stratified Test Sample:** Ten unique permutations of `{0, ..., 7}` are sampled by rejection and applied identically via `[s_i[pos] for pos in p_j]`. Because canonical indices always follow `(Business×2, Sci/Tech×2, Sports×2, World×2)`, each permutation imposes a consistent class-and-rank slot layout across all 10 sets. The `test` stream draws `N_test = 500` unique articles without replacement (`125` per class, shuffled). Unlike Li et al. [1], which describes oversampling underrepresented classes for balance, our protocol avoids duplicate test articles within any configuration.

| Protocol Dimension | Li et al. [1] (Section 3 / App. Table 4) | This Project (`base-completion-v1`) |
| --- | --- | --- |
| Crossed design & shots | 10 sets × 10 perms × 500 test, 8-shot | 10 sets × 10 perms × 500 test, 8-shot (`per_class=2`) |
| Model checkpoint | `Qwen2.5-1.5B` (revision unspecified) | `Qwen/Qwen2.5-1.5B@8faed761d45a263340a0528343f099c05c9a4323` |
| Test class balancing | Oversampling described | Stratified sampling without replacement (`125`/class) |
| Canonical ordering | Alphabetical labels, alphabetical text | Class name, then full untruncated text Unicode sort, then index |
| Prompt & parser | Exact template/parser unconfirmed | Plain `Label:` completion, JSON-quoted 1,000 chars, exact match |
| SD convention | `ddof` unconfirmed | Explicit population SD (`ddof=0`) |

### 2.2 Frozen `base-completion-v1` Protocol and Metrics

To match the Base model family in Appendix Table 4 of [1] and eliminate chat-template confounders seen in the Instruct pilot, all Base runs enforce the frozen `base-completion-v1` protocol (`src/base_protocol.py`, `src/inference.py`):

- **Plain Completion Prompt:** Prompts consist of a two-line instruction (`Classify the final article using exactly one label: World, Sports, Business, Sci/Tech.\nReply with the label only. Articles are JSON strings.`), eight `Article: ...\nLabel: <Class>` demonstrations, and an unlabeled query ending exactly in `Label:`. After canonical sorting, each article string is independently truncated to `1,000` characters and serialized via `json.dumps(..., ensure_ascii=False)` to neutralize embedded newlines or prompt-injection formatting. No system prompt or chat template is applied (`chat_template=None`).
- **Greedy Decoding & Stop Boundary:** `Qwen/Qwen2.5-1.5B` (`8faed761d45a263340a0528343f099c05c9a4323`) runs in `.eval()` and `torch.inference_mode()` with `deterministic_algorithms(True)`, BF16 precision on Apple MPS (`attn_implementation="eager"`), batch size 1, `do_sample=False`, `num_beams=1`, and `max_new_tokens=12`. A `StopAtNewline` criterion stops generation once `\n` appears. Because a token can straddle a newline, the full decoded string is saved as `raw_output`, while `completion_line` takes only the slice before the first `\n` without skipping leading blank lines.
- **Strict Exact-Label Parsing:** `parse_base_label` trims surrounding whitespace and accepts only a case-insensitive exact match to `World`, `Sports`, `Business`, or `Sci/Tech`. Terminations at `token_cap` (12 tokens without `\n` or EOS `151643`), empty strings, `Label:` prefixes, punctuation, explanations, or aliases (`Science/Tech`) yield `predicted_label=None` and count as incorrect with zero retries.
- **Descriptive Metrics (`ddof=0`):** Sensitivities (`src/design.py`) use population standard deviation over fractions in `[0, 1]` (reported in percentage points, `pp = 100 × fraction`):

```text
SD(x; ddof=0)         = sqrt(sum((x[t] - mean(x))^2) / n)
Mean accuracy         = (1 / (S * P)) * sum_i sum_j A[i, j]
Order sensitivity     = (1 / S) * sum_i SD(A[i, :])
Selection sensitivity = (1 / P) * sum_j SD(A[:, j])
Selection/order ratio = Selection sensitivity / Order sensitivity   (null if Order == 0)
```

## 3. System Engineering and Reproducibility Architecture

Executing 50,000 autoregressive generations on a single laptop required over 14 hours of active MPS inference across multi-day sessions. The modular codebase separates design, inference, checkpointing, and auditing:

| Module / Script | Responsibility |
| --- | --- |
| `src/ag_news.py`, `src/base_protocol.py` | Canonical labels, plain completion template, JSON-quoted formatting, and frozen `base-completion-v1` parser. |
| `src/design.py` | `ExperimentConfig` validation, SHA-256 stream seeds, canonical sorting, `make_plan`, and `sensitivities`. |
| `src/inference.py`, `src/experiment.py` | Pinned model/dataset loading, MPS/BF16 greedy inference, `--paired-plan` checks, source snapshotting, and runner. |
| `src/resume.py`, `scripts/resume_json_metadata.py` | Append-only SHA-256-sealed `predictions.jsonl`, POSIX locks, atomic CSV/JSON writes, and tuple/list resume compatibility (`metadata-json-v1`). |
| `src/verify_base_results.py`, `scripts/build_final_report.py` | Independent offline audit of all records/metrics (`HF_HUB_OFFLINE=1`) and standalone figure/PDF report builder. |

Before inference starts, `src/experiment.py` resolves exact Hugging Face Hub dataset/model commit SHAs, validates label schemas, refuses to overwrite existing output directories, snapshots source files and `environment.txt`, and writes `plan.json` and `resume_identity.json`. When `--paired-plan` is passed, `verify_paired_plan` enforces identical demonstration sets, permutations, and test indices prior to loading weights.

During execution, every prediction is sealed with a per-record SHA-256 checksum and written durably to `predictions.jsonl`, while `configurations.csv` is updated atomically after each 500-article configuration. On `--resume`, `src/resume.py` acquires single-writer POSIX locks and verifies the config, `plan.json`, dataset fingerprints, `source/` hashes, installed package list, and every committed record prefix before appending. During the final run, a compatibility launcher (`scripts/resume_json_metadata.py`, `metadata-json-v1`) resolved an in-memory tuple-vs.-list `labels` metadata mismatch without modifying `src/` or existing predictions, allowing the 50,000-prediction run to complete cleanly across five attempts (`2026-11-12T04:45:02Z` to `2026-11-14T05:38:40Z`).

After completion, `src/verify_base_results.py` audited all 50,000 saved records completely offline (`local_files_only=True`, no weights loaded), verifying ground-truth labels, reconstructed prompts, tokenizer input counts, decoded token IDs, completion boundaries, parser decisions, CSV rows, and independently recomputed metrics (`abs_tol=1e-12`). All checks passed. Six offline test modules under `tests/` further verify design invariants, mocked inference, crash/resume recovery, and final report artifacts.

## 4. Iterative Scaling Progression (Pilot to 50,000 Predictions)

Rather than running 50,000 predictions unvalidated, the pipeline scaled across six documented runs:

| Stage | Design (Preds) | Protocol | Mean Acc | Order (pp) | Sel. (pp) | Ratio | Parse Fails | Inf. (s) | Wall (s) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `pilot` | 2×3×10 (60) | Instruct (`chat`) | 88.33% | 4.71405 | 5.00000 | 1.06066 | 2 (3.3%) | 56.8 | 66.2 |
| `base_smoke` | 1×1×5 (5) | Base (`comp.`) | 60.00% | 0.00000 | 0.00000 | null | 0 (0.0%) | 4.9 | 114.5 |
| `base_pilot` | 2×3×10 (60) | Base (`comp.`) | 73.33% | 4.71405 | 0.00000 | 0.00000 | 0 (0.0%) | 53.5 | 62.3 |
| `base_intermediate` | 5×5×100 (2,500) | Base (`comp.`) | 71.36% | 2.28182 | 1.50924 | 0.66142 | 28 (1.1%) | 2,384.3 | 3,111.7 |
| `base_200` | 5×5×200 (5,000) | Base (`comp.`) | 71.92% | 2.16867 | 1.61177 | 0.74321 | 9 (0.2%) | 4,992.0 | 5,010.4 |
| `base_10x10_500` | 10×10×500 (50k) | Base (`comp.`) | 74.24% | 2.22293 | 2.26122 | 1.01722 | 500 (1.0%) | 50,677.2 | 176,027.4 |

- **Instruct Pilot & Protocol Pivot (`pilot` to `base_smoke`/`base_pilot`):** The initial `Qwen2.5-1.5B-Instruct` pilot (`chat` template, permissive `parse_label`) scored 88.33% with two `Human: World` failures. Because Li et al. [1] evaluate the Base checkpoint without chat templates, the pipeline added `base-completion-v1` while keeping historical Instruct files untouched. After `base_smoke` (`3/5`, 0 parse failures) verified newline stopping, `base_pilot` (`--paired-plan results/pilot/plan.json`) tested the exact same 60 prompt pairs, scoring 73.33% (`42` both correct, `11` Instruct-only, `2` Base-only, `5` both wrong). Because both sets produced identical `[0.8, 0.7, 0.7]` accuracies, selection sensitivity collapsed to `0.00000 pp`, demonstrating that 10-article steps (`10 pp` granularity) cannot resolve selection sensitivity. Notice also that the 15.0 pp gap reflects both model and prompt/parser differences rather than a clean model-only causal effect.
- **Intermediate Scaling & Determinism Audit (`base_intermediate`, `base_200`):** Scaling to 5×5×100 (`71.36%`) resolved non-zero selection sensitivity (`1.50924 pp`) and exposed the first Base parse failures (28 total: 25 `Science/Tech` on test index `18` across all 25 configs, plus 3 `Health` on index `3422`). Doubling to `base_200` (`5×5×200`, `71.92%`, 9 failures) preserved the exact 5 sets and 5 permutations and overlapped on 32 test articles; auditing all `25 × 32 = 800` matched pairs confirmed **800/800 identical** prompts, raw outputs, and predictions, proving cross-run determinism on MPS/BF16.
- **Full 10×10×500 Scale (`base_10x10_500`):** Doubling sets and permutations (5 to 10) and expanding to 500 balanced articles lifted mean accuracy to **74.24%** and selection sensitivity from `1.61177 pp` to `2.26122 pp` (ratio `1.01722`). Because the test sampler draws a fresh stratified sample per `num_test` (`68` articles overlap with `base_200`; `30` with `base_intermediate`), cross-stage accuracy and failure-rate shifts reflect differing evaluation samples as well as broader configuration coverage.

## 5. Main Results and Sensitivity Analysis

### 5.1 Accuracy Distribution and Matrix Structure

Across 50,000 predictions (`37,120` correct), configuration accuracies spanned from **67.0%** (Set 5 / Perm 9 and Set 6 / Perm 7) to **81.0%** (Set 4 / Perm 0)—a **14.0 percentage-point** spread across identically sized, balanced eight-shot prompts on the same 500 articles.

![Accuracy matrix across the final 100 configurations](figures/accuracy_matrix.png)

**Figure 1.** Accuracy (%) across all 100 configurations in `base_10x10_500` (rows: demonstration sets 0–9; columns: shared permutations 0–9).

Figure 1 exhibits clear structure along both axes rather than uniform noise:
- **Demonstration Sets (Rows):** Set mean accuracies ranged from **70.18%** (Set 6) to **76.18%** (Set 0; a `6.00 pp` spread across sets). Within-set order sensitivity also varied substantially: Set 0 was both highest-scoring and most order-stable (SD **1.693 pp**, range `74.0%–78.6%` = `4.6 pp`), whereas Set 2 showed the widest within-set swing (SD **3.059 pp**, range `67.8%–79.6%` = `11.8 pp`), followed by Set 5 (SD **2.840 pp**, `9.0 pp` range). This nearly twofold difference in row SD shows that ordering sensitivity depends strongly on which demonstration examples are present.
- **Shared Permutations (Columns):** Averaged across all 10 sets, positional templates shifted mean accuracy by `4.98 pp`, from **71.78%** (Perm 4) and **72.02%** (Perm 9) up to **76.76%** (Perm 6) and **76.34%** (Perm 0). Moreover, across-set selection SD nearly doubled between the most consistent permutation (Perm 5, SD **1.524 pp**, `72.4%–78.0%`) and the most set-sensitive permutation (Perm 9, SD **2.958 pp**, `67.0%–77.0%`), showing that certain positional layouts amplify sensitivity to example choice.

### 5.2 Order vs. Selection Sensitivity and Literature Comparison

| Quantity | Published `Qwen2.5-1.5B` / AG News (Li et al. [1], App. Table 4) | Adapted Reproduction (`base_10x10_500`) | Relative / Absolute Difference |
| --- | ---: | ---: | ---: |
| Order sensitivity (pp) | 0.91100 | 2.22293 | 2.44× (+1.31193 pp) |
| Selection sensitivity (pp) | 0.72900 | 2.26122 | 3.10× (+1.53222 pp) |
| Selection/order ratio | 0.80022 (calculated) | 1.01722 | +0.21700 |

![Model-specific published and reproduced sensitivities](figures/sensitivity_comparison.png)

**Figure 2.** Grouped population SDs (pp) comparing Appendix Table 4 of Li et al. [1] with the adapted 10×10×500 reproduction.

Within `base_10x10_500`, order sensitivity (**2.22293 pp**) and selection sensitivity (**2.26122 pp**) are virtually tied (ratio **1.01722**, difference **0.03829 pp** or 1.72% relative). Compared with the published `Qwen2.5-1.5B` / AG News row in Li et al. [1] (`0.911 pp` order, `0.729 pp` selection, calculated ratio `0.80022`), our magnitudes are **2.44×** and **3.10×** larger and the ratio slightly reverses direction (`1.017` vs. `0.800`). Because [1] does not publish exact prompt templates, strict completion parsing rules, checkpoint revision SHAs, precision/numerical settings, `ddof` convention, or exact per-class shot allocation—and uses oversampling rather than our without-replacement stratification—the sensitivity gap cannot be attributed to a single parameter. Note that switching `ddof=0` to `ddof=1` at `n = 10` scales both SDs identically by `sqrt(10/9) ≈ 1.054`, leaving the ratio unchanged.

### 5.3 Output Compliance and Parser Failure Analysis

Under `base-completion-v1`, **500 of 50,000 completions (1.00%)** failed strict parsing and counted as incorrect (Figure 3).

![Distribution of rejected completion strings](figures/parser_failures.png)

**Figure 3.** Frequency distribution of all 500 invalid completion strings under `base-completion-v1` (whitespace-trimmed for presentation; scoring frozen).

Two failure modes account for all 500 rejections: **65.8% (329)** were near-miss formatting variants of `Sci/Tech`—led by `Science/Tech` (**274**), `Sc/Tech` (**38**), `Security/Tech` (**14**), and `Tech` (**3**)—while **34.2% (171)** were out-of-taxonomy news categories (`Fashion`: 92, `Music`: 31, `Entertainment`: 30, `Health`: 10, `Politics`: 7, `Space`: 1). Failures concentrated heavily in ground-truth **`Sci/Tech` (390, 78.0%)** and **`Business` (103, 20.6%)**, with **7 (1.4%)** in `World` and **0** in `Sports`.

Failure counts also shifted across both experimental axes: across sets, rejections ranged from **35** (Set 0) and **36** (Set 4) up to **72** (Set 3); across permutations, rejections nearly tripled from **27** (Perm 2) and **32** (Perm 7) up to **79** (Perm 3) and **70** (Perm 5). Because the frozen parser treats all non-canonical completions identically as incorrect without post hoc alias recovery, prompt ordering directly affects format compliance as well as semantic label prediction.

| Ground-Truth Class | Parse Failures | Share of Failures | Primary Rejected Completion Strings |
| --- | ---: | ---: | --- |
| `Sci/Tech` | 390 | 78.0% | `Science/Tech` (274), `Sc/Tech` (38), `Security/Tech` (14), `Tech` (3), `Space` (1) |
| `Business` | 103 | 20.6% | `Fashion` (92), `Music` / `Entertainment` / `Health` (consumer & media stories) |
| `World` | 7 | 1.4% | `Politics` (7) |
| `Sports` | 0 | 0.0% | — |

## 6. Limitations, Threats to Validity, and Quarter 2 Outlook

### 6.1 Threats to Validity

- **Crossed Dependence & Single Seed:** All 100 configurations evaluate the identical 500 articles under one master seed (`180`). Outcomes across cells are strongly correlated, and row/column SDs combine main effects with set–permutation interaction terms. No confidence intervals or significance claims are made for the 0.038 pp sensitivity difference.
- **Construct & Scope Boundaries:** Strict `base-completion-v1` scoring treats `Science/Tech` and `Sc/Tech` (312 cases, up to 0.62 pp accuracy) as incorrect rather than semantic matches. Results are bounded to one 1.5B Base model, one English 4-class task (`max_chars=1000`), Apple MPS BF16 hardware, and POSIX `fcntl` locking. Raw `predictions.jsonl` and local `verification.json` files stay local/gitignored; reproduction commands in `README.md` regenerate them from scratch.

### 6.2 Quarter 2 Research Outlook

1. **Multi-Seed Uncertainty Quantification:** Replicate the 10×10×500 design across 5–10 independent master seeds and apply two-way crossed variance decomposition plus article-cluster bootstrapping over `D_eval` to establish uncertainty intervals.
2. **Pre-Registered Prompt & Parser Ablations:** Compare `base-completion-v1` against a pre-registered alias-normalized parser and alternative delimiters (`Text:`/`Category:` vs. JSON `Article:`/`Label:`) to quantify how much of the gap with [1] reflects prompt formatting and compliance.
3. **Model Scaling & Controlled Base-vs.-Instruct:** Evaluate `Qwen2.5-3B` and `Qwen2.5-7B` plus cross-family checkpoints under identical plain completion protocols, alongside a prompt-matched Base-vs.-Instruct comparison.
4. **Development-Split Ordering Optimization:** Introduce a dedicated validation split isolated from both demonstration pools and test sets to evaluate Section 4 ordering-selection strategies from [1] without test leakage.

## References

[1] Warren Li, Yiqian Wang, Zihan Wang, and Jingbo Shang. 2025. *Order Matters: Rethinking Prompt Construction in In-Context Learning*. arXiv:2511.09700v1. https://arxiv.org/abs/2511.09700

[2] AG News (`fancyzhx/ag_news`, commit `eb185aade064a813bc0b7f42de02595523103ca4`). https://huggingface.co/datasets/fancyzhx/ag_news

[3] Qwen Team. *Qwen2.5-1.5B Base* (`8faed761d45a263340a0528343f099c05c9a4323`). https://huggingface.co/Qwen/Qwen2.5-1.5B

<!-- pagebreak -->

## Appendix A: Complete 10×10 Accuracy Matrix

**Table A.1.** Verified configuration accuracies (%) from `results/base_10x10_500/summary.json`, with row means, row SDs (`ddof=0`), and column (permutation) means and selection SDs at bottom (`overall mean = 74.24%`, `order sensitivity = 2.223 pp`, `selection sensitivity = 2.261 pp`).

| Set | P0 | P1 | P2 | P3 | P4 | P5 | P6 | P7 | P8 | P9 | Mean | SD (pp) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 78.6 | 77.6 | 77.0 | 74.0 | 74.0 | 78.0 | 77.8 | 74.8 | 75.0 | 75.0 | 76.18 | 1.693 |
| 1 | 75.6 | 75.6 | 73.4 | 72.8 | 70.4 | 75.4 | 76.6 | 71.2 | 71.2 | 73.6 | 73.58 | 2.066 |
| 2 | 76.2 | 77.4 | 73.2 | 72.6 | 72.4 | 75.2 | 79.6 | 75.6 | 74.6 | 67.8 | 74.46 | 3.059 |
| 3 | 77.6 | 75.0 | 77.0 | 71.6 | 73.0 | 76.0 | 75.2 | 72.0 | 75.6 | 73.8 | 74.68 | 1.927 |
| 4 | 81.0 | 77.8 | 77.0 | 74.4 | 74.6 | 74.6 | 75.4 | 72.6 | 75.0 | 77.0 | 75.94 | 2.227 |
| 5 | 73.8 | 76.0 | 73.0 | 69.8 | 68.6 | 74.2 | 75.8 | 72.6 | 71.8 | 67.0 | 72.26 | 2.840 |
| 6 | 70.8 | 70.0 | 73.2 | 67.6 | 68.8 | 72.4 | 72.0 | 67.0 | 69.0 | 71.0 | 70.18 | 1.963 |
| 7 | 75.4 | 75.4 | 73.8 | 72.8 | 69.6 | 74.6 | 77.4 | 74.0 | 74.4 | 70.6 | 73.80 | 2.191 |
| 8 | 77.8 | 76.6 | 72.8 | 74.8 | 71.4 | 77.4 | 79.0 | 74.4 | 76.2 | 73.2 | 75.36 | 2.318 |
| 9 | 76.6 | 78.2 | 76.6 | 75.4 | 75.0 | 76.0 | 78.8 | 75.8 | 76.0 | 71.2 | 75.96 | 1.945 |
| Mean | 76.34 | 75.96 | 74.70 | 72.58 | 71.78 | 75.38 | 76.76 | 73.00 | 73.88 | 72.02 | 74.24 | — |
| SD | 2.631 | 2.246 | 1.816 | 2.276 | 2.256 | 1.524 | 2.159 | 2.477 | 2.268 | 2.958 | — | 2.261 |

**Table A.2.** Shared positional permutation tuples (`0,1`=Business; `2,3`=Sci/Tech; `4,5`=Sports; `6,7`=World in canonical order), spread across sets, and parse failures per permutation.

| Perm ID | Positional Permutation Tuple | Mean Acc | Selection SD (pp) | Min–Max (%) | Spread (pp) | Parse Fails |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | `[2, 7, 3, 5, 4, 1, 0, 6]` | 76.34% | 2.631 | 70.8–81.0 | 10.2 | 39 |
| 1 | `[5, 1, 7, 3, 2, 6, 0, 4]` | 75.96% | 2.246 | 70.0–78.2 | 8.2 | 44 |
| 2 | `[2, 1, 5, 6, 4, 0, 3, 7]` | 74.70% | 1.816 | 72.8–77.0 | 4.2 | 27 |
| 3 | `[4, 3, 5, 2, 6, 7, 1, 0]` | 72.58% | 2.276 | 67.6–75.4 | 7.8 | 79 |
| 4 | `[4, 5, 3, 0, 2, 6, 1, 7]` | 71.78% | 2.256 | 68.6–75.0 | 6.4 | 66 |
| 5 | `[3, 2, 4, 5, 6, 7, 0, 1]` | 75.38% | 1.524 | 72.4–78.0 | 5.6 | 70 |
| 6 | `[0, 1, 5, 4, 7, 6, 3, 2]` | 76.76% | 2.159 | 72.0–79.6 | 7.6 | 55 |
| 7 | `[5, 0, 7, 3, 1, 6, 4, 2]` | 73.00% | 2.477 | 67.0–75.8 | 8.8 | 32 |
| 8 | `[1, 7, 6, 3, 0, 4, 2, 5]` | 73.88% | 2.268 | 69.0–76.2 | 7.2 | 40 |
| 9 | `[4, 3, 1, 7, 5, 0, 2, 6]` | 72.02% | 2.958 | 67.0–77.0 | 10.0 | 48 |

<!-- pagebreak -->

## Appendix B: Prompt Template, Hyperparameters, and Environment

Prompt template (`TEMPLATE` in `src/ag_news.py`), using `system_prompt=null`, `chat_template=null`, and independent 1,000-character JSON-quoted articles (`json.dumps(..., ensure_ascii=False)`):

```text
Classify the final article using exactly one label: World, Sports, Business, Sci/Tech.
Reply with the label only. Articles are JSON strings.

{demonstrations}

Article: {article}
Label:
```

All final evaluations (`results/base_10x10_500/`) used `Qwen/Qwen2.5-1.5B@8faed761d45a263340a0528343f099c05c9a4323` on `fancyzhx/ag_news@eb185aade064a813bc0b7f42de02595523103ca4` with master `seed=180` (`selection=16783955652634422008`, `ordering=7047331334273152013`, `test=6080106781100472174`), greedy single-beam decoding (`do_sample=False`, `num_beams=1`, `max_new_tokens=12`, `eos_token_id=151643`, `pad_token_id=151643`, `use_cache=True`), `deterministic_algorithms=True`, and `torch.bfloat16` (`attn_implementation="eager"`) on Apple MPS. Execution ran on an Apple M3 MacBook Air (16 GB unified memory, `macOS-26.4.1-arm64`, Python `3.13.1`) with `torch==2.7.1`, `transformers==4.52.4`, `datasets==3.6.0`, and `huggingface-hub==0.33.4` (full frozen environment recorded in `results/base_10x10_500/environment.txt`).

## Appendix C: AI Usage Statement

AI coding assistants (Claude Code, GitHub Copilot, and Gemini/Antigravity) were used to assist with boilerplate code structuring, unit test generation, debugging, and report formatting. All experimental design, execution, verification, and final analysis were reviewed and validated by Kangxin Peng.
