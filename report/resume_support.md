# Safe resume for new experiment runs

Resume is an execution/recovery feature. It does not change the model, seed,
selection, sorting, shared permutations, prompts, output boundary, parser, or
accuracy/sensitivity formulas. Existing completed experiments are not migrated,
rescored, repaired, or overwritten. Only runs created by the new runner's
`resume_format=1` can be resumed.

## Commands for the proposed 10×10×200 run

Run from the repository root with the same virtual environment. No run has been
started as part of implementing resume support.

```bash
.venv/bin/python -m unittest discover -s tests -v
```

Start (requires a new, nonexistent output directory):

```bash
.venv/bin/python -m src.experiment \
  --config experiments/base_200.json \
  --num-sets 10 --num-permutations 10 --num-test 200 \
  --output-dir results/base_10x10_200
```

After Ctrl+C or process interruption, repeat the **same arguments** plus `--resume`:

```bash
.venv/bin/python -m src.experiment \
  --config experiments/base_200.json \
  --num-sets 10 --num-permutations 10 --num-test 200 \
  --output-dir results/base_10x10_200 --resume
```

After completion, independently audit the complete run:

```bash
.venv/bin/python -m src.verify_base_results results/base_10x10_200 \
  --baseline results/base_200
```

The existing pipeline retains pinned Base/dataset revisions, seed 180, MPS/BF16,
eight balanced demonstrations, and the frozen Base completion policy. These
commands describe a future 20,000-prediction run; they have not been executed here.
The new result directory remains ignored under the existing Git policy.

## Durability and validation

- Each prediction is validated, given a SHA-256 content checksum, appended, flushed,
  and fsynced before the next prediction. Records use the original deterministic
  configuration/article traversal order. Invalid model completions are still saved
  and scored incorrect; resuming never retries them.
- The saved ordered prefix is checked for duplicate/out-of-order/unexpected keys,
  checksums, true labels, reconstructed prompts, completion boundaries, parser
  decisions, predicted labels, correctness, and valid timing/token-count fields.
  A missing journal is an error, not an instruction to regenerate lost records.
- The runner requires the exact effective configuration and regenerated plan,
  dataset commit/fingerprints, pipeline source hashes, installed package versions,
  and saved model/tokenizer/generation/device metadata. Changed contracts fail
  before any new predictions. An immutable identity file binds the manifest's
  protocol metadata to the plan. Do not edit code or change environments mid-run.
- POSIX advisory locks prevent simultaneous writers on macOS/Linux. Kernel locks
  release after a process exits; the empty lock files intentionally remain. No
  stale-lock deletion or manual lock-file cleanup is required.
- JSON metadata, CSV aggregates, and final summaries are replaced atomically with
  fsync. A CSV may lag behind the durable journal following a crash; a consistent
  older prefix is rebuilt. Contradictory aggregates or malformed complete records
  cause a validation failure without modifying the journal.
- An incomplete final JSON fragment without a newline is copied to a uniquely
  named `predictions.partial-<sha256>.bin` recovery file before truncating that
  uncommitted fragment. Its missing prediction can then be generated. Fully valid,
  checksummed final JSON without a newline is retained and given its newline;
  that prediction is not repeated. Malformed newline-terminated records are
  rejected rather than silently dropped. Recovery files stay local/ignored.
- Source snapshots are created only for a new run. Resume preserves them and all
  committed prediction bytes. Attempt timestamps are recorded in the manifest.
  The original `started_utc` is preserved, so resumed wall time includes downtime;
  summed `inference_seconds` counts saved prediction times once each, excluding
  discarded unfinished work and repeated model loading.

A prediction is reusable once its complete valid record exists in the journal.
An interrupted model call with no complete record must run again; its answer
was never committed. Initialization interrupted before a resume-ready runtime
checkpoint exists has no reusable predictions and requires a fresh output path.
`--plan-only` output is not an initialized inference checkpoint.

A completed run with valid artifacts is a read-only no-op under `--resume`, with
no model weight loading. If every prediction is saved but aggregate finalization
was interrupted, resume rebuilds the missing aggregates without loading a model.

## Equivalence and tests

Under the same supported deterministic runtime, the same missing prompts are
run in the same order and the same parser/formulas score both saved and new
answers. Tests compare resumed versus uninterrupted prediction journals, CSVs,
accuracy matrices, parse-failure counts, and sensitivity summaries. They also
cover zero-record and repeated interruptions, interruption at a configuration
boundary, abrupt subprocess exit with durable records, partial-line recovery,
missing journals, altered configuration/source/environment/runtime metadata,
corrupt/duplicate/out-of-order records, stale CSV recovery, invalid aggregates,
concurrent writers, finalization, completed-run idempotence, and legacy rejection.
All prediction functions in these tests are deterministic fakes, not model calls.

Real generation times and attempt timestamps naturally differ between separate
runs. Exact cross-device/library numerical reproducibility is not promised; the
resume checks deliberately reject runtime changes rather than silently mix them.
No new model inference was used to test this feature. Existing historical raw
records lack the new journal contract and checksums and remain read-only.
