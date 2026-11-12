"""Configurable crossed AG News sensitivity study; defaults to a small pilot."""
import argparse
import csv
import hashlib
from dataclasses import asdict
from datetime import datetime, timezone
import importlib.metadata
import json
import io
import os
from pathlib import Path

from .ag_news import LABELS
from .design import ExperimentConfig, make_plan, sensitivities
from .inference import DATASET, QwenClassifier, load_data
from .resume import (atomic_bytes, atomic_json, digest, keys, load_journal, repair_tail,
                     run_lock, seal, source_hashes, validate_record)


def write_json(path, value):
    atomic_json(path, value)


def verify_paired_plan(plan, reference):
    """Fail before inference if paired selections or protocol-independent design differ."""
    for field in ("demonstration_sets", "permutations", "test_indices", "test_label_counts", "configurations"):
        if plan[field] != reference[field]:
            raise ValueError(f"Paired plan mismatch: {field}")
    for field in ("num_sets", "num_permutations", "num_test", "per_class", "seed", "selection",
                  "ordering", "test_sampling", "max_chars", "std_ddof", "dataset_revision"):
        if plan["config"][field] != reference["config"][field]:
            raise ValueError(f"Paired plan configuration mismatch: {field}")


FIELDS = ("set_id", "permutation_id", "num_test", "num_correct", "accuracy", "parse_failures",
          "canonical_demo_indices", "permutation", "ordered_demo_indices")


def aggregate(plan, records):
    config = plan["config"]
    matrix = [[0.0] * config["num_permutations"] for _ in range(config["num_sets"])]
    configurations = []
    n = len(plan["test_indices"])
    for position, entry in enumerate(plan["configurations"]):
        batch = records[position * n:(position + 1) * n]
        if len(batch) != n:
            break
        correct = sum(r["correct"] for r in batch)
        row = dict(**entry, num_test=n, num_correct=correct, accuracy=correct / n,
                   parse_failures=sum(r["parse_error"] is not None for r in batch))
        configurations.append(row)
        matrix[entry["set_id"]][entry["permutation_id"]] = row["accuracy"]
    summary = None
    if len(records) == len(keys(plan)):
        summary = dict(**sensitivities(matrix, config["std_ddof"]), configurations=configurations,
                       num_predictions=len(records), parse_failures=sum(r["parse_error"] is not None for r in records),
                       inference_seconds=sum(r["seconds"] for r in records))
    return configurations, summary


def csv_bytes(configurations):
    handle = io.StringIO(newline="")
    writer = csv.DictWriter(handle, fieldnames=FIELDS)
    writer.writeheader()
    for row in configurations:
        writer.writerow({k: json.dumps(v) if isinstance(v, list) else v for k, v in row.items()})
    return handle.getvalue().encode()


def inspect_checkpoint(dataset, plan, output_dir):
    contract = json.loads((output_dir / "evaluation_contract.json").read_text())
    if contract != {"format": 1, "plan_sha256": digest(plan)}:
        raise ValueError("Resume configuration/plan contract mismatch")
    if not (output_dir / "predictions.jsonl").is_file():
        raise ValueError("Prediction journal is missing; refusing to repeat lost records")
    records, offset, tail, needs_newline = load_journal(output_dir / "predictions.jsonl", dataset, plan)
    configurations, summary = aggregate(plan, records)
    csv_path = output_dir / "configurations.csv"
    saved = None
    expected = list(csv.DictReader(io.StringIO(csv_bytes(configurations).decode(), newline="")))
    if csv_path.exists():
        with csv_path.open(newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames != list(FIELDS):
                raise ValueError("Existing configuration CSV header is invalid")
            saved = list(reader)
        # A crash can leave aggregate tables behind the durable prediction prefix.
        if saved != expected[:len(saved)] or len(saved) > len(expected):
            raise ValueError("Existing configuration CSV is inconsistent with predictions")
    summary_path = output_dir / "summary.json"
    if summary_path.exists():
        if summary is None or json.loads(summary_path.read_text()) != summary:
            raise ValueError("Existing summary is inconsistent with predictions")
        if saved != expected:
            raise ValueError("Completed summary has missing or incomplete configuration CSV")
    return records, offset, tail, needs_newline, summary


def evaluate_plan(dataset, plan, predict, output_dir, verbose=False, resume=False):
    """Append durable predictions; reuse only a fully validated ordered prefix."""
    with run_lock(output_dir / ".predictions.lock"):
        if resume:
            records, offset, tail, needs_newline, summary = inspect_checkpoint(dataset, plan, output_dir)
            if summary is not None and (output_dir / "summary.json").exists() and not tail and not needs_newline:
                return summary
            repair_tail(output_dir / "predictions.jsonl", offset, tail, needs_newline)
        else:
            for name in ("evaluation_contract.json", "predictions.jsonl", "configurations.csv", "summary.json"):
                if (output_dir / name).exists():
                    raise ValueError("Existing evaluation artifacts require --resume")
            write_json(output_dir / "evaluation_contract.json", {"format": 1, "plan_sha256": digest(plan)})
            (output_dir / "predictions.jsonl").touch(exist_ok=False)
            records = []
        configurations, _ = aggregate(plan, records)
        atomic_bytes(output_dir / "configurations.csv", csv_bytes(configurations))
        completed = len(records)
        position = 0
        with (output_dir / "predictions.jsonl").open("ab") as handle:
            for entry in plan["configurations"]:
                if position + len(plan["test_indices"]) <= completed:
                    position += len(plan["test_indices"])
                    continue
                demos = [dataset["train"][i] for i in entry["ordered_demo_indices"]]
                for test_index in plan["test_indices"]:
                    position += 1
                    if position <= completed:
                        continue
                    row = dataset["test"][test_index]
                    result = predict(demos, row["text"], max_chars=plan["config"]["max_chars"])
                    record = seal(dict(set_id=entry["set_id"], permutation_id=entry["permutation_id"],
                                       test_index=test_index, true_label=row["label"], true_name=LABELS[row["label"]],
                                       correct=result["predicted_label"] == row["label"], **result))
                    validate_record(record, (entry["set_id"], entry["permutation_id"], test_index), dataset, plan)
                    handle.write(json.dumps(record, ensure_ascii=False, allow_nan=False).encode() + b"\n")
                    handle.flush()
                    os.fsync(handle.fileno())
                    records.append(record)
                    if verbose:
                        print(f"test[{test_index}] true={record['true_name']} predicted={record['predicted_name']} raw={record['raw_output']!r} parse_error={record['parse_error']!r} seconds={record['seconds']:.3f}", flush=True)
                configurations, _ = aggregate(plan, records)
                atomic_bytes(output_dir / "configurations.csv", csv_bytes(configurations))
                latest = configurations[-1]
                print(f"set={entry['set_id']} permutation={entry['permutation_id']} accuracy={latest['num_correct']}/{latest['num_test']} parse_failures={latest['parse_failures']}", flush=True)
        _, summary = aggregate(plan, records)
        write_json(output_dir / "summary.json", summary)
        return summary


def environment_text():
    return "\n".join(sorted(f"{d.metadata['Name']}=={d.version}" for d in importlib.metadata.distributions())) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("experiments/pilot.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/pilot"))
    for name in ("num-sets", "num-permutations", "num-test", "per-class", "seed", "max-chars", "std-ddof"):
        parser.add_argument(f"--{name}", type=int)
    for name in ("selection", "ordering", "test-sampling", "device", "model-id", "prompt-mode", "model-revision", "dataset-revision"):
        parser.add_argument(f"--{name}")
    parser.add_argument("--paired-plan", type=Path, help="Require identical selections to a saved plan before inference")
    parser.add_argument("--resume", action="store_true", help="Validate and continue this exact new-format run")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--plan-only", action="store_true", help="Save selections without model loading or inference")
    args = parser.parse_args(argv)
    values = json.loads(args.config.read_text())
    for key in asdict(ExperimentConfig()):
        override = getattr(args, key)
        if override is not None:
            values[key] = override
    config = ExperimentConfig(**values).validate()
    if args.resume and args.plan_only:
        parser.error("--resume cannot be combined with --plan-only")
    if args.resume:
        manifest = json.loads((args.output_dir / "manifest.json").read_text())
        if manifest.get("resume_format") != 1 or manifest.get("status") == "planned":
            raise ValueError("This run has no supported resume checkpoint; historical runs are read-only")
        if manifest["config"] != asdict(config) or manifest["source_sha256"] != source_hashes():
            raise ValueError("Resume config or source code differs from original run")
        if not manifest.get("runtime_ready") or (args.output_dir / "environment.txt").read_text() != environment_text():
            raise ValueError("Resume runtime checkpoint missing or installed environment changed")
    else:
        args.output_dir.mkdir(parents=True, exist_ok=False)
        manifest = dict(status="starting", started_utc=datetime.now(timezone.utc).isoformat(),
                        config=asdict(config), resume_format=1, source_sha256=source_hashes(),
                        methodology="Section 3-inspired adaptation; see report/methodology.md")
    with run_lock(args.output_dir / ".run.lock"):
        if args.resume and json.loads((args.output_dir / "manifest.json").read_text()) != manifest:
            raise ValueError("Run state changed while acquiring lock; retry resume")
        if not args.resume:
            write_json(args.output_dir / "manifest.json", manifest)
        # All validation failures below leave existing resume artifacts unchanged.
        dataset, dataset_sha = load_data(manifest["dataset_revision"] if args.resume else config.dataset_revision)
        if dataset["train"].features["label"].names != list(LABELS):
            raise ValueError("Dataset labels differ from expected AG News mapping")
        plan = make_plan(dataset, config)
        fingerprints = {key: split._fingerprint for key, split in dataset.items()}
        if args.paired_plan:
            reference_bytes = args.paired_plan.read_bytes()
            verify_paired_plan(plan, json.loads(reference_bytes))
            reference = dict(path=str(args.paired_plan), sha256=hashlib.sha256(reference_bytes).hexdigest(),
                             selections_verified_identical=True)
            if args.resume and manifest.get("paired_reference") != reference:
                raise ValueError("Paired reference differs from original run")
            manifest["paired_reference"] = reference
        if args.resume:
            if json.loads((args.output_dir / "plan.json").read_text()) != plan:
                raise ValueError("Saved plan differs from regenerated plan")
            if manifest["dataset_revision"] != dataset_sha or manifest["dataset_fingerprints"] != fingerprints:
                raise ValueError("Dataset snapshot differs from original run")
            identity = json.loads((args.output_dir / "resume_identity.json").read_text())
            if any(manifest.get(k) != value for k, value in identity.items() if k != "plan_sha256") or identity["plan_sha256"] != digest(plan):
                raise ValueError("Resume identity or manifest was changed")
            records, _, tail, needs_newline, summary = inspect_checkpoint(dataset, plan, args.output_dir)
            if manifest["status"] == "complete":
                if summary is None or tail or needs_newline or not (args.output_dir / "summary.json").exists():
                    raise ValueError("Completed run has missing or inconsistent artifacts")
                print("Already complete; validated all predictions. Nothing to resume.")
                return
        else:
            write_json(args.output_dir / "plan.json", plan)
            manifest.update(dataset=DATASET, dataset_revision=dataset_sha, dataset_fingerprints=fingerprints)
        if args.plan_only:
            manifest.update(status="planned", finished_utc=datetime.now(timezone.utc).isoformat())
            write_json(args.output_dir / "manifest.json", manifest)
            return
        # If every record is durable, rebuild aggregates without loading model weights.
        classifier = None
        all_saved = args.resume and len(records) == len(keys(plan))
        if not all_saved:
            classifier = QwenClassifier(config.seed, config.device,
                                        manifest["model_revision"] if args.resume else config.model_revision,
                                        config.model_id, config.prompt_mode)
            metadata = classifier.metadata()
            if args.resume:
                if any(manifest.get(k) != value for k, value in metadata.items()):
                    raise ValueError("Resolved model, tokenizer, generation settings, device or runtime changed")
            else:
                manifest.update(metadata)
        if not args.resume:
            (args.output_dir / "environment.txt").write_text(environment_text())
            snapshot = args.output_dir / "source"
            root = Path(__file__).resolve().parents[1]
            for folder in ("src", "tests", "experiments", "report"):
                for path in (root / folder).rglob("*"):
                    if path.is_file() and path.suffix in (".py", ".json", ".md"):
                        target = snapshot / path.relative_to(root)
                        target.parent.mkdir(parents=True, exist_ok=True)
                        target.write_bytes(path.read_bytes())
            for name in ("requirements.txt", "README.md"):
                (snapshot / name).write_bytes((root / name).read_bytes())
        if not args.resume:
            write_json(args.output_dir / "evaluation_contract.json", {"format": 1, "plan_sha256": digest(plan)})
            atomic_bytes(args.output_dir / "predictions.jsonl", b"")
            identity = {k: manifest[k] for k in ("config", "source_sha256", "dataset", "dataset_revision", "dataset_fingerprints")}
            identity.update(classifier.metadata())
            identity["plan_sha256"] = digest(plan)
            write_json(args.output_dir / "resume_identity.json", identity)
        manifest.update(status="running", runtime_ready=True)
        manifest.pop("error", None)
        manifest.pop("finished_utc", None)
        manifest.setdefault("attempts", []).append(dict(resume=args.resume, started_utc=datetime.now(timezone.utc).isoformat()))
        write_json(args.output_dir / "manifest.json", manifest)
        try:
            summary = evaluate_plan(dataset, plan, classifier.predict if classifier else None,
                                    args.output_dir, verbose=args.verbose, resume=True)
        except BaseException as exc:
            manifest.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                            error=f"{type(exc).__name__}: {exc}")
            write_json(args.output_dir / "manifest.json", manifest)
            raise
        manifest.update(status="complete", finished_utc=datetime.now(timezone.utc).isoformat())
        write_json(args.output_dir / "manifest.json", manifest)
        print(json.dumps({k: summary[k] for k in ("mean_accuracy", "order_sensitivity", "selection_sensitivity", "selection_over_order", "parse_failures", "inference_seconds")}, indent=2))


if __name__ == "__main__":
    main()
