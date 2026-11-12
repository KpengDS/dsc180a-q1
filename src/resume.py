"""Durable single-writer prediction journal; never repairs historical run formats."""
from contextlib import contextmanager
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile

from .ag_news import LABELS, build_prompt, parse_label
from .base_protocol import build_base_prompt, completion_line, parse_base_label


def encode(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True).encode()


def digest(value):
    return hashlib.sha256(encode(value)).hexdigest()


def atomic_bytes(path, data):
    path = Path(path)
    fd, temporary = tempfile.mkstemp(prefix=f'.{path.name}.', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def atomic_json(path, value):
    atomic_bytes(path, json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False).encode() + b'\n')


@contextmanager
def run_lock(path):
    # Kernel lock releases automatically after a crash; the harmless file remains.
    with Path(path).open('a+b') as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError('Another process is using this output directory') from exc
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def keys(plan):
    return [(e['set_id'], e['permutation_id'], t)
            for e in plan['configurations'] for t in plan['test_indices']]


def seal(record):
    return dict(record, record_sha256=digest(record))


def validate_record(record, expected_key, dataset, plan):
    value = dict(record)
    checksum = value.pop('record_sha256', None)
    if checksum != digest(value):
        raise ValueError('Prediction checksum mismatch')
    try:
        key = tuple(value[k] for k in ('set_id', 'permutation_id', 'test_index'))
        if key != expected_key or any(type(v) is not int for v in key):
            raise ValueError('Prediction order/key mismatch or duplicate')
        i, j, test_index = key
        entry = next(e for e in plan['configurations'] if (e['set_id'], e['permutation_id']) == (i, j))
        row = dataset['test'][test_index]
        if value['true_label'] != row['label'] or value['true_name'] != LABELS[row['label']]:
            raise ValueError('Prediction ground truth mismatch')
        demos = [dataset['train'][index] for index in entry['ordered_demo_indices']]
        config = plan['config']
        raw = value['raw_output']
        if not isinstance(raw, str):
            raise ValueError('Invalid raw output')
        predicted = None
        error = False
        try:
            if config['prompt_mode'] == 'completion':
                body = build_base_prompt(demos, row['text'], config['max_chars'])
                if value['rendered_prompt'] != body:
                    raise ValueError('Prediction prompt mismatch')
                if value['completion_text'] != completion_line(raw):
                    raise ValueError('Completion boundary mismatch')
                reason = value['termination_reason']
                if reason not in ('newline', 'eos', 'token_cap') or ((reason == 'newline') != ('\n' in raw)):
                    raise ValueError('Invalid completion termination')
                token_ids = value['generated_token_ids']
                if not isinstance(token_ids, list) or not 1 <= len(token_ids) <= 12 or any(type(t) is not int for t in token_ids):
                    raise ValueError('Invalid generated token IDs')
                if reason == 'token_cap':
                    if len(token_ids) != 12:
                        raise ValueError('Token-cap record has wrong token count')
                    error = True
                else:
                    predicted = parse_base_label(value['completion_text'])
            else:
                body = build_prompt(demos, row['text'], config['max_chars'])
                if body not in value['rendered_prompt']:
                    raise ValueError('Prediction prompt mismatch')
                predicted = parse_label(raw)
        except ValueError as exc:
            # Structural errors must never be treated as normal parser failures.
            if str(exc).startswith(('Invalid Base label under', 'Unrecognized classification output:')):
                error = True
            else:
                raise
        if value['predicted_label'] is not None and type(value['predicted_label']) is not int:
            raise ValueError('Invalid predicted label type')
        if value['predicted_label'] != predicted or value['predicted_name'] != (LABELS[predicted] if predicted is not None else None):
            raise ValueError('Prediction label/parser mismatch')
        if error != (isinstance(value['parse_error'], str) and bool(value['parse_error'])) or (not error and value['parse_error'] is not None):
            raise ValueError('Prediction parse-error mismatch')
        if type(value['correct']) is not bool or value['correct'] != (predicted == row['label']):
            raise ValueError('Prediction correctness mismatch')
        if not math.isfinite(value['seconds']) or value['seconds'] < 0:
            raise ValueError('Invalid prediction timing')
        if type(value['input_tokens']) is not int or value['input_tokens'] < 1:
            raise ValueError('Invalid input token count')
    except (KeyError, TypeError, IndexError, StopIteration) as exc:
        raise ValueError('Incomplete or invalid prediction record') from exc


def load_journal(path, dataset, plan):
    """Validate the complete ordered prefix; return a separately recoverable tail."""
    path = Path(path)
    data = path.read_bytes() if path.exists() else b''
    expected = keys(plan)
    records, offset, tail = [], 0, b''
    lines = data.splitlines(keepends=True)
    for index, line in enumerate(lines):
        try:
            record = json.loads(line)
        except (ValueError, UnicodeDecodeError) as exc:
            if index == len(lines) - 1 and not line.endswith(b'\n'):
                tail = line
                break
            raise ValueError('Corrupt completed prediction line; refusing resume') from exc
        if len(records) >= len(expected):
            raise ValueError('Too many prediction records or duplicate record')
        validate_record(record, expected[len(records)], dataset, plan)
        records.append(record)
        offset += len(line)
    return records, offset, tail, bool(data and not data.endswith(b'\n') and not tail)


def repair_tail(path, offset, tail, needs_newline):
    path = Path(path)
    if tail:
        backup = path.with_name(f'predictions.partial-{hashlib.sha256(tail).hexdigest()}.bin')
        if backup.exists() and backup.read_bytes() != tail:
            raise ValueError('Recovery backup mismatch')
        if not backup.exists():
            with backup.open('xb') as handle:
                handle.write(tail)
                handle.flush()
                os.fsync(handle.fileno())
        with path.open('r+b') as handle:
            handle.truncate(offset)
            handle.flush()
            os.fsync(handle.fileno())
    elif needs_newline:
        with path.open('ab') as handle:
            handle.write(b'\n')
            handle.flush()
            os.fsync(handle.fileno())


def source_hashes():
    directory = Path(__file__).resolve().parent
    return {name: hashlib.sha256((directory / name).read_bytes()).hexdigest()
            for name in ('ag_news.py', 'base_protocol.py', 'design.py', 'inference.py', 'experiment.py', 'resume.py')}
