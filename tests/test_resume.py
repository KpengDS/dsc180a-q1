"""All prediction functions are deterministic fakes: no weights or model inference."""
import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from src.ag_news import LABELS
from src.base_protocol import BASE_MODEL, BASE_REVISION, build_base_prompt, parse_base_label
from src.design import ExperimentConfig, make_plan
from src.experiment import evaluate_plan, main
from src.resume import run_lock


class Rows(list):
    features = {'label': SimpleNamespace(names=list(LABELS))}
    _fingerprint = 'fixture-fingerprint'

    def __getitem__(self, key):
        return [r[key] for r in self] if isinstance(key, str) else super().__getitem__(key)


def data_fixture():
    return {split: Rows({'text': f'article {i} class {i % 4}', 'label': i % 4} for i in range(n))
            for split, n in (('train', 80), ('test', 40))}


def fake_prediction(demos, article, max_chars):
    index = int(article.split()[1])
    raw = ' Health\n' if index % 7 == 0 else ' ' + LABELS[(index + (index % 3 == 0)) % 4] + '\n'
    error = None
    try:
        predicted = parse_base_label(raw.split('\n', 1)[0])
    except ValueError as exc:
        predicted, error = None, str(exc)
    return dict(predicted_label=predicted, predicted_name=LABELS[predicted] if predicted is not None else None,
                raw_output=raw, parse_error=error, rendered_prompt=build_base_prompt(demos, article, max_chars),
                seconds=0.25, input_tokens=100, generated_token_ids=[10],
                completion_text=raw.split('\n', 1)[0], termination_reason='newline')


def files(directory):
    return {str(p.relative_to(directory)): p.read_bytes() for p in directory.rglob('*') if p.is_file()}


class JournalTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.data = data_fixture()
        self.config = ExperimentConfig(prompt_mode='completion', model_id=BASE_MODEL,
                                       model_revision=BASE_REVISION, num_test=4)
        self.plan = make_plan(self.data, self.config)
        self.partial = self.root / 'partial'
        self.partial.mkdir()

    def interrupt(self, count=5, exception=KeyboardInterrupt):
        calls = []

        def predict(*args, **kwargs):
            if len(calls) == count:
                raise exception('test interruption')
            calls.append(args[1])
            return fake_prediction(*args, **kwargs)
        with self.assertRaises(exception):
            evaluate_plan(self.data, self.plan, predict, self.partial)
        return calls

    def test_interrupted_resume_matches_uninterrupted_without_repeats(self):
        uninterrupted = self.root / 'full'
        uninterrupted.mkdir()
        expected = evaluate_plan(self.data, self.plan, fake_prediction, uninterrupted)
        calls = self.interrupt()
        prefix = (self.partial / 'predictions.jsonl').read_bytes()
        remaining = []

        def predict(*args, **kwargs):
            remaining.append(args[1])
            return fake_prediction(*args, **kwargs)
        actual = evaluate_plan(self.data, self.plan, predict, self.partial, resume=True)
        self.assertEqual(actual, expected)
        self.assertEqual(len(calls) + len(remaining), 24)
        self.assertTrue((self.partial / 'predictions.jsonl').read_bytes().startswith(prefix))
        self.assertEqual((self.partial / 'predictions.jsonl').read_bytes(), (uninterrupted / 'predictions.jsonl').read_bytes())
        self.assertEqual((self.partial / 'configurations.csv').read_bytes(), (uninterrupted / 'configurations.csv').read_bytes())

    def test_process_exit_releases_lock_and_retains_durable_predictions(self):
        import subprocess
        import sys
        script = """
import os, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from test_resume import data_fixture, fake_prediction
from src.design import ExperimentConfig, make_plan
from src.base_protocol import BASE_MODEL, BASE_REVISION
from src.experiment import evaluate_plan
data = data_fixture()
plan = make_plan(data, ExperimentConfig(prompt_mode='completion', model_id=BASE_MODEL, model_revision=BASE_REVISION, num_test=4))
calls = 0
def predict(*args, **kwargs):
    global calls
    if calls == 5:
        os._exit(7)
    calls += 1
    return fake_prediction(*args, **kwargs)
evaluate_plan(data, plan, predict, Path(sys.argv[2]))
"""
        result = subprocess.run([sys.executable, '-c', script, str(Path(__file__).resolve().parent), str(self.partial)],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 7, result.stderr)
        self.assertEqual(len((self.partial / 'predictions.jsonl').read_text().splitlines()), 5)
        predict = unittest.mock.Mock(side_effect=fake_prediction)
        summary = evaluate_plan(self.data, self.plan, predict, self.partial, resume=True)
        self.assertEqual(predict.call_count, 19)
        self.assertEqual(summary['num_predictions'], 24)

    def test_zero_record_and_repeated_interruptions(self):
        self.interrupt(0)
        for amount in (4, 3):
            calls = []
            def predict(*args, **kwargs):
                if len(calls) == amount:
                    raise KeyboardInterrupt('another interruption')
                calls.append(args[1])
                return fake_prediction(*args, **kwargs)
            with self.assertRaises(KeyboardInterrupt):
                evaluate_plan(self.data, self.plan, predict, self.partial, resume=True)
        predict = unittest.mock.Mock(side_effect=fake_prediction)
        evaluate_plan(self.data, self.plan, predict, self.partial, resume=True)
        self.assertEqual(predict.call_count, 17)

    def test_torn_last_line_is_backed_up_and_only_missing_rows_generated(self):
        self.interrupt(3)
        path = self.partial / 'predictions.jsonl'
        prefix = path.read_bytes()
        tail = b'{"set_id":'
        with path.open('ab') as handle:
            handle.write(tail)
        predict = unittest.mock.Mock(side_effect=fake_prediction)
        evaluate_plan(self.data, self.plan, predict, self.partial, resume=True)
        self.assertEqual(predict.call_count, 21)
        self.assertTrue(path.read_bytes().startswith(prefix))
        backups = list(self.partial.glob('predictions.partial-*.bin'))
        self.assertEqual(len(backups), 1)
        self.assertEqual(backups[0].read_bytes(), tail)

    def test_valid_last_record_without_newline_is_not_repeated(self):
        self.interrupt(3)
        path = self.partial / 'predictions.jsonl'
        path.write_bytes(path.read_bytes().rstrip(b'\n'))
        predict = unittest.mock.Mock(side_effect=fake_prediction)
        evaluate_plan(self.data, self.plan, predict, self.partial, resume=True)
        self.assertEqual(predict.call_count, 21)

    def test_duplicates_corruption_and_out_of_order_rows_rejected_without_writes(self):
        self.interrupt(3)
        path = self.partial / 'predictions.jsonl'
        original = path.read_bytes()
        lines = original.splitlines(keepends=True)
        corrupt = json.loads(lines[0]); corrupt['predicted_label'] = 3
        bad_logs = [original + lines[0], lines[1] + lines[0] + lines[2],
                    json.dumps(corrupt).encode() + b'\n' + b''.join(lines[1:]), original + b'{broken}\n']
        for bad in bad_logs:
            path.write_bytes(bad)
            before = files(self.partial)
            with self.assertRaises(ValueError):
                evaluate_plan(self.data, self.plan, unittest.mock.Mock(), self.partial, resume=True)
            self.assertEqual(files(self.partial), before)

    def test_changed_config_or_prompt_rejected_without_writes(self):
        self.interrupt()
        before = files(self.partial)
        changed = copy.deepcopy(self.plan)
        changed['config']['seed'] += 1
        with self.assertRaisesRegex(ValueError, 'contract mismatch'):
            evaluate_plan(self.data, changed, unittest.mock.Mock(), self.partial, resume=True)
        self.assertEqual(files(self.partial), before)
        data = copy.deepcopy(self.data)
        data['test'][self.plan['test_indices'][0]]['text'] = 'changed article'
        with self.assertRaisesRegex(ValueError, 'prompt mismatch'):
            evaluate_plan(data, self.plan, unittest.mock.Mock(), self.partial, resume=True)
        self.assertEqual(files(self.partial), before)

    def test_stale_csv_rebuilt_but_inconsistent_csv_rejected(self):
        self.interrupt(5)
        csv_path = self.partial / 'configurations.csv'
        csv_path.write_bytes(csv_path.read_bytes().splitlines(keepends=True)[0])
        result = evaluate_plan(self.data, self.plan, fake_prediction, self.partial, resume=True)
        self.assertEqual(result['num_predictions'], 24)
        csv_path.write_text('bad,header\nwrong,values\n')
        before = files(self.partial)
        with self.assertRaisesRegex(ValueError, 'CSV'):
            evaluate_plan(self.data, self.plan, unittest.mock.Mock(), self.partial, resume=True)
        self.assertEqual(files(self.partial), before)

    def test_complete_is_idempotent_and_summary_tampering_rejected(self):
        expected = evaluate_plan(self.data, self.plan, fake_prediction, self.partial)
        before = files(self.partial)
        predict = unittest.mock.Mock()
        self.assertEqual(evaluate_plan(self.data, self.plan, predict, self.partial, resume=True), expected)
        predict.assert_not_called()
        self.assertEqual(files(self.partial), before)
        summary = self.partial / 'summary.json'
        summary.write_text('{}')
        with self.assertRaisesRegex(ValueError, 'summary'):
            evaluate_plan(self.data, self.plan, predict, self.partial, resume=True)

    def test_completed_summary_rejects_missing_or_truncated_csv(self):
        evaluate_plan(self.data, self.plan, fake_prediction, self.partial)
        path = self.partial / 'configurations.csv'
        path.write_bytes(path.read_bytes().splitlines(keepends=True)[0])
        before = files(self.partial)
        with self.assertRaisesRegex(ValueError, 'incomplete configuration CSV'):
            evaluate_plan(self.data, self.plan, unittest.mock.Mock(), self.partial, resume=True)
        self.assertEqual(files(self.partial), before)
        path.unlink()
        with self.assertRaisesRegex(ValueError, 'configuration CSV'):
            evaluate_plan(self.data, self.plan, unittest.mock.Mock(), self.partial, resume=True)

    def test_all_saved_rows_rebuild_summary_without_inference(self):
        evaluate_plan(self.data, self.plan, fake_prediction, self.partial)
        (self.partial / 'summary.json').unlink()
        predict = unittest.mock.Mock(side_effect=AssertionError('must not predict'))
        result = evaluate_plan(self.data, self.plan, predict, self.partial, resume=True)
        self.assertEqual(result['num_predictions'], 24)
        predict.assert_not_called()

    def test_second_writer_and_implicit_overwrite_rejected(self):
        with run_lock(self.partial / '.predictions.lock'):
            with self.assertRaisesRegex(ValueError, 'Another process'):
                evaluate_plan(self.data, self.plan, fake_prediction, self.partial)
        self.interrupt()
        with self.assertRaisesRegex(ValueError, 'require --resume'):
            evaluate_plan(self.data, self.plan, fake_prediction, self.partial)


class CliResumeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.output = self.root / 'run'
        self.config = self.root / 'config.json'
        self.config.write_text(json.dumps(dict(num_sets=1, num_permutations=2, num_test=4,
                                               model_id=BASE_MODEL, model_revision=BASE_REVISION,
                                               prompt_mode='completion', device='cpu')))
        self.args = ['--config', str(self.config), '--output-dir', str(self.output)]
        self.calls = 0
        self.fail_at = 3
        owner = self

        class Classifier:
            def __init__(self, *args):
                pass

            def metadata(self):
                return dict(model=BASE_MODEL, model_revision=BASE_REVISION, prompt_mode='completion',
                            generation={'do_sample': False}, device='cpu', dtype='torch.float32')

            def predict(self, *args, **kwargs):
                if owner.fail_at == owner.calls:
                    raise KeyboardInterrupt('simulated stop')
                owner.calls += 1
                return fake_prediction(*args, **kwargs)
        self.Classifier = Classifier
        self.data = data_fixture()
        self.patches = [patch('src.experiment.load_data', return_value=(self.data, ExperimentConfig().dataset_revision)),
                        patch('src.experiment.QwenClassifier', Classifier)]
        for mock in self.patches:
            mock.start(); self.addCleanup(mock.stop)

    def interrupted(self):
        with self.assertRaises(KeyboardInterrupt):
            main(self.args)
        self.assertEqual(json.loads((self.output / 'manifest.json').read_text())['status'], 'interrupted')

    def test_cli_resume_and_completed_noop_without_model_loading(self):
        self.interrupted()
        self.fail_at = None
        main(self.args + ['--resume'])
        self.assertEqual(self.calls, 8)
        before = files(self.output)
        with patch('src.experiment.QwenClassifier', side_effect=AssertionError('must not load model')):
            main(self.args + ['--resume'])
        self.assertEqual(files(self.output), before)

    def test_cli_validation_failures_leave_run_unchanged(self):
        self.interrupted()
        before = files(self.output)
        for extra in (['--seed', '181'], ['--num-test', '8']):
            with self.assertRaises(ValueError):
                main(self.args + ['--resume'] + extra)
            self.assertEqual(files(self.output), before)
        with patch('src.experiment.source_hashes', return_value={}):
            with self.assertRaisesRegex(ValueError, 'source code'):
                main(self.args + ['--resume'])
        with patch('src.experiment.environment_text', return_value='different versions'):
            with self.assertRaisesRegex(ValueError, 'environment'):
                main(self.args + ['--resume'])
        self.assertEqual(files(self.output), before)
        self.assertEqual(self.calls, 3)

    def test_missing_journal_or_modified_identity_rejected_without_predictions(self):
        self.interrupted()
        journal = self.output / 'predictions.jsonl'
        original = journal.read_bytes()
        journal.unlink()
        before = files(self.output)
        with self.assertRaisesRegex(ValueError, 'journal is missing'):
            main(self.args + ['--resume'])
        self.assertEqual(files(self.output), before)
        journal.write_bytes(original)
        manifest_path = self.output / 'manifest.json'
        manifest = json.loads(manifest_path.read_text())
        manifest['generation'] = {'do_sample': True}
        manifest_path.write_text(json.dumps(manifest))
        before = files(self.output)
        with self.assertRaisesRegex(ValueError, 'identity'):
            main(self.args + ['--resume'])
        self.assertEqual(files(self.output), before)
        self.assertEqual(self.calls, 3)

    def test_cli_finalization_after_last_prediction_never_loads_model(self):
        self.fail_at = None
        main(self.args)
        self.assertEqual(self.calls, 8)
        (self.output / 'summary.json').unlink()
        path = self.output / 'manifest.json'
        manifest = json.loads(path.read_text())
        manifest['status'] = 'running'
        path.write_text(json.dumps(manifest))
        with patch('src.experiment.QwenClassifier', side_effect=AssertionError('must not load model')):
            main(self.args + ['--resume'])
        self.assertEqual(self.calls, 8)
        self.assertEqual(json.loads(path.read_text())['status'], 'complete')

    def test_runtime_change_rejected_before_more_predictions(self):
        self.interrupted()
        before = files(self.output)
        with patch.object(self.Classifier, 'metadata', return_value={'device': 'mps'}):
            with self.assertRaisesRegex(ValueError, 'runtime changed'):
                main(self.args + ['--resume'])
        self.assertEqual(self.calls, 3)
        self.assertEqual(files(self.output), before)

    def test_legacy_run_is_read_only(self):
        self.output.mkdir()
        (self.output / 'manifest.json').write_text('{"status":"complete"}')
        before = files(self.output)
        with self.assertRaisesRegex(ValueError, 'historical runs'):
            main(self.args + ['--resume'])
        self.assertEqual(files(self.output), before)


if __name__ == '__main__':
    unittest.main()
