"""Derive public report aggregates from already verified artifacts; no inference."""
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'results/base_10x10_500'


def prepare():
    summary = json.loads((RUN / 'summary.json').read_text())
    verification = json.loads((RUN / 'verification.json').read_text())
    manifest = json.loads((RUN / 'manifest.json').read_text())
    plan = json.loads((RUN / 'plan.json').read_text())
    assert verification['passed'] and verification['predictions_verified'] == 50000
    assert manifest['status'] == 'complete' and summary['num_predictions'] == 50000
    assert plan['config'] == manifest['config']
    a = summary['accuracy_matrix']
    def sd(values):
        values = list(values); mean = sum(values) / len(values)
        return math.sqrt(sum((v - mean) ** 2 for v in values) / len(values))
    calculated = dict(mean_accuracy=sum(map(sum, a))/100,
                      order_sensitivity=sum(sd(row) for row in a)/10,
                      selection_sensitivity=sum(sd(col) for col in zip(*a))/10)
    calculated['selection_over_order'] = calculated['selection_sensitivity']/calculated['order_sensitivity']
    for key, value in calculated.items():
        assert math.isclose(summary[key], value, abs_tol=1e-12)
        assert math.isclose(verification['metrics'][key], value, abs_tol=1e-12)
    failure_counts = dict(Counter(row['raw_output'].strip() for row in verification['failure_records']))
    assert sum(failure_counts.values()) == summary['parse_failures'] == 500
    sources = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
               for p in (RUN/'summary.json', RUN/'manifest.json', RUN/'plan.json', RUN/'verification.json')}
    history = []
    for folder, label in (('base_pilot','Base pilot'),('base_intermediate','Base intermediate'),('base_200','Base 200'),('base_10x10_500','Base final')):
        p = ROOT/'results'/folder
        s = json.loads((p/'summary.json').read_text()); cfg=json.loads((p/'plan.json').read_text())['config']
        assert json.loads((p/'verification.json').read_text())['passed']
        history.append(dict(label=label, design=[cfg['num_sets'],cfg['num_permutations'],cfg['num_test']],
                            **{k:s[k] for k in ('mean_accuracy','order_sensitivity','selection_sensitivity','selection_over_order','parse_failures','num_predictions')}))
    result = dict(config=plan['config'], metrics=calculated, accuracy_matrix=a,
                  correct=sum(x['num_correct'] for x in summary['configurations']),
                  num_predictions=50000, unique_test_articles=500, test_label_counts=plan['test_label_counts'],
                  parse_failures=500, failure_output_counts=failure_counts,
                  inference_seconds=summary['inference_seconds'], wall_seconds=verification['wall_seconds'],
                  resume_attempts=len(manifest['attempts']), verification_passed=True, verified_configurations=100,
                  paper=dict(source='https://arxiv.org/pdf/2511.09700',table='Appendix Table 4: Qwen2.5 1.5B / ag_news',
                             order_sensitivity=0.00911,selection_sensitivity=0.00729,selection_over_order=0.00729/0.00911),
                  history=history, source_sha256=sources)
    target=ROOT/'report/final_analysis.json'
    target.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    return result


if __name__ == '__main__':
    a=prepare();print(json.dumps(a['metrics'],indent=2))
