"""Consistency checks for the public final report aggregate and pinned design."""
import json
import math
from pathlib import Path
import unittest

ROOT=Path(__file__).resolve().parents[1]

class FinalArtifactTests(unittest.TestCase):
    def test_final_metrics_from_matrix(self):
        d=json.loads((ROOT/'report/final_analysis.json').read_text())
        a=d['accuracy_matrix']
        self.assertEqual([len(r) for r in a],[10]*10)
        def sd(v):
            v=list(v);m=sum(v)/len(v)
            return math.sqrt(sum((x-m)**2 for x in v)/len(v))
        order=sum(sd(r) for r in a)/10
        selection=sum(sd(c) for c in zip(*a))/10
        for key,value in [('mean_accuracy',sum(map(sum,a))/100),('order_sensitivity',order),
                          ('selection_sensitivity',selection),('selection_over_order',selection/order)]:
            self.assertAlmostEqual(d['metrics'][key],value,places=12)
        self.assertEqual(d['correct'],37120)
        self.assertEqual(sum(d['failure_output_counts'].values()),500)
        self.assertTrue(d['verification_passed'])

    def test_pinned_final_configuration(self):
        c=json.loads((ROOT/'experiments/base_final.json').read_text())
        d=json.loads((ROOT/'report/final_analysis.json').read_text())
        self.assertEqual(c,d['config'])
        self.assertEqual((c['num_sets'],c['num_permutations'],c['num_test'],c['seed']),(10,10,500,180))
        self.assertEqual(c['prompt_mode'],'completion')

    def test_figures_and_report_exist(self):
        for name in ['accuracy_matrix','sensitivity_comparison','parser_failures']:
            for ext in ['png','svg']:
                self.assertGreater((ROOT/f'report/figures/{name}.{ext}').stat().st_size,1000)
        self.assertGreater((ROOT/'output/pdf/dsc180a_q1_final_report.pdf').stat().st_size,10000)
        self.assertIn('74.24%',(ROOT/'report/final_report.md').read_text())
