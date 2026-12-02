"""Tests for the JSON-only resume metadata compatibility layer; no inference."""
import unittest
from unittest.mock import patch
from scripts import resume_json_metadata as launcher


class MetadataCompatibilityTests(unittest.TestCase):
    def test_tuple_matches_saved_json(self):
        self.assertEqual(launcher.json_metadata({'labels': ('World', 'Sports'), 'device':'mps'}),
                         {'labels':['World','Sports'], 'device':'mps'})

    def test_real_changes_remain_visible(self):
        self.assertNotEqual(launcher.json_metadata({'dtype':'bfloat16'}),
                            launcher.json_metadata({'dtype':'float32'}))
        with self.assertRaises(ValueError):
            launcher.json_metadata({'invalid':float('nan')})

    def test_resume_required(self):
        with self.assertRaises(SystemExit):
            launcher.main(['--config','anything.json'])

    def test_patch_scoped_and_arguments_preserved(self):
        class FakeClassifier:
            def metadata(self):
                return {'labels':('World',), 'generation':{'do_sample':False}}
        original=FakeClassifier.metadata
        args=['--resume','--config','example.json']
        def fake_main(argv):
            self.assertEqual(argv,args)
            self.assertEqual(FakeClassifier().metadata(),{'labels':['World'],'generation':{'do_sample':False}})
        with patch.object(launcher,'QwenClassifier',FakeClassifier), patch.object(launcher,'experiment_main',fake_main):
            launcher.main(args)
        self.assertIs(FakeClassifier.metadata,original)
