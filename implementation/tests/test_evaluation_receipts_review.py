"""CPU tests of actual new evaluation bookkeeping functions, no simulator."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from tsbpp.evaluation_receipts import not_run_calibration_metrics, write_calibration_receipts


class EvaluationReceiptReviewTests(unittest.TestCase):
    def rows(self):
        return {'locator':{'targets':[True],'confidence':[.9],'entropy':[.1],'weights':[1.]},
                'effect':{'targets':[0,1],'probabilities':[.4,.6],'weights':[1.,.5]},
                'denominators':{'query_rows':2,'effect_source_pairs':3,'effect_mapped_pairs':2}}

    def result(self):
        return {'status':'not_deployable','epoch':6,'evaluated_weights_sha256':'a'*64,
                'source_role':'val','calibration_target_source':'learned_CRPA',
                'label_source_sha256':'b'*64,'calibration_selection':'fixed_selection'}

    def test_not_run_metrics_have_null_scores_and_zero_evaluated_trials(self):
        result=not_run_calibration_metrics('not_deployable')
        for key in ['seen_train_mean_score','seen_test_mean_score','unseen_test_mean_score','success_count']:
            self.assertIsNone(result[key])
        self.assertFalse(result['rollout_evaluated'])
        self.assertEqual(result['evaluated_trial_count'],0)
        self.assertEqual(result['evaluation_status'],'not_run')
        json.dumps(result,allow_nan=False)

    def test_deployable_must_not_be_reported_as_calibration_skip(self):
        with self.assertRaises(ValueError):
            not_run_calibration_metrics('deployable')

    def test_raw_rows_and_source_reports_persist_exactly_with_hash(self):
        rows=self.rows();result=self.result()
        reports=[{'prompt_uid':'prompt','query_uids':['query'],
                  'steps':[{'supervision':{'admitted_effect_predictions':{
                      'logits':[-.4,.6],'query_transition_indices':[[0,0],[0,1]],
                      'soft_targets':[.2,.7]}}}]}]
        before=copy.deepcopy((rows,result,reports))
        with tempfile.TemporaryDirectory() as tmp:
            receipt=write_calibration_receipts(tmp,result,rows,reports)
            raw_path=Path(tmp)/receipt['path']
            raw=json.loads(raw_path.read_text())
            aggregate=json.loads((Path(tmp)/'VAL_runtime_calibration.json').read_text())
            self.assertEqual(raw['raw_rows'],rows)
            self.assertEqual(raw['source_reports'],reports)
            self.assertEqual(receipt['sha256'],hashlib.sha256(raw_path.read_bytes()).hexdigest())
            self.assertEqual(aggregate['raw_rows_receipt'],receipt)
        self.assertEqual((rows,result,reports),before)

    def test_missing_historical_logits_are_not_reconstructed(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_calibration_receipts(tmp,self.result(),self.rows(),[{'steps':[]}])
            raw=json.loads((Path(tmp)/'VAL_runtime_calibration_rows.json').read_text())
            self.assertNotIn('logits',raw['raw_rows']['effect'])
            self.assertNotIn('prompt_uid',raw['source_reports'][0])

    def test_nan_in_raw_report_fails_before_any_receipt_is_written(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                write_calibration_receipts(tmp,self.result(),self.rows(),[{'bad':float('nan')}])
            self.assertEqual(list(Path(tmp).iterdir()),[])

    def test_both_row_branches_are_required(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                write_calibration_receipts(tmp,self.result(),{'effect':{}},[])


if __name__=='__main__':
    unittest.main()
