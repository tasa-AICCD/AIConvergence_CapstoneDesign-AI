"""성능 비교에서 중복 탐지와 배경 사진의 오탐 집계 확인 기능."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from evaluate_pothole_settings import score_records
from evaluate_damage_improvement import score_classes


class DetectionMetricTests(unittest.TestCase):
    def test_duplicate_predictions_match_only_one_truth(self):
        records=[{'truth':[[0,0,10,10]],'boxes':[[0,0,10,10],[0,0,10,10]],'scores':[.9,.8]}]
        result=score_records(records,.25)
        self.assertEqual((result['tp'],result['fp'],result['fn']),(1,1,0))
        self.assertEqual(result['precision'],.5)

    def test_background_false_positives_and_threshold(self):
        records=[{'truth':[],'boxes':[[0,0,10,10]],'scores':[.1]},
                 {'truth':[[0,0,10,10]],'boxes':[],'scores':[]}]
        low=score_records(records,.05)
        high=score_records(records,.25)
        self.assertEqual(low['false_positive_negative_images'],1)
        self.assertEqual(high['false_positive_negative_images'],0)
        self.assertEqual(high['fn'],1)

    def test_overlapping_wrong_class_does_not_match_truth(self):
        records=[{'truth':[[0,0,10,10]],'truth_classes':[0],
                  'boxes':[[0,0,10,10]],'classes':[1],'scores':[.9]}]
        result=score_classes(records,.25)
        self.assertEqual(result['classes']['pothole']['fn'],1)
        self.assertEqual(result['classes']['longitudinal_crack']['fp'],1)
        self.assertEqual(result['micro_recall'],0)


if __name__=='__main__':
    unittest.main()
