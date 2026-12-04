import tempfile
import unittest
from pathlib import Path
from handlab.data import grouped_split,build_dataset
from handlab.common import write_csv,point_region
from handlab.evaluate import evaluate_records

class BaselineTests(unittest.TestCase):
    def test_transaction_split_preserves_two_views(self):
        ids=["tx%d"%i for i in range(17) for _ in range(2)]
        a=grouped_split(ids)
        self.assertEqual(a,grouped_split(ids))
        self.assertEqual(set(a),set(ids))
        self.assertEqual(set(a.values()),{"train","val","test"})
        # No per-image/view assignment is made; both cameras must inherit the same transaction split.

    def test_region_boundary_and_overlap_are_unknown(self):
        config={"coordinate_system":"normalized","polygons":{
            "Z_shelf":[[0,0],[0.5,0],[0.5,1],[0,1]],
            "Z_out":[[0.5,0],[1,0],[1,1],[0.5,1]]}}
        self.assertEqual(point_region([25,50],config,(100,100)),"Z_shelf")
        self.assertEqual(point_region([50,50],config,(100,100)),"unknown")
        config["polygons"]["Z_trans"]=[[0,0],[1,0],[1,1],[0,1]]
        self.assertEqual(point_region([25,50],config,(100,100)),"unknown")

    def test_misses_count_in_end_to_end_region_accuracy(self):
        truth=[{"image":"a","boxes":[
            {"bbox":[0,0,10,10],"region":"Z_shelf","occlusion":"none"},
            {"bbox":[20,20,30,30],"region":"Z_out","occlusion":"heavy"}]},
            {"image":"empty","boxes":[]}]
        pred=[{"image":"a","detections":[{"bbox":[0,0,10,10],"region":"Z_shelf"},
                                        {"bbox":[20,20,30,30],"region":"Z_out","evidence":"predicted"}]},
              {"image":"empty","detections":[{"bbox":[0,0,10,10]}]}]
        metrics,_=evaluate_records(truth,pred)
        self.assertEqual((metrics["tp"],metrics["fp"],metrics["fn"]),(1,1,1))
        self.assertEqual(metrics["region_accuracy_all_gt"],0.5)
        self.assertEqual(metrics["region_accuracy_matched_only"],1.0)
        self.assertEqual(metrics["by_occlusion"]["heavy"]["recall"],0)

    def test_unknown_region_is_excluded_not_guessed(self):
        truth=[{"image":"a","boxes":[{"bbox":[0,0,10,10],"region":"unknown"}]}]
        metrics,_=evaluate_records(truth,[{"image":"a","detections":[]}])
        self.assertIsNone(metrics["region_accuracy_all_gt"])
        self.assertEqual(metrics["fn"],1)

    def test_missing_empty_prediction_frame_is_an_error(self):
        with self.assertRaises(ValueError):
            evaluate_records([{"image":"empty","boxes":[]}],[])

    def test_unreviewed_frames_never_become_negatives(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/"annotations"
            root.mkdir()
            write_csv(root/"frames.csv",[{"image":"a.jpg","session_id":"tx"}],["image","session_id"])
            write_csv(root/"review.csv",[{"image":"a.jpg","status":"pending"}],["image","status"])
            with self.assertRaisesRegex(ValueError,"Review ALL"):
                build_dataset(root,Path(tmp)/"dataset",42)

if __name__=="__main__":
    unittest.main()
