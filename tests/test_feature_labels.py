import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock,patch

from latentself.interp.label import evaluate,feature_probabilities,measure,save_detection,snippet,split_examples


class LabelTest(unittest.TestCase):
    def test_single_excerpt_scores_reuse_names_and_can_be_rethresholded(self):
        from latentself.db import connect
        from latentself.interp.experiment import register
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp)/"db")
            self.addCleanup(db.close)
            run = register(db,"9b","bf16",8,"card","turn_self")
            llm = Mock(model="fixture")
            bundle = dict(training={"strong":[]},held=[("first",True),("second",False)])
            llm.chat.side_effect = [dict(label="标签",note="说明"),dict(active=[False,False])]
            with patch("latentself.interp.label.prepare_examples",return_value=bundle):
                measure(db,None,llm,run,[7],emit=lambda _:None)
            def single(threshold):
                return measure(db,None,llm,run,[7],stage="score",detection_method="single",
                               threshold=threshold,emit=lambda _:None)
            llm.chat.reset_mock()
            llm.chat.side_effect = [{"probability":.75},{"probability":.25}]
            self.assertEqual(single(.75)["scores"],[1.])
            self.assertEqual(single(.8)["scores"],[.5])
            self.assertEqual(single(.75)["skipped"],1)
            self.assertEqual(llm.chat.call_count,2)
            for call,text in zip(llm.chat.call_args_list,("first","second"),strict=True):
                payload = json.loads(call.args[0][-1]["content"])
                self.assertEqual(payload,dict(label=dict(label="标签",note="说明"),excerpt=text))
            stored = dict(db.execute("SELECT evaluation,prediction_bits FROM feature_detection"))
            self.assertEqual(stored,{"initial":"00","single-probability-v1@0.75":"10","single-probability-v1@0.8":"00"})
            self.assertEqual(db.execute("SELECT detect_score FROM feature").fetchone()[0],.5)
            # A different prompt must not reuse scores for the previous input.
            for invalid in (False,1.1,float("nan"),"0.5"):
                llm.chat.side_effect = [{"probability":invalid}]
                with self.assertRaisesRegex(ValueError,"invalid activation probability"):
                    feature_probabilities(db,llm,run,7,dict(label="新名",note="说明"),bundle["held"])
            self.assertEqual(json.loads(db.execute("SELECT probabilities FROM feature_probability").fetchone()[0]),[.75,.25])

    def test_batch_can_follow_single_on_a_fresh_feature(self):
        from latentself.db import connect
        from latentself.interp.experiment import register
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp)/"db")
            self.addCleanup(db.close)
            run = register(db,"9b","bf16",8,"card","turn_self")
            llm = Mock(model="fixture")
            bundle = dict(training={"strong":[]},held=[("first",True),("second",False)])
            llm.chat.side_effect = [dict(label="标签",note="说明"),{"probability":.2},{"probability":.1}]
            with patch("latentself.interp.label.prepare_examples",return_value=bundle):
                result = measure(db,None,llm,run,[7],detection_method="single",emit=lambda _:None)
            self.assertEqual(result["scores"],[.5])
            self.assertIsNone(db.execute("SELECT detect_score FROM feature").fetchone()[0])
            llm.chat.reset_mock()
            llm.chat.side_effect = [dict(active=[True,False])]
            result = measure(db,None,llm,run,[7],stage="score",emit=lambda _:None)
            self.assertEqual(result["scores"],[1.])
            self.assertEqual(llm.chat.call_count,1)
            self.assertEqual(dict(db.execute("SELECT evaluation,prediction_bits FROM feature_detection")),
                             {"initial":"10","single-probability-v1@0.5":"00"})

    def test_half_score_retains_distinct_answer_patterns(self):
        held = [("a",True),("b",False),("c",False),("d",True)]
        llm = Mock()
        for answers in ([True]*4,[False]*4,[True,True,False,False]):
            with self.subTest(answers=answers):
                llm.chat.return_value = {"active":answers}
                predictions = []
                self.assertEqual(evaluate(llm,{},held,predictions=predictions),.5)
                self.assertEqual(predictions,answers)

    def test_labeler_and_reader_can_run_at_different_times(self):
        from latentself.db import connect
        from latentself.interp.experiment import register
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp)/"db")
            self.addCleanup(db.close)
            run = register(db,"9b","bf16",8,"card","turn_self")
            llm = Mock(model="fixture")
            bundle = dict(training=dict(strong=["x"],random_active=[],inactive=["y"]),held=[("a",True),("b",False)])
            with patch("latentself.interp.label.prepare_examples",return_value=bundle) as reader:
                self.assertEqual(measure(db,None,llm,run,[7],stage="prepare")["prepared"],1)
                stats = measure(db,None,llm,run,[7,8,9],stage="prepare",limit=1)
                self.assertEqual((stats["skipped"],stats["prepared"],stats["limited"]),(1,1,1))
                llm.chat.assert_not_called()
                llm.chat.side_effect = [dict(label="标签",note="说明"),dict(active=[True,False])]
                self.assertEqual(measure(db,None,llm,run,[7],stage="score")["scores"],[1.0])
                self.assertEqual(measure(db,None,llm,run,[7],stage="score")["skipped"],1)
                self.assertEqual(reader.call_count,2)
                self.assertEqual(tuple(db.execute("SELECT evaluation,truth_bits,prediction_bits FROM feature_detection").fetchone()),
                                 ("initial","10","10"))
                llm.chat.return_value = {"active":[False,False]}
                llm.chat.side_effect = None
                answers = []
                label = dict(label="标签",note="说明")
                self.assertEqual(evaluate(llm,label,bundle["held"],predictions=answers),.5)
                with db:
                    save_detection(db,run,7,"repeat",llm.model,label,bundle["held"],answers)
                self.assertEqual([tuple(r) for r in db.execute("SELECT evaluation,prediction_bits FROM feature_detection ORDER BY evaluation")],
                                 [("initial","10"),("repeat","00")])
                self.assertEqual(db.execute("SELECT detect_score FROM feature WHERE run_id=? AND feature=7",(run,)).fetchone()[0],1.)

    def test_no_holdout_reuse_balanced_scoring_and_exact_span(self):
        for n in (5,30,50):
            best,random,neg,holdout = split_examples(range(n),range(n,n+30),42)
            self.assertFalse(set(best+random+neg)&{u for u,_ in holdout})
            self.assertFalse(set(best)&set(random))
            self.assertTrue(holdout)
            if n >= 30:
                self.assertEqual((len(best),len(random),len(neg)),(10,10,10))
                self.assertEqual((len(holdout),sum(truth for _,truth in holdout)),(20,10))
                self.assertEqual(len(set(best+random+neg+[uid for uid,_ in holdout])),50)
        llm = Mock()
        llm.chat.return_value = dict(active=[True,True,True,True])
        self.assertEqual(evaluate(llm,{},[("a",True),("b",True),("c",True),("d",False)]),.5)
        self.assertEqual(snippet("abc",[(0,1),(1,2),(2,3)],1,True),"a«b»c")
