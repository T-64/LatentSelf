import unittest
from itertools import count
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock,patch

from latentself.db import connect
from latentself.interp.experiment import MODELS,experiment,select


class SelectionTest(unittest.TestCase):
    def test_slow_reader_stops_and_nested_screen_reuses_pilot(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp)/"db")
            self.addCleanup(db.close)
            db.executemany("INSERT INTO turn VALUES (?, 'test','prompt','2024',?,'s',0)",
                           ((str(i),f"sample {i}") for i in range(2000)))
            reader,repo,_,_ = MODELS["9b"]
            def encode(texts,layers,formula,experiment):
                return [{str(layers[0]):dict(reader=reader,sae_repo=repo,precision="bf16",formula=formula,
                            n_tokens=2,n_chunks=1,fvu=.4,sse=1 if formula=="card" else 2,variance=2,features=[])}
                        for _ in texts]
            client = Mock()
            client.encode.side_effect = encode
            with patch("latentself.interp.experiment.monotonic",side_effect=count(0,30)):
                with self.assertRaisesRegex(ValueError,"exceeds 8"):
                    experiment(db,client,None,"9b","bf16",emit=lambda _:None,stage="prepare")
            calls = client.encode.call_count
            pilot, = experiment(db,client,None,"9b","bf16",count=1000,layers=[8],stage="pilot",emit=lambda _:None)
            self.assertEqual(pilot["matched_units"],1000)
            self.assertEqual(client.encode.call_count,calls)
            self.assertEqual(db.execute("SELECT count(*) FROM sae_unit").fetchone()[0],400)

    def test_strict_excerpts_and_reader_free_scoring(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp)/"db")
            self.addCleanup(db.close)
            for i in range(60):
                db.execute("INSERT INTO turn VALUES (?, 'test','prompt','2024',?,'s',0)",
                           (str(i),str(i) if i < 50 else " "))
            reader,repo,_,_ = MODELS["9b"]
            def encode(texts,layers,formula,experiment=False):
                replies = []
                for text in texts:
                    i = int(text) if text.strip() else 60
                    # 50 qualifying features at exactly 30 positives / 20 negatives.
                    ids = list(range(50)) if i < 30 else []
                    if i < 29:
                        ids.append(50)
                    if i < 31:
                        ids.append(51)
                    data = dict(reader=reader,sae_repo=repo,precision="bf16",formula=formula,
                                n_tokens=2,n_chunks=1,fvu=.4,sse=1 if formula=="card" else 3,
                                variance=2,active_features=ids,features=[[f,1.,1] for f in ids],
                                ce_tokens=1,delta_ce=.1,l0=5)
                    replies.append({str(layers[0]):data})
                return replies
            client = Mock()
            client.url = "fixture"
            client.encode.side_effect = encode
            llm = Mock(model="fixture")
            def chat(*args,json_schema,**kwargs):
                if "label" in json_schema["properties"]:
                    return dict(label="标签",note="说明")
                return dict(active=[False]*20)
            llm.chat.side_effect = chat
            def offsets(url,payload):
                self.assertTrue(all(t.strip() for t in payload["texts"]))
                return dict(results=[[(0,0),(0,1)] for _ in payload["texts"]])
            with patch("latentself.interp.label.post",side_effect=offsets):
                prepared, = experiment(db,client,llm,"9b","bf16",stage="prepare",layers=[12],emit=lambda _:None)
            self.assertEqual(prepared["eligible_features"],50)
            llm.chat.assert_not_called()
            done, = experiment(db,None,llm,"9b","bf16",stage="score",layers=[12],emit=lambda _:None)
            self.assertEqual((done["features_scored"],done["detect_score"]),(50,.5))
            self.assertEqual(done["full_hours"],prepared["full_hours"])
            self.assertEqual(llm.chat.call_count,100)

    def test_default_and_screened_selection(self):
        def metric(layer, size):
            return dict(model="9b", precision="bf16", layer=layer, sample=size, features_scored=50,
                        detect_score=.8 if layer==16 else .7, fvu=.4, full_hours=1)
        full = [metric(n,2000) for n in MODELS["9b"][3]]
        self.assertEqual(select({"9b/bf16":full})["layer"],16)
        screen = [metric(n,1000) for n in (12,16,20)]
        for rows in (full[:1],screen,screen+[metric(12,2000)]):
            with self.assertRaises(ValueError):
                select({"9b/bf16":rows})
        self.assertEqual(select({"9b/bf16":screen+[metric(16,2000)]})["layer"],16)
        challenger = [dict(metric(n,2000),model="27b",precision="int8",detect_score=.86)
                      for n in MODELS["27b"][3]]
        self.assertEqual(select({"9b/bf16":full, "27b/int8":challenger})["model"],"27b")

    def test_formula_pilot_reuses_the_same_sample_and_does_not_publish_selection_metrics(self):
        with TemporaryDirectory() as root:
            db = connect(Path(root)/"fixture")
            self.addCleanup(db.close)
            db.execute("INSERT INTO turn(id,source,kind,ts,prompt,snapshot) VALUES ('t','test','prompt','2024','sample','s')")
            db.execute("INSERT INTO turn(id,source,kind,ts,prompt,snapshot) VALUES ('u','test','prompt','2024','second sample','s')")
            cli = Mock()
            reader,repo,_,layers = MODELS["9b"]
            def encode(texts,chosen,*,formula,experiment):
                loss = 1 if formula=="card" else 2
                return [{str(chosen[0]):dict(reader=reader,sae_repo=repo,precision="bf16",formula=formula,sse=loss,
                         variance=2,fvu=loss/2,n_tokens=2,n_chunks=1,features=[[1,1.,1]])} for _ in texts]
            cli.encode.side_effect = encode
            for _ in range(2):
                metrics = experiment(db,cli,None,"9b","bf16",stage="pilot",emit=lambda _:None)
                self.assertEqual([m["layer"] for m in metrics],layers)
                self.assertTrue(all(m["formula"]=="card" and m["pilot_units"]==2 for m in metrics))
            self.assertEqual(cli.encode.call_count,2*len(layers))
            db.execute("DELETE FROM meta WHERE k=(SELECT min(k) FROM meta WHERE k LIKE 'sae_exp:%')")
            experiment(db,cli,None,"9b","bf16",stage="pilot",emit=lambda _:None)
            self.assertEqual(cli.encode.call_count,2*len(layers)+1)
            self.assertEqual(len(cli.encode.call_args.args[0]),1)
            self.assertFalse(db.execute("SELECT 1 FROM meta WHERE k LIKE 'sae_metric:%'").fetchone())

    def test_reader_upgrade_requires_all_thresholds(self):
        metrics = {}
        for name,precision,accuracy,error,hours in [("9b","bf16",.7,.5,5),("27b","bf16-offload",.78,.4,25),
                                                    ("27b","int8",.78,.48,8)]:
            metrics[name+"/"+precision] = [dict(model=name,precision=precision,layer=layer,sample=2000,
                features_scored=50,detect_score=accuracy,fvu=error,full_hours=hours) for layer in MODELS[name][3]]
        self.assertEqual(select(metrics)["model"],"9b")
        metrics["27b/int8"][1]["fvu"] = .42
        self.assertEqual(select(metrics)["layer"],24)
        metrics["27b/int8"][1]["features_scored"] = 49
        with self.assertRaises(ValueError):
            select(metrics)
