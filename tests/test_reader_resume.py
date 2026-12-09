import sqlite3
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from latentself.backends import InferenceHTTPError, InferenceReadTimeout, InferenceUnavailable
from latentself.db import connect
from latentself.interp.baseline import import_activations
from latentself.interp.encode import Client, encode, store_unit
from latentself.interp.experiment import register


class ReaderResumeTest(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.db = connect(Path(directory.name)/"db")
        self.addCleanup(self.db.close)
        self.run = register(self.db,"9b","bf16",24,"card","turn_self")
        row = self.db.execute("SELECT reader,sae_repo,precision FROM sae_run WHERE id=?",(self.run,)).fetchone()
        self.data = dict(row,formula="card",n_tokens=2,n_chunks=1,fvu=.4,features=[[1,1.,1]])

    @patch("latentself.interp.encode.sleep")
    @patch("latentself.interp.encode.post")
    def test_only_transient_reader_errors_are_retried(self,post,sleep):
        client = Client()
        transient = InferenceUnavailable("tunnel offline")
        post.side_effect = [transient, transient, {"results":[1]}]
        with self.assertLogs("latentself.interp.encode"):
            self.assertEqual(client.request("/baseline",{"list":True}),[1])
        self.assertEqual([call.args for call in sleep.call_args_list],[(2,),(4,)])
        post.reset_mock()
        post.side_effect = InferenceHTTPError(400)
        with self.assertRaises(InferenceHTTPError):
            client.request("/encode",{})
        self.assertEqual(post.call_count,1)
        post.reset_mock()
        post.side_effect = transient
        with self.assertLogs("latentself.interp.encode"), self.assertRaises(InferenceUnavailable):
            client.request("/encode",{})
        self.assertEqual(post.call_count,6)

    @patch("latentself.backends.build_opener")
    def test_long_turn_extends_deadline_without_replaying_a_busy_reader(self,build):
        opener = build.return_value
        opener.open.side_effect = TimeoutError("read timed out")
        for size,seconds in [(100,600),(700_000,700)]:
            with self.subTest(size=size):
                opener.reset_mock()
                with self.assertRaises(InferenceReadTimeout):
                    Client().encode(["x"*size],[24])
                self.assertEqual(opener.open.call_count,1)
                self.assertEqual(opener.open.call_args.kwargs["timeout"],seconds)

    def test_interrupted_batch_resumes_then_only_changed_text_is_encoded(self):
        self.db.executemany("INSERT INTO turn VALUES (?,'test','prompt','2024',?,'s',0)",
                            [(str(i),f"text {i}") for i in range(20)])
        client = Mock()
        client.encode.side_effect = [[{"24":self.data}]*16,InferenceUnavailable("tunnel offline")]
        first = encode(self.db,client,self.run,emit=lambda _:None)
        self.assertEqual((first["success"],first["interrupted"]),(16,"InferenceUnavailable"))
        client.encode.side_effect = lambda texts,*a,**kw:[{"24":self.data} for _ in texts]
        resumed = encode(self.db,client,self.run,emit=lambda _:None)
        self.assertEqual((resumed["skipped"],resumed["success"]),(16,4))
        self.db.execute("UPDATE turn SET prompt='changed' WHERE id='1'")
        changed = encode(self.db,client,self.run,limit=1,emit=lambda _:None)
        self.assertEqual((changed["skipped"],changed["success"]),(19,1))
        self.assertEqual(client.encode.call_args.args[0],["changed"])
        self.assertEqual(self.db.execute("SELECT count(*) FROM sae_act").fetchone()[0],20)

    def test_baseline_metadata_and_activations_commit_together(self):
        run = register(self.db,"9b","bf16",24,"card","baseline")
        client = Mock()
        items = [dict(id="a",hash="h",source="fixture"),dict(id="b",hash="j",source="fixture")]
        client.request.side_effect = lambda path,payload:items if payload.get("list") else self.data
        self.db.execute("""CREATE TEMP TRIGGER fail_write BEFORE INSERT ON baseline_unit BEGIN
                           SELECT RAISE(ABORT,'injected error'); END""")
        with self.assertRaises(sqlite3.IntegrityError):
            import_activations(self.db,client,run)
        for table in ("sae_unit","sae_act","baseline_unit"):
            self.assertEqual(self.db.execute(f"SELECT count(*) FROM {table}").fetchone()[0],0)
        self.db.execute("DROP TRIGGER fail_write")
        # A previous-version checkpoint may lack its public metadata.
        store_unit(self.db,run,"a","h",self.data)
        self.assertEqual(import_activations(self.db,client,run)["success"],2)
        client.request.reset_mock()
        self.assertEqual(import_activations(self.db,client,run)["skipped"],2)
        self.assertEqual(client.request.call_count,1)

    def test_external_writer_can_commit_during_reader_request(self):
        self.db.executemany("INSERT INTO turn VALUES (?,'test','prompt','2024',?,'s',0)",
                            [(str(i),f"text {i}") for i in range(140)])
        self.db.commit()
        other = sqlite3.connect(self.db.execute("PRAGMA database_list").fetchone()[2])
        self.addCleanup(other.close)
        def reply(texts,*args,**kwargs):
            with other:
                other.execute("INSERT OR REPLACE INTO meta VALUES ('fixture_writer',random())")
            return [{"24":self.data} for _ in texts]
        client = Mock()
        client.encode.side_effect = reply
        stats = encode(self.db,client,self.run,emit=lambda _:None)
        self.assertEqual((stats["success"],stats["failed"]),(140,0))
