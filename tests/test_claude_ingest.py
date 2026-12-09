import json
from pathlib import Path
import tempfile
import unittest

from latentself.db import connect
from latentself.ingest.claude import ingest


class ClaudeIngest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.db = connect(self.root / "test.db")
        self.addCleanup(self.db.close)
        (self.root / "claude").mkdir()
        (self.root / "sessions" / "claude-code-sessions").mkdir(parents=True)
        msg = lambda sender, text, ts: dict(sender=sender, text=text, content=[], created_at=ts)
        (self.root / "claude" / "conversations.json").write_text(json.dumps([
            dict(uuid="u1", name="Demo", chat_messages=[
                msg("human", "first question", "2026-06-01T10:00:00Z"),
                msg("human", "first question", "2026-06-01T10:00:05Z"),
                msg("assistant", "an answer naming Some Film", "2026-06-01T10:00:09Z")]),
            dict(uuid="u2", name="Empty", chat_messages=[msg("assistant", "hello", "2026-06-01T10:00:00Z")])]))
        rec = lambda t, content, **kw: dict(type=t, sessionId="s1", timestamp="2026-07-01T09:00:00Z",
                                            message=dict(content=content), **kw)
        rows = [dict(type="ai-title", aiTitle="Session", sessionId="s1"),
                rec("user", "hello there"),
                rec("assistant", [dict(type="text", text="hi"), dict(type="tool_use", name="Bash")]),
                rec("user", [dict(type="tool_result", content="ls output")]),
                rec("user", "<command-name>/fast</command-name>"),
                rec("user", "meta text", isMeta=True),
                rec("assistant", [dict(type="text", text="more")]),
                rec("user", "长一点的中文问题")]
        (self.root / "sessions" / "claude-code-sessions" / "s.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        (self.root / "sessions" / "claude-code-sessions" / "2026-07-02-101500.txt").write_text(
            "❯ 长一点的中文\n  问题\n\n⏺ repeat\n\n❯ /resume\n\n❯ a new\n  prompt\n\n⏺ Bash(ls)\n  ⎿ out\n\n⏺ prose reply\n  second line\n")

    def turns(self):
        return self.db.execute("""SELECT tc.conv_id, t.prompt, COALESCE(a.text,'') FROM turn t
            JOIN turn_conv tc ON tc.turn_id=t.id LEFT JOIN answer a ON a.turn_id=t.id ORDER BY tc.conv_id, t.id""").fetchall()

    def test_speakers_noise_and_dedupe(self):
        counts = ingest(self.db, self.root)
        self.assertEqual(counts["imported"], 3)
        self.assertEqual(counts["no_user_messages"], 1)
        self.assertEqual(counts["duplicate_turns"], 1)
        rows = {(r[0], r[1]): r[2] for r in self.turns()}
        # A retried prompt is kept once; the assistant's text is an answer, never a prompt.
        self.assertEqual(rows[("claude:u1", "first question")], "an answer naming Some Film")
        self.assertEqual(rows[("claude-code:s1", "hello there")], "hi\n\nmore")
        self.assertIn(("claude-code:s1", "长一点的中文问题"), rows)
        # The export repeats a JSONL prompt (wrapped differently), skips slash commands and tool calls.
        self.assertEqual(rows[("claude-code:file:2026-07-02-101500", "a new prompt")], "prose reply\nsecond line")
        self.assertEqual(len(rows), 4)
        self.assertFalse(self.db.execute("SELECT 1 FROM turn WHERE prompt LIKE '%command-name%' OR prompt LIKE '%meta%'").fetchone())

    def test_repeat_is_a_noop(self):
        ingest(self.db, self.root)
        changes = self.db.total_changes
        self.assertEqual(ingest(self.db, self.root), {"skipped": 3, "no_user_messages": 1})
        self.assertEqual(changes, self.db.total_changes)
        self.assertEqual(self.db.execute("SELECT count(*) FROM fts_turn WHERE fts_turn MATCH 'prompt'").fetchone()[0], 1)


if __name__ == "__main__":
    unittest.main()
