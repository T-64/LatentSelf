"""Import Claude conversations: the claude.ai export and Claude Code session files.

Only text the owner typed becomes a turn's prompt. Assistant text becomes its answer, so an
item the assistant named is never mistaken for something the owner said. Tool results, slash
commands and local command output are dropped.
"""
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
from html import escape
from itertools import batched
import json
from pathlib import Path
import re

from .gemini import insert_fts

NOISE = re.compile(r"^\s*<(local-command-caveat|command-name|command-message|local-command-stdout|"
                   r"system-reminder|bash-input|bash-stdout|bash-stderr|task-notification)\b")
# Terminal exports mark the owner's prompt with ❯ and the assistant's text with ⏺.
PROMPT, REPLY = "❯ ", "⏺"


def utc(value):
    if not value:
        return ""
    date = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if date.tzinfo is None:
        date = date.replace(tzinfo=timezone.utc)
    return date.astimezone(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")


def create_source_tables(con):
    con.execute("""CREATE TABLE IF NOT EXISTS claude_source(
        conv_id TEXT PRIMARY KEY REFERENCES conversation(id), kind TEXT NOT NULL,
        path TEXT NOT NULL, sha256 TEXT NOT NULL)""")


CJK = re.compile(r"[\u3000-\u9fff\uff00-\uffef]")


def unwrap(text, line):
    """Join a terminal-wrapped line: no space between CJK characters, one space between words."""
    if not text:
        return line
    return text + ("" if CJK.match(text[-1]) or CJK.match(line[0]) else " ") + line


def collapse(blocks):
    """A retried or edited prompt shows up as consecutive identical prompts; keep one."""
    out = []
    for b in blocks:
        if out and out[-1]["prompt"] == b["prompt"]:
            out[-1]["reply"] += b["reply"]
        else:
            out.append(b)
    return out


def key(text):
    return re.sub(r"\s+", "", text)[:200]


def export_conversations(path):
    """claude.ai export: one list of conversations with human/assistant messages."""
    for conv in json.loads(Path(path).read_bytes()):
        blocks, block = [], None
        for msg in conv.get("chat_messages") or []:
            text = (msg.get("text") or "").strip() or "\n\n".join(
                c.get("text", "") for c in msg.get("content") or [] if c.get("type") == "text").strip()
            if msg["sender"] == "human":
                block = dict(prompt=text, ts=utc(msg.get("created_at")), reply=[])
                blocks.append(block)
            elif block is not None and text:
                block["reply"].append(text)
        yield "claude:" + conv["uuid"], conv.get("name") or "", collapse(blocks)


def owner_text(content):
    if isinstance(content, str):
        return "" if NOISE.match(content) else content.strip()
    if any(c.get("type") == "tool_result" for c in content):
        return ""
    return "\n\n".join(c.get("text", "") for c in content if c.get("type") == "text"
                       and not NOISE.match(c.get("text", ""))).strip()


def code_sessions(path):
    """Claude Code JSONL: user/assistant records; one conversation per session id."""
    sessions, titles = {}, {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        sid = rec.get("sessionId")
        if rec.get("type") in ("custom-title", "ai-title") and sid:
            titles.setdefault(sid, rec.get("customTitle") or rec.get("aiTitle"))
        if rec.get("type") not in ("user", "assistant") or rec.get("isSidechain") or rec.get("isMeta"):
            continue
        blocks = sessions.setdefault(sid, [])
        content = rec["message"]["content"]
        if rec["type"] == "user":
            text = owner_text(content)
            if text:
                blocks.append(dict(prompt=text, ts=utc(rec.get("timestamp")), reply=[]))
        elif blocks:
            text = "\n\n".join(c.get("text", "") for c in content if isinstance(c, dict)
                               and c.get("type") == "text").strip()
            if text:
                blocks[-1]["reply"].append(text)
    for sid, blocks in sessions.items():
        if blocks:
            yield "claude-code:" + sid, titles.get(sid, ""), collapse(blocks)


def file_time(path):
    m = re.search(r"(\d{4})-(\d{2})-(\d{2})[-T ]?(\d{2})-?:?(\d{2})-?:?(\d{2})", path.name)
    if m:
        return utc(datetime(*map(int, m.groups())).isoformat())
    return utc(datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat())


def transcript(path):
    """Claude Code terminal export (/export). Prompts start with ❯, replies with ⏺."""
    blocks, block, mode, ts = [], None, None, file_time(path)
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.rstrip()
        if line.startswith(PROMPT):
            block = dict(prompt=line[2:].strip(), ts=ts, reply=[])
            blocks.append(block)
            mode = "prompt"
        elif line.startswith(REPLY) and block is not None:
            text = line[1:].strip()
            # ⏺ also marks tool calls such as "Bash(ls)"; keep only prose.
            mode = None if re.match(r"^[A-Z][\w ]*\(", text) else "reply"
            if mode:
                block["reply"].append(text)
        elif mode == "prompt" and line.startswith("  ") and line.strip():
            block["prompt"] = unwrap(block["prompt"], line.strip())
        elif mode == "reply" and not line.lstrip().startswith("⎿"):
            block["reply"][-1] += "\n" + line[2:] if line.startswith("  ") else "\n" + line
        elif not line.strip():
            if mode == "prompt":
                mode = None
    blocks = [b for b in blocks if b["prompt"] and not b["prompt"].startswith("/")]
    for b in blocks:
        b["reply"] = [r.strip() for r in b["reply"] if r.strip()]
    if blocks:
        yield "claude-code:file:" + path.stem, "", blocks


def sources(root):
    root = Path(root).expanduser()
    export = root / "claude" / "conversations.json"
    if export.is_file():
        yield export, "claude.ai", export_conversations(export)
    folder = root / "sessions" / "claude-code-sessions"
    files = sorted(folder.glob("*")) if folder.is_dir() else []
    for path in files:
        if path.suffix == ".jsonl":
            yield path, "claude-code", code_sessions(path)
    for path in files:
        if path.suffix in (".txt", ".md"):
            yield path, "claude-code-export", transcript(path)


def ingest(con, root):
    """Import new conversations atomically. Exports that repeat a JSONL session's prompts are skipped."""
    counts, inserted = Counter(), []
    with con:
        con.execute("BEGIN IMMEDIATE")
        create_source_tables(con)
        seen = {key(r[0]) for r in con.execute("SELECT prompt FROM turn WHERE source='claude'")}
        for path, kind, convs in sources(root):
            digest = sha256(Path(path).read_bytes()).hexdigest()
            for cid, title, blocks in convs:
                if con.execute("SELECT 1 FROM conversation WHERE id=?", (cid,)).fetchone():
                    counts["skipped"] += 1
                    continue
                if kind == "claude-code-export":
                    fresh = [b for b in blocks if key(b["prompt"]) not in seen]
                    counts["duplicate_turns"] += len(blocks) - len(fresh)
                    blocks = fresh
                blocks = [b for b in blocks if b["prompt"]]
                if not blocks:
                    counts["no_user_messages"] += 1
                    continue
                times = [b["ts"] for b in blocks if b["ts"]]
                con.execute("INSERT INTO conversation(id,source,first_ts,last_ts,n_turns,title) VALUES(?,'claude',?,?,?,?)",
                            (cid, min(times, default=""), max(times, default=""), len(blocks), title))
                con.execute("INSERT INTO claude_source VALUES(?,?,?,?)", (cid, kind, Path(path).name, digest))
                for i, b in enumerate(blocks):
                    tid = sha256(f"{cid}/{i}".encode()).hexdigest()[:16]
                    con.execute("INSERT INTO turn(id,source,kind,ts,prompt,snapshot) VALUES(?,'claude','prompt',?,?,?)",
                                (tid, b["ts"], b["prompt"], digest))
                    con.execute("INSERT INTO turn_conv VALUES(?,?,0)", (tid, cid))
                    reply = "\n\n".join(b["reply"])
                    if reply:
                        con.execute("INSERT INTO answer VALUES(?,0,?,?)", (tid, escape(reply), reply))
                    seen.add(key(b["prompt"]))
                    inserted.append(tid)
                counts["imported"] += 1
                counts["turns"] += len(blocks)
        for batch in batched(inserted, 300):
            insert_fts(con, batch)
    return dict(counts)
