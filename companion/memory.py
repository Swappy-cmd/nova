"""Long-term memory that survives restarts and "new chats".

Three kinds of remembering, all in one SQLite file:

  facts      durable things about the user, stated or inferred ("landlord is
             Mr Sharma", "DBMS exam on the 24th"), each with an embedding so
             the relevant ones can be found by meaning, not keyword
  messages   every turn of every session, verbatim
  sessions   a short summary written when a session ends, so the assistant
             can say "last night we talked about your OS assignment"

Embeddings come from Ollama (`qwen3-embedding:0.6b`, ~1 GB, fast). If the
embedding model is missing, facts still work - recall falls back to recency.
"""
from __future__ import annotations

import json
import logging
import sqlite3
import threading
import time
from pathlib import Path
from typing import List, Optional, Tuple

import httpx
import numpy as np

log = logging.getLogger("companion.memory")

SCHEMA = """
CREATE TABLE IF NOT EXISTS facts (
  id INTEGER PRIMARY KEY, text TEXT NOT NULL, kind TEXT NOT NULL DEFAULT 'fact',
  created REAL NOT NULL, last_used REAL, uses INTEGER NOT NULL DEFAULT 0,
  embedding BLOB, source TEXT);
CREATE TABLE IF NOT EXISTS sessions (
  id INTEGER PRIMARY KEY, started REAL NOT NULL, ended REAL, summary TEXT, embedding BLOB);
CREATE TABLE IF NOT EXISTS messages (
  id INTEGER PRIMARY KEY, session INTEGER NOT NULL, role TEXT NOT NULL,
  content TEXT NOT NULL, ts REAL NOT NULL);
CREATE TABLE IF NOT EXISTS reminders (
  id INTEGER PRIMARY KEY, due REAL NOT NULL, text TEXT NOT NULL, created REAL NOT NULL,
  done INTEGER NOT NULL DEFAULT 0, fired REAL);
CREATE INDEX IF NOT EXISTS reminders_due ON reminders(done, due);
"""


class Memory:
    def __init__(self, db: Path, ollama: str, embed_model: str) -> None:
        db.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(db), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(SCHEMA)
        self._lock = threading.RLock()
        self.ollama = ollama.rstrip("/")
        self.embed_model = embed_model
        self._embed_ok: Optional[bool] = None
        self.session_id = self._open_session()

    # ------------------------------------------------------------ embeddings
    def embed(self, text: str) -> Optional[np.ndarray]:
        if self._embed_ok is False:
            return None
        try:
            r = httpx.post(f"{self.ollama}/api/embed",
                           json={"model": self.embed_model, "input": text[:4000], "keep_alive": "30m", "options": {"num_ctx": 2048}},
                           timeout=60)
            r.raise_for_status()
            v = np.asarray(r.json()["embeddings"][0], dtype=np.float32)
            v /= (np.linalg.norm(v) + 1e-9)
            self._embed_ok = True
            return v
        except Exception as exc:
            if self._embed_ok is None:
                log.warning("embeddings unavailable (%s); recall falls back to recency", exc)
            self._embed_ok = False
            return None

    @staticmethod
    def _blob(v: Optional[np.ndarray]) -> Optional[bytes]:
        return None if v is None else v.astype(np.float32).tobytes()

    @staticmethod
    def _vec(b: Optional[bytes]) -> Optional[np.ndarray]:
        return None if b is None else np.frombuffer(b, dtype=np.float32)

    # ------------------------------------------------------------ facts
    def remember(self, text: str, kind: str = "fact", source: str = "user") -> Tuple[int, bool]:
        """Store a fact unless a near-duplicate exists. Returns (id, is_new)."""
        text = " ".join(text.split()).strip()
        if not text:
            raise ValueError("empty fact")
        v = self.embed(text)
        with self._lock:
            if v is not None:
                for row in self._conn.execute("SELECT id, text, embedding FROM facts"):
                    ev = self._vec(row["embedding"])
                    if ev is not None and float(np.dot(v, ev)) > 0.92:
                        self._conn.execute("UPDATE facts SET text=?, last_used=? WHERE id=?",
                                           (text, time.time(), row["id"]))
                        self._conn.commit()
                        return row["id"], False
            else:
                row = self._conn.execute("SELECT id FROM facts WHERE lower(text)=lower(?)", (text,)).fetchone()
                if row:
                    return row["id"], False
            cur = self._conn.execute(
                "INSERT INTO facts(text, kind, created, embedding, source) VALUES (?,?,?,?,?)",
                (text, kind, time.time(), self._blob(v), source))
            self._conn.commit()
            return cur.lastrowid, True

    def forget(self, fact_id: int) -> bool:
        with self._lock:
            n = self._conn.execute("DELETE FROM facts WHERE id=?", (fact_id,)).rowcount
            self._conn.commit()
            return n > 0

    def all_facts(self) -> List[sqlite3.Row]:
        with self._lock:
            return list(self._conn.execute("SELECT id, text, kind, created, uses FROM facts ORDER BY id"))

    def recall(self, query: str, k: int = 8) -> List[dict]:
        v = self.embed(query)
        with self._lock:
            rows = list(self._conn.execute("SELECT id, text, kind, created, embedding FROM facts"))
        scored = []
        for r in rows:
            ev = self._vec(r["embedding"])
            score = float(np.dot(v, ev)) if (v is not None and ev is not None) else 0.0
            # gentle recency bias so ties prefer newer facts
            age_days = (time.time() - r["created"]) / 86400.0
            scored.append((score - 0.002 * age_days, r))
        scored.sort(key=lambda t: t[0], reverse=True)
        out = []
        for score, r in scored[:k]:
            if v is not None and score < 0.35 and out:
                continue
            out.append({"id": r["id"], "text": r["text"], "kind": r["kind"], "score": round(score, 3)})
        if out:
            with self._lock:
                self._conn.executemany("UPDATE facts SET uses=uses+1, last_used=? WHERE id=?",
                                       [(time.time(), o["id"]) for o in out])
                self._conn.commit()
        return out

    def profile_facts(self, limit: int = 20) -> List[str]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT text FROM facts WHERE kind='profile' ORDER BY id DESC LIMIT ?", (limit,))
            return [r["text"] for r in rows]

    # ------------------------------------------------------------ sessions & messages
    def _open_session(self) -> int:
        with self._lock:
            cur = self._conn.execute("INSERT INTO sessions(started) VALUES (?)", (time.time(),))
            self._conn.commit()
            return cur.lastrowid

    def log_message(self, role: str, content: str) -> None:
        with self._lock:
            self._conn.execute("INSERT INTO messages(session, role, content, ts) VALUES (?,?,?,?)",
                               (self.session_id, role, content, time.time()))
            self._conn.commit()

    def session_messages(self, session: Optional[int] = None) -> List[sqlite3.Row]:
        with self._lock:
            return list(self._conn.execute(
                "SELECT role, content, ts FROM messages WHERE session=? ORDER BY id",
                (session or self.session_id,)))

    def close_session(self, summary: Optional[str]) -> None:
        v = self.embed(summary) if summary else None
        with self._lock:
            self._conn.execute("UPDATE sessions SET ended=?, summary=?, embedding=? WHERE id=?",
                               (time.time(), summary, self._blob(v), self.session_id))
            self._conn.commit()

    def unsummarised_sessions(self) -> List[int]:
        with self._lock:
            return [r["id"] for r in self._conn.execute(
                "SELECT s.id FROM sessions s WHERE s.summary IS NULL AND s.id != ? "
                "AND EXISTS (SELECT 1 FROM messages m WHERE m.session=s.id)", (self.session_id,))]

    def summarise_session(self, session: int, summary: str) -> None:
        v = self.embed(summary)
        with self._lock:
            self._conn.execute("UPDATE sessions SET summary=?, embedding=?, ended=COALESCE(ended, ?) WHERE id=?",
                               (summary, self._blob(v), time.time(), session))
            self._conn.commit()

    def recent_sessions(self, n: int = 3) -> List[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, started, ended, summary FROM sessions WHERE summary IS NOT NULL "
                "ORDER BY id DESC LIMIT ?", (n,))
            return [dict(r) for r in rows]

    def related_sessions(self, query: str, k: int = 2) -> List[dict]:
        v = self.embed(query)
        if v is None:
            return self.recent_sessions(k)
        with self._lock:
            rows = list(self._conn.execute(
                "SELECT id, started, summary, embedding FROM sessions WHERE summary IS NOT NULL"))
        scored = [(float(np.dot(v, self._vec(r["embedding"]))), r) for r in rows if r["embedding"]]
        scored.sort(key=lambda t: t[0], reverse=True)
        return [{"id": r["id"], "started": r["started"], "summary": r["summary"], "score": round(s, 3)}
                for s, r in scored[:k] if s > 0.3]

    # ------------------------------------------------------------ reminders
    def add_reminder(self, due: float, text: str) -> int:
        with self._lock:
            cur = self._conn.execute("INSERT INTO reminders(due, text, created) VALUES (?,?,?)",
                                     (due, text, time.time()))
            self._conn.commit()
            return cur.lastrowid

    def due_reminders(self, now: Optional[float] = None) -> List[dict]:
        with self._lock:
            rows = self._conn.execute("SELECT id, due, text FROM reminders WHERE done=0 AND due<=? ORDER BY due",
                                      (now or time.time(),))
            return [dict(r) for r in rows]

    def pending_reminders(self) -> List[dict]:
        with self._lock:
            rows = self._conn.execute("SELECT id, due, text FROM reminders WHERE done=0 ORDER BY due")
            return [dict(r) for r in rows]

    def mark_fired(self, rid: int) -> None:
        with self._lock:
            self._conn.execute("UPDATE reminders SET done=1, fired=? WHERE id=?", (time.time(), rid))
            self._conn.commit()

    def cancel_reminder(self, rid: int) -> bool:
        with self._lock:
            n = self._conn.execute("UPDATE reminders SET done=1 WHERE id=? AND done=0", (rid,)).rowcount
            self._conn.commit()
            return n > 0

    def stats(self) -> dict:
        with self._lock:
            f = self._conn.execute("SELECT COUNT(*) FROM facts").fetchone()[0]
            s = self._conn.execute("SELECT COUNT(*) FROM sessions").fetchone()[0]
            m = self._conn.execute("SELECT COUNT(*) FROM messages").fetchone()[0]
            r = self._conn.execute("SELECT COUNT(*) FROM reminders WHERE done=0").fetchone()[0]
        return {"facts": f, "sessions": s, "messages": m, "pending_reminders": r, "embeddings": self._embed_ok}
