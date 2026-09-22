"""Voice backlog and stop handling - no model, no audio.

22 Sep: every sentence said while Nova was busy was queued and answered later in order,
so it replied to minute-old requests ("why are you responding to old messages?"), and a
"stop" that arrived while it was thinking (not speaking) was queued like a normal request.
"""
import os
import sys
import threading
import time
import types
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from companion.daemon import Daemon


def _stub():
    d = object.__new__(Daemon)
    d._turn_lock = threading.Lock()
    d._voice_lock = threading.Lock()
    d._voice_pending = []
    d.hold = d.muted = d.parked = False
    d.state = "listening"
    d._confirm = None
    d.last_turn = None
    d.cfg = types.SimpleNamespace(listen_mode="always", name="Nova", hold_reply="Okay.", notify=False)
    d.videos = types.SimpleNamespace(busy=False)
    d.macros = types.SimpleNamespace(match=lambda t: None)
    d.speaker = types.SimpleNamespace(speaking=threading.Event(), say=lambda *a: None, stop=lambda: None)
    d.guard = types.SimpleNamespace(frozen=False, abort=threading.Event())
    d._gen_stop = threading.Event()
    d._ensure_loaded = lambda: None
    d._touch = lambda: None
    return d


class TestVoiceBacklog(unittest.TestCase):
    def test_sentences_said_during_a_turn_are_answered_once_together(self):
        d = _stub()
        answered = []
        d._turn = lambda text, speak=True: (answered.append(text), time.sleep(0.3), "ok")[2]
        for t in ["open the browser", "and go to chatgpt", "and then linkedin"]:
            threading.Thread(target=Daemon.on_utterance, args=(d, t, "voice")).start()
            time.sleep(0.05)
        time.sleep(1.4)
        self.assertEqual(answered, ["open the browser", "and go to chatgpt and then linkedin"],
                         "the backlog must be merged into one turn, not replayed one by one")
        self.assertEqual(d._voice_pending, [])

    def test_stop_lands_while_thinking_and_clears_the_backlog(self):
        d = _stub()
        answered = []
        d._turn = lambda text, speak=True: (answered.append(text), time.sleep(0.8), "ok")[2]
        threading.Thread(target=Daemon.on_utterance, args=(d, "read me the long file", "voice")).start()
        time.sleep(0.15)                       # thinking: not speaking, no tool running
        threading.Thread(target=Daemon.on_utterance, args=(d, "and also the other one", "voice")).start()
        time.sleep(0.05)
        self.assertEqual(Daemon.on_utterance(d, "Hey Nova, stop!", "voice"), "stopped")
        self.assertTrue(d._gen_stop.is_set())
        self.assertEqual(d._voice_pending, [], "a stop must drop what is queued behind it")
        time.sleep(1.0)
        self.assertEqual(answered, ["read me the long file"])


if __name__ == "__main__":
    unittest.main()
