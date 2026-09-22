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
    d.cfg = types.SimpleNamespace(listen_mode="always", name="Nova", hold_reply="Okay.", notify=False,
                                  terse=True)
    d.videos = types.SimpleNamespace(busy=False)
    d.macros = types.SimpleNamespace(match=lambda t: None)
    said = []
    d.speaker = types.SimpleNamespace(speaking=threading.Event(), say=said.append, stop=lambda: None)
    d.said = said
    d.guard = types.SimpleNamespace(frozen=False, abort=threading.Event())
    d._gen_stop = threading.Event()
    d._ensure_loaded = lambda: None
    d._touch = lambda: None
    return d


class TestTerseAck(unittest.TestCase):
    def test_name_on_its_own_gets_a_sound_and_never_reaches_the_model(self):
        d = _stub()
        d._turn = lambda *a, **k: self.fail("the model must not be called for a bare name")
        for text in ("Hey Nova", "Nova?", "nova"):
            d.said.clear()
            out = Daemon.on_utterance(d, text, "voice")
            self.assertIn(out, Daemon._ACKS)
            self.assertEqual(d.said, [out])

    def test_a_name_with_a_request_still_goes_to_the_model(self):
        d = _stub()
        seen = []
        d._turn = lambda text, speak=True: (seen.append(text), "ok")[1]
        Daemon.on_utterance(d, "Nova, what time is it?", "voice")
        self.assertEqual(seen, ["Nova, what time is it?"])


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


class TestArgumentCoercion(unittest.TestCase):
    """22 Sep: the model sent keys=["Ctrl","t"]; press_keys crashed with an AttributeError
    and handed the model a Python traceback, which taught it nothing."""

    def test_list_of_keys_becomes_a_combination(self):
        from companion.tools import coerce_args
        self.assertEqual(coerce_args("press_keys", {"keys": ["Ctrl", "t"]}), {"keys": "Ctrl+t"})
        self.assertEqual(coerce_args("press_keys", {"keys": ["Enter"]}), {"keys": "Enter"})

    def test_numbers_and_booleans_arrive_as_the_declared_type(self):
        from companion.tools import coerce_args
        self.assertEqual(coerce_args("scroll", {"amount": "5"}), {"amount": 5})
        self.assertEqual(coerce_args("type_text", {"text": 42}), {"text": "42"})

    def test_a_missing_folder_suggests_the_near_miss_and_names_find_files(self):
        from companion import tools
        out = tools.call(None, "list_files", {"folder": "AI/compan"})
        self.assertIn("companion", out)
        self.assertIn("find_files", out)


class TestToolsetNarrowing(unittest.TestCase):
    """The model used to get all 51 tools (~19.6 k chars) whenever the router was unsure,
    and those were the turns that sprayed 27-44 calls. Core + implied instead - but every
    rare tool must still arrive when the request clearly needs it."""

    def _offered(self, text):
        from companion import tools
        from companion.config import Config
        from companion.daemon import _CORE_TOOLS, _lexical_tools, _missing_tools
        full = tools.offered(Config.load())
        names = _CORE_TOOLS | _missing_tools(text, set()) | _lexical_tools(text, full)
        return {t["function"]["name"] for t in full if t["function"]["name"] in names}, len(full)

    def test_a_plain_request_gets_a_short_list(self):
        picked, total = self._offered("remind me at 6 to call mom")
        self.assertLess(len(picked), 20, "a simple request must not carry the whole toolset")
        self.assertLess(len(picked), total)
        self.assertIn("set_reminder", picked)

    def test_rare_tools_still_arrive_when_the_request_implies_them(self):
        for text, need in [("can you look at the camera", "look_at_camera"),
                           ("scan the room please", "camera_control"),
                           ("work with chatgpt on my notes", "start_partner_loop"),
                           ("switch to the smarter model", "set_model"),
                           ("make a study video from my physics notes", "make_study_video"),
                           ("run the command uname -a", "run_command"),
                           ("delete the file test.md", "delete_file")]:
            picked, _ = self._offered(text)
            self.assertIn(need, picked, f"{need} unreachable for {text!r}")


class TestReplyDedupe(unittest.TestCase):
    def test_sentences_run_together_without_a_space_are_still_deduped(self):
        from companion.daemon import _dedupe_sentences as d
        self.assertEqual(d("Brave is open.Brave is open."), "Brave is open.")
        self.assertEqual(d("Okay, let me look. Okay, let me look. Then I click."),
                         "Okay, let me look. Then I click.")

    def test_ordinary_replies_are_untouched(self):
        from companion.daemon import _dedupe_sentences as d
        for text in ("Found it in AI/MORNING-REPORT.md.",
                     "I opened Brave. Do you want chatgpt.com or something else?"):
            self.assertEqual(d(text), text)
