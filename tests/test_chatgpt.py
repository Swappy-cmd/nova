"""ChatGPT bridge: the decisions (pairing, done, login state, text cleaning) on data recorded from the
real page on 24 Sep, plus the page-reading JavaScript run against a saved copy of that page in
headless Chromium. No network, no account. Run: python3 -m unittest -q tests.test_chatgpt

These do NOT prove the live bridge works - `ai chatgpt check` does that against the real page.
They catch regressions in the logic between live checks."""
import json
import os
import sys
import unittest
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from companion.chatgpt import (_JS_MESSAGES, _JS_PAGE, _JS_WHERE, clean_text, login_state,  # noqa: E402
                               pair_turns, reply_settled)

FIX = Path(__file__).parent / "fixtures"


def fixture(name):
    return json.loads((FIX / name).read_text())


class Pairing(unittest.TestCase):
    def test_each_reply_belongs_to_the_prompt_before_it(self):
        msgs = [{"role": "user", "id": "u1", "text": "You said:\nfirst"},
                {"role": "assistant", "id": "a1", "text": "ChatGPT said:\none", "complete": True},
                {"role": "user", "id": "u2", "text": "second"},
                {"role": "assistant", "id": "a2", "text": "two", "complete": True}]
        t = pair_turns(msgs)
        self.assertEqual([(x["prompt_id"], x["reply_id"]) for x in t], [("u1", "a1"), ("u2", "a2")])
        self.assertEqual(t[0]["prompt"], "first")
        self.assertEqual(t[0]["reply"], "one")

    def test_prompt_waiting_for_its_reply(self):
        t = pair_turns([{"role": "user", "id": "u1", "text": "q"}])
        self.assertEqual(t[0]["reply_id"], "")
        self.assertFalse(t[0]["done"])

    def test_streaming_reply_is_not_done_even_with_complete_marker(self):
        t = pair_turns([{"role": "user", "id": "u", "text": "q"},
                        {"role": "assistant", "id": "a", "text": "x", "streaming": True, "complete": True}])
        self.assertFalse(t[0]["done"])

    def test_two_replies_in_a_row_do_not_share_a_prompt(self):
        t = pair_turns([{"role": "user", "id": "u", "text": "q"},
                        {"role": "assistant", "id": "a1", "text": "x"}, {"role": "assistant", "id": "a2", "text": "y"}])
        self.assertEqual(len(t), 2)
        self.assertEqual(t[1]["prompt_id"], "")

    def test_recorded_page_pairs_every_marker(self):
        msgs = fixture("chatgpt-messages-2026-09-24.json")["messages"]
        turns = pair_turns(msgs)
        self.assertEqual(len(turns), 3)
        for t in turns:
            marker = t["prompt"].split("line ", 1)[1].split(",", 1)[0]       # "Reply with the line K..A, ..."
            self.assertTrue(t["reply"].startswith(marker), (marker, t["reply"][:30]))
            self.assertTrue(t["reply"].rstrip().endswith("END-" + marker))
            self.assertTrue(t["done"])


class CleanText(unittest.TestCase):
    def test_strips_screen_reader_labels(self):
        self.assertEqual(clean_text("ChatGPT said:\n\nhello\n\nResponse copied"), "hello")
        self.assertEqual(clean_text("You said:\nhi"), "hi")
        self.assertEqual(clean_text("plain"), "plain")


class Done(unittest.TestCase):
    def test_recorded_lifecycle_is_not_done_until_text_stops_growing(self):
        # Recorded live: the complete marker appeared at 1189 chars, the text grew to 1291 after it.
        s = fixture("chatgpt-lifecycle-2026-09-24.json")
        first_complete = next(i for i, x in enumerate(s) if x["complete"])
        self.assertLess(s[first_complete]["len"], s[-1]["len"], "fixture should show growth after the marker")
        for i in range(len(s)):
            if reply_settled(s[:i + 1], 1.5):
                self.assertEqual(s[i]["len"], s[-1]["len"], f"called done at {s[i]['len']} chars, final {s[-1]['len']}")

    def test_stop_button_or_streaming_is_never_done(self):
        base = {"t": 0, "stop": False, "streaming": False, "complete": True, "copy": True, "len": 10}
        for key in ("stop", "streaming"):
            samples = [{**base, "t": t, key: True} for t in range(10)]
            self.assertFalse(reply_settled(samples, 1.5))

    def test_needs_stable_time(self):
        base = {"stop": False, "streaming": False, "complete": True, "copy": True, "len": 10}
        self.assertFalse(reply_settled([{**base, "t": 0.0}, {**base, "t": 1.0}], 1.5))
        self.assertTrue(reply_settled([{**base, "t": 0.0}, {**base, "t": 2.0}], 1.5))

    def test_old_layout_without_marker_uses_copy_button(self):
        base = {"stop": False, "streaming": False, "complete": False, "copy": True, "len": 10}
        self.assertTrue(reply_settled([{**base, "t": 0.0}, {**base, "t": 2.0}], 1.5))
        self.assertFalse(reply_settled([{**base, "t": 0.0, "copy": False}, {**base, "t": 2.0, "copy": False}], 1.5))


class Login(unittest.TestCase):
    def test_recorded_states(self):
        f = fixture("chatgpt-login-states-2026-09-24.json")
        self.assertEqual(login_state(f["logged_out"]), "logged_out")
        self.assertEqual(login_state(f["login_dialog"]), "login_dialog")

    def test_logged_in(self):
        self.assertEqual(login_state({"host": "chatgpt.com", "composer": True, "buttons": ["New chat", "Share"]}),
                         "logged_in")

    def test_conversation_words_are_never_a_login_step(self):
        page = {"host": "chatgpt.com", "composer": True, "buttons": ["New chat"],
                "body": "please enter the verification code. choose an account. verify you are human"}
        self.assertEqual(login_state(page), "logged_in")

    def test_auth_pages(self):
        auth = {"host": "auth.openai.com", "buttons": ["Continue"], "body": ""}
        self.assertEqual(login_state({**auth, "inputs": [{"type": "email", "name": "email"}]}), "email")
        self.assertEqual(login_state({**auth, "inputs": [{"type": "password", "name": "password"}]}), "password")
        self.assertEqual(login_state({**auth, "inputs": [{"type": "text", "name": "code", "ac": "one-time-code"}]}), "code")
        self.assertEqual(login_state({**auth, "inputs": [], "frames": ["https://challenges.cloudflare.com/x"]}), "captcha")
        g = {"host": "accounts.google.com", "buttons": [], "inputs": []}
        self.assertEqual(login_state({**g, "accounts": ["a@gmail.com"], "body": "Choose an account"}), "choose_account")
        self.assertEqual(login_state({**g, "body": "This browser or app may not be secure"}), "google_blocked")


class NavigationRetry(unittest.TestCase):
    def test_read_survives_the_page_changing_address(self):
        from companion.chatgpt import ChatGPT
        calls = {"n": 0}

        class FakePage:
            def evaluate(self, js, arg=None):
                calls["n"] += 1
                if calls["n"] < 3:
                    raise RuntimeError("Page.evaluate: Execution context was destroyed, most likely because of a navigation")
                return {"ok": True}

            def wait_for_load_state(self, *a, **k):
                pass

        g = object.__new__(ChatGPT)
        g._page = FakePage()
        import companion.chatgpt as cg
        real_sleep = cg.time.sleep
        cg.time.sleep = lambda s: None
        try:
            self.assertEqual(g._eval("x"), {"ok": True})
        finally:
            cg.time.sleep = real_sleep
        self.assertEqual(calls["n"], 3)

    def test_other_errors_are_not_swallowed(self):
        from companion.chatgpt import ChatGPT

        class FakePage:
            def evaluate(self, js, arg=None):
                raise ValueError("SyntaxError in script")

        g = object.__new__(ChatGPT)
        g._page = FakePage()
        with self.assertRaises(ValueError):
            g._eval("x")


class PageScripts(unittest.TestCase):
    """The page-reading JavaScript against the saved real page, in headless Chromium."""

    @classmethod
    def setUpClass(cls):
        try:
            from playwright.sync_api import sync_playwright
            cls.pw = sync_playwright().start()
            cls.browser = cls.pw.chromium.launch(headless=True)
        except Exception as exc:                        # no browser binary: skip, don't fail
            raise unittest.SkipTest(f"headless Chromium unavailable: {exc}")
        cls.page = cls.browser.new_page(viewport={"width": 1590, "height": 765})
        cls.page.set_content((FIX / "chatgpt-conversation-2026-09-24.html").read_text())

    @classmethod
    def tearDownClass(cls):
        cls.browser.close(); cls.pw.stop()

    def test_messages_and_pairing_from_the_saved_page(self):
        raw = self.page.evaluate(_JS_MESSAGES)
        roles = [m["role"] for m in raw["messages"]]
        self.assertEqual(roles, ["user", "assistant"] * 3)
        self.assertTrue(all(m["id"] for m in raw["messages"]))
        self.assertTrue(all(m["copy"] for m in raw["messages"] if m["role"] == "assistant"))
        self.assertFalse(raw["stop"])
        turns = pair_turns(raw["messages"])
        self.assertEqual(len(turns), 3)
        self.assertTrue(all(t["done"] for t in turns))

    def test_page_snapshot_reads_as_logged_out(self):
        snap = self.page.evaluate(_JS_PAGE)
        # the host of a set_content page is empty; classify as if it were chatgpt.com
        self.assertEqual(login_state({**snap, "host": "chatgpt.com"}), "logged_out")

    def test_where_measures_a_real_message(self):
        mid = self.page.evaluate(_JS_MESSAGES)["messages"][1]["id"]
        w = self.page.evaluate(_JS_WHERE, [mid, "end"])
        self.assertNotIn("error", w)
        for k in ("st", "max", "top", "bottom", "view_top", "view_bottom", "delta", "on_screen", "fully"):
            self.assertIn(k, w)
        self.assertEqual(self.page.evaluate(_JS_WHERE, ["no-such-id", "end"]).get("error"), "message not on the page")


if __name__ == "__main__":
    unittest.main()
