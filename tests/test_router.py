"""Unit tests for the tool router's Nova-side logic: snapshot, strict parsing,
fallbacks. No model is loaded here (run: python3 -m unittest -q tests.test_router)."""
import json
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from companion.router import Decision, NONE, SEVERAL, Router, build_snapshot, parse_decision  # noqa: E402

TOOLS = ["read_file", "write_file", "run_command", "web_search", "set_reminder"]


class Snapshot(unittest.TestCase):
    def test_contains_required_fields_and_nothing_else(self):
        snap = build_snapshot("fix average()", ["~/Documents/partner-demo/mathlib.py"], TOOLS, False)
        self.assertEqual(set(snap), {"goal", "active_files", "available_tools", "pending_approval"})
        self.assertEqual(snap["available_tools"], TOOLS)
        self.assertIs(snap["pending_approval"], False)
        json.dumps(snap)                                  # serialisable, deterministic

    def test_is_compact_and_history_free(self):
        snap = build_snapshot("g" * 500, [f"/very/long/path/{i}" * 20 for i in range(20)], TOOLS, True)
        self.assertLessEqual(len(snap["goal"]), 160)
        self.assertLessEqual(len(snap["active_files"]), 8)
        self.assertTrue(all(len(f) <= 120 for f in snap["active_files"]))
        self.assertNotIn("history", snap); self.assertNotIn("messages", snap)


class Parsing(unittest.TestCase):
    def test_valid(self):
        d = parse_decision('{"tool": "run_command", "confidence": 0.92}', TOOLS)
        self.assertTrue(d.ok); self.assertEqual(d.tool, "run_command"); self.assertAlmostEqual(d.confidence, 0.92)

    def test_valid_with_surrounding_noise(self):
        d = parse_decision('```json\n{"tool":"web_search","confidence":1}\n```', TOOLS)
        self.assertTrue(d.ok); self.assertEqual(d.tool, "web_search"); self.assertEqual(d.confidence, 1.0)

    def test_none_and_several_are_allowed(self):
        self.assertEqual(parse_decision('{"tool":"none","confidence":0.9}', TOOLS).tool, NONE)
        self.assertEqual(parse_decision('{"tool":"several","confidence":0.8}', TOOLS).tool, SEVERAL)

    def test_malformed_json(self):
        d = parse_decision('{"tool": "read_file", "confidence": 0.9', TOOLS)
        self.assertFalse(d.ok); self.assertIn("malformed", d.error)

    def test_no_json_at_all(self):
        d = parse_decision("I think you should read the file.", TOOLS)
        self.assertFalse(d.ok); self.assertIn("no JSON", d.error)

    def test_unknown_tool(self):
        d = parse_decision('{"tool": "delete_everything", "confidence": 0.99}', TOOLS)
        self.assertFalse(d.ok); self.assertIn("unknown tool", d.error)

    def test_missing_fields(self):
        self.assertFalse(parse_decision('{"confidence": 0.9}', TOOLS).ok)
        self.assertFalse(parse_decision('{"tool": "read_file"}', TOOLS).ok)
        self.assertFalse(parse_decision('{"tool": 5, "confidence": 0.9}', TOOLS).ok)

    def test_invalid_confidence(self):
        for bad in ('"high"', "1.5", "-0.1", "true", "NaN"):
            d = parse_decision('{"tool": "read_file", "confidence": %s}' % bad, TOOLS)
            self.assertFalse(d.ok, bad)

    def test_not_an_object(self):
        self.assertFalse(parse_decision('[{"tool": "read_file", "confidence": 0.9}]', TOOLS).ok)


class Fallbacks(unittest.TestCase):
    """The daemon offers the FULL toolset whenever the decision is not ok - so
    a bad router can never remove a tool the reasoning model needs, and it can
    never add one: only names from available_tools are accepted."""

    def _offered(self, d: Decision, full):
        if not d.ok or d.error:
            return full
        if d.tool == NONE:
            return []
        if d.tool == SEVERAL:
            return full
        return [t for t in full if t == d.tool]

    def test_low_confidence_falls_back_to_full(self):
        r = Router("http://127.0.0.1:1", "x", min_confidence=0.6)
        d = parse_decision('{"tool": "run_command", "confidence": 0.3}', TOOLS)
        if d.ok and d.confidence < r.min_confidence:
            d.error = "low confidence"
        self.assertEqual(self._offered(d, TOOLS), TOOLS)

    def test_confident_single_tool_narrows(self):
        d = parse_decision('{"tool": "set_reminder", "confidence": 0.95}', TOOLS)
        self.assertEqual(self._offered(d, TOOLS), ["set_reminder"])

    def test_none_means_no_tools(self):
        d = parse_decision('{"tool": "none", "confidence": 0.9}', TOOLS)
        self.assertEqual(self._offered(d, TOOLS), [])

    def test_router_cannot_grant_a_tool_that_is_not_offered(self):
        # pending approval / disabled abilities shrink available_tools BEFORE the router sees them
        limited = ["read_file", "web_search"]
        d = parse_decision('{"tool": "run_command", "confidence": 0.99}', limited)
        self.assertFalse(d.ok)                         # unknown in this snapshot -> error -> full (limited) set
        self.assertEqual(self._offered(d, limited), limited)

    def test_inference_failure_is_a_decision_not_an_exception(self):
        r = Router("http://127.0.0.1:1", "nonexistent-model", min_confidence=0.6)   # nothing listens on port 1
        snap = build_snapshot("", [], TOOLS, False)
        d = r.route(snap, "read the file", {})
        self.assertFalse(d.ok); self.assertIn("router inference failed", d.error)


if __name__ == "__main__":
    unittest.main()
