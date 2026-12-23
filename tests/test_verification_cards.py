import json
import unittest

from agent.activity import ACTIVITY_EVENT_PREFIX, format_activity_event
from agent.tool_loop import _edit_diff


def parse_event(raw):
    if not raw.startswith(ACTIVITY_EVENT_PREFIX):
        raise AssertionError("event is missing the activity prefix")
    return json.loads(raw[len(ACTIVITY_EVENT_PREFIX):])


class ActivityEventEvidenceTests(unittest.TestCase):
    def test_event_carries_evidence_and_diff_when_provided(self):
        payload = parse_event(format_activity_event(
            "edit_file", "completed", "c1", {"path": "a.py"},
            verification="confirmed", evidence="✓ File confirmed", diff="- old\n+ new",
        ))
        self.assertEqual(payload["verification"], "confirmed")
        self.assertEqual(payload["evidence"], "✓ File confirmed")
        self.assertEqual(payload["diff"], "- old\n+ new")

    def test_event_omits_evidence_and_diff_when_absent(self):
        payload = parse_event(format_activity_event("read_file", "completed", "c2"))
        self.assertNotIn("evidence", payload)
        self.assertNotIn("diff", payload)


class EditDiffTests(unittest.TestCase):
    def test_builds_old_new_snippet(self):
        self.assertEqual(_edit_diff({"old": "a", "new": "b"}), "- a\n+ b")

    def test_handles_missing_or_non_dict_arguments(self):
        self.assertEqual(_edit_diff({}), "")
        self.assertEqual(_edit_diff(None), "")
        self.assertEqual(_edit_diff("not a dict"), "")


if __name__ == "__main__":
    unittest.main()
