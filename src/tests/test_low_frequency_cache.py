from __future__ import annotations

import random
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from face_demo.low_frequency_cache import LowFrequencyCache  # noqa: E402


class LowFrequencyCacheTests(unittest.TestCase):
    def test_first_request_misses_and_second_can_admit_a_recurring_identity(self) -> None:
        cache = LowFrequencyCache(capacity=2, window=10, min_count=2)
        first = cache.observe("A", "feature-A")
        self.assertFalse(first.hit)
        self.assertEqual((first.admitted, first.evicted), ((), ()))
        self.assertEqual(len(cache), 0)

        second = cache.observe("A", "feature-A")
        self.assertFalse(second.hit)
        self.assertEqual(second.admitted, ("A",))
        self.assertEqual(cache.get("A"), "feature-A")

        third = cache.observe("A", "unused-on-hit")
        self.assertTrue(third.hit)
        self.assertEqual(cache.get("A"), "feature-A")
        self.assertEqual(len(cache), 1)

    def test_rare_recurring_identity_replaces_a_more_frequent_one(self) -> None:
        cache = LowFrequencyCache(capacity=1, window=8, min_count=2)
        for _ in range(4):
            cache.observe("frequent", "feature-frequent")
        self.assertEqual(len(cache), 1)
        self.assertTrue(cache.contains("frequent"))

        cache.observe("rare", "feature-rare")
        swap = cache.observe("rare", "feature-rare")
        self.assertFalse(swap.hit)
        self.assertEqual(swap.admitted, ("rare",))
        self.assertEqual(swap.evicted, ("frequent",))
        self.assertTrue(cache.contains("rare"))
        self.assertFalse(cache.contains("frequent"))
        self.assertTrue(cache.observe("rare", "feature-rare").hit)

    def test_equal_counts_prefer_the_recent_identity(self) -> None:
        cache = LowFrequencyCache(capacity=1, window=12, min_count=2)
        cache.observe("old", "feature-old")
        cache.observe("old", "feature-old")
        result = cache.observe("new", "feature-new")
        self.assertEqual(result.admitted, ())
        result = cache.observe("new", "feature-new")
        self.assertEqual(result.admitted, ("new",))
        self.assertEqual(result.evicted, ("old",))
        self.assertTrue(cache.contains("new"))

    def test_one_off_visitor_is_not_cached_and_expired_history_leaves_cache(self) -> None:
        cache = LowFrequencyCache(capacity=1, window=4, min_count=2)
        cache.observe("one-off", "feature-one-off")
        self.assertFalse(cache.contains("one-off"))

        cache.observe("A", "feature-A")
        cache.observe("A", "feature-A")
        cache.observe("B", "feature-B")
        cache.observe("C", "feature-C")
        self.assertTrue(cache.contains("A"))
        cache.observe("D", "feature-D")
        self.assertFalse(cache.contains("A"))
        self.assertEqual(len(cache), 0)
        result = cache.observe("D", "feature-D")
        self.assertEqual(result.admitted, ("D",))

    def test_invalidation_removes_feature_and_history_then_new_feature_is_used(self) -> None:
        cache = LowFrequencyCache(capacity=1, window=8, min_count=2)
        cache.observe("A", "old-feature")
        cache.observe("A", "old-feature")
        self.assertTrue(cache.invalidate("A"))
        self.assertFalse(cache.invalidate("A"))
        self.assertFalse(cache.contains("A"))
        cache.observe("A", "new-feature")
        self.assertFalse(cache.contains("A"))
        cache.observe("A", "new-feature")
        self.assertTrue(cache.contains("A"))
        self.assertEqual(cache.get("A"), "new-feature")

    def test_capacity_and_pre_update_hits_hold_across_a_long_sequence(self) -> None:
        trace = random.Random(20261218)
        keys = ["id_%02d" % i for i in range(48)]
        events = [trace.choices(keys, weights=[max(1, 48 - i) for i in range(48)])[0]
                  for _ in range(1200)]

        def replay():
            cache = LowFrequencyCache(capacity=5, window=64, min_count=2)
            history = []
            out = []
            for key in events:
                was_cached = cache.contains(key)
                evicted_before = {k for k in keys if cache.contains(k) and k not in {key}}
                event = cache.observe(key, "feature-" + key)
                out.append(event)
                self.assertEqual(event.hit, was_cached)
                self.assertLessEqual(len(cache), 5)
                for old in event.evicted:
                    self.assertIn(old, evicted_before | ({key} if was_cached else set()))
                    self.assertFalse(cache.contains(old))
                for admitted in event.admitted:
                    self.assertTrue(cache.contains(admitted))
                for present in [k for k in keys if cache.contains(k)]:
                    self.assertEqual(cache.get(present), "feature-" + present)
                history.append(key)
                if len(history) > 64:
                    history.pop(0)
                if cache.contains(key):
                    self.assertGreaterEqual(history.count(key), 2)
            return out, [key for key in keys if cache.contains(key)]

        first_events, first_keys = replay()
        second_events, second_keys = replay()
        self.assertEqual(first_events, second_events)
        self.assertEqual(first_keys, second_keys)
        self.assertTrue(any(event.admitted for event in first_events))
        self.assertTrue(any(event.evicted for event in first_events))

    def test_invalid_parameters_are_rejected(self) -> None:
        for values in [(0, 10, 2), (1, 0, 2), (1, 10, 0)]:
            with self.assertRaises(ValueError):
                LowFrequencyCache(*values)


if __name__ == "__main__":
    unittest.main()
