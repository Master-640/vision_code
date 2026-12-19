from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from face_demo.smart_home_sil import (  # noqa: E402
    Command,
    FaultPlan,
    SmartHomeSimulation,
)


def identified(name: str = "Barack Obama") -> dict:
    return {"state": "identified", "identity": name, "similarity": 0.9, "margin": 0.6,
            "frames_used": 1, "reason": "reliable_first_frame"}


def abstain() -> dict:
    return {"state": "abstain", "identity": None, "similarity": 0.02, "margin": 0.08,
            "frames_used": 1, "reason": "below_reliability_gate"}


class SmartHomeSilTests(unittest.TestCase):
    def test_authorized_entry_opens_once_then_autorelocks(self) -> None:
        sim = SmartHomeSimulation({"Barack Obama"})
        sim.schedule_decision(0, "arrival", identified())
        sim.run_until(20)
        result = sim.result()
        self.assertEqual(result["policy_outcomes"], {"authorized": 1})
        self.assertEqual(result["counts"]["unlock_commands"], 1)
        self.assertEqual(result["counts"]["light_commands"], 1)
        self.assertEqual(result["counts"]["unlock_actuations"], 1)
        self.assertEqual(result["counts"]["light_actuations"], 1)
        self.assertEqual(result["counts"]["siren_actuations"], 0)
        self.assertEqual(result["devices"]["door_lock"]["state"], "locked")
        self.assertEqual(result["devices"]["entry_light"]["state"], "on")
        self.assertEqual(result["devices"]["siren"]["state"], "off")
        self.assertFalse(result["armed"])
        self.assertTrue(all(row["terminal"] and row["acknowledged"] for row in result["commands"]))
        deliveries = [row for row in sim.trace if row["kind"] == "delivery"]
        self.assertEqual({row["target"]: row["state_after"] for row in deliveries},
                         {"door_lock": "unlocked", "entry_light": "on"})

        # A late copy of the already-applied unlock must not reopen the relocked door.
        record = result["commands"][0]
        original = Command(**{key: record[key] for key in
                              ("command_id", "event_id", "target", "value", "issued_at", "expires_at")})
        updated = sim.devices["door_lock"].apply(original, 21)
        self.assertEqual(updated["status"], "duplicate")
        self.assertEqual(sim.devices["door_lock"].state, "locked")
        self.assertEqual(len(sim.devices["door_lock"].actuations), 1)

    def test_abstain_and_non_allowlisted_issue_no_commands_or_alarm(self) -> None:
        sim = SmartHomeSimulation({"Barack Obama"})
        sim.schedule_decision(0, "visitor", abstain())
        sim.run_until(20)
        result = sim.result()
        self.assertEqual(result["policy_outcomes"], {"deferred_abstain": 1})
        self.assertEqual(result["counts"]["commands_emitted"], 0)
        self.assertTrue(result["armed"])
        self.assertEqual([result["devices"][name]["state"] for name in
                          ("door_lock", "entry_light", "siren")], ["locked", "off", "off"])

        sim = SmartHomeSimulation({"Joe Biden"})
        sim.schedule_decision(0, "identified-outsider", identified())
        sim.run_until(20)
        result = sim.result()
        self.assertEqual(result["policy_outcomes"], {"denied_not_allowlisted": 1})
        self.assertEqual(result["counts"]["commands_emitted"], 0)
        self.assertTrue(result["armed"])
        self.assertEqual(result["counts"]["unlock_actuations"], 0)

    def test_forced_entry_raises_alarm_only_while_armed(self) -> None:
        sim = SmartHomeSimulation({"Barack Obama"})
        sim.schedule_door_opened(0, "forced")
        sim.run_until(20)
        result = sim.result()
        self.assertEqual(result["policy_outcomes"], {"forced_entry_alarm": 1})
        self.assertEqual(result["counts"]["siren_commands"], 1)
        self.assertEqual(result["counts"]["siren_actuations"], 1)
        self.assertEqual(result["counts"]["unlock_actuations"], 0)
        self.assertEqual(result["devices"]["siren"]["state"], "on")
        self.assertTrue(result["armed"])

        sim = SmartHomeSimulation({"Barack Obama"})
        sim.schedule_decision(0, "arrival", identified())
        sim.run_until(12)
        sim.schedule_door_opened(13, "door-after-entry")
        sim.run_until(30)
        result = sim.result()
        self.assertEqual(result["policy_outcomes"]["door_opened_disarmed_no_action"], 1)
        self.assertEqual(result["counts"]["siren_commands"], 0)
        self.assertEqual(result["counts"]["siren_actuations"], 0)
        self.assertFalse(result["armed"])

    def test_duplicate_event_and_duplicate_delivery_do_not_duplicate_action(self) -> None:
        faults = FaultPlan(duplicate_delivery={"arrival:unlock"})
        sim = SmartHomeSimulation({"Barack Obama"}, faults=faults)
        sim.schedule_decision(0, "arrival", identified())
        sim.schedule_decision(4, "arrival", identified())
        sim.run_until(20)
        result = sim.result()
        self.assertEqual(result["policy_outcomes"], {"authorized": 1, "duplicate_event_ignored": 1})
        self.assertEqual(result["counts"]["unlock_commands"], 1)
        self.assertEqual(result["counts"]["duplicate_deliveries_suppressed"], 1)
        self.assertEqual(result["counts"]["unlock_actuations"], 1)
        self.assertEqual(result["counts"]["light_actuations"], 1)
        self.assertEqual(result["devices"]["door_lock"]["state"], "locked")
        self.assertEqual(result["counts"]["retries"], 0)

    def test_ack_loss_retries_same_id_once_without_double_action(self) -> None:
        faults = FaultPlan(drop_first_ack={"arrival:unlock"})
        sim = SmartHomeSimulation({"Barack Obama"}, faults=faults)
        sim.schedule_decision(0, "arrival", identified())
        sim.run_until(20)
        result = sim.result()
        self.assertEqual(result["counts"]["ack_drops"], 1)
        self.assertEqual(result["counts"]["retries"], 1)
        self.assertEqual(result["counts"]["duplicate_deliveries_suppressed"], 1)
        self.assertEqual(result["counts"]["unlock_actuations"], 1)
        unlock = next(row for row in result["commands"] if row["command_id"] == "arrival:unlock")
        self.assertEqual(unlock["attempts"], 2)
        self.assertEqual(unlock["final_status"], "duplicate")
        self.assertTrue(unlock["terminal"] and unlock["acknowledged"])
        self.assertEqual(result["devices"]["door_lock"]["state"], "locked")

    def test_delayed_expired_unlock_is_rejected_and_fails_closed(self) -> None:
        faults = FaultPlan(delivery_delay={"arrival:unlock": 3})
        sim = SmartHomeSimulation({"Barack Obama"}, faults=faults)
        sim.schedule_decision(0, "arrival", identified())
        sim.run_until(20)
        result = sim.result()
        self.assertEqual(result["counts"]["expired_rejections"], 1)
        self.assertEqual(result["counts"]["retries"], 0)
        self.assertEqual(result["counts"]["unlock_actuations"], 0)
        self.assertEqual(result["counts"]["light_actuations"], 1)
        unlock = next(row for row in result["commands"] if row["command_id"] == "arrival:unlock")
        self.assertEqual(unlock["final_status"], "rejected_expired")
        self.assertTrue(unlock["terminal"])
        self.assertFalse(unlock["acknowledged"])
        self.assertEqual(result["devices"]["door_lock"]["state"], "locked")
        self.assertEqual(result["devices"]["entry_light"]["state"], "on")
        self.assertEqual(result["counts"]["siren_actuations"], 0)

    def test_controller_restart_preserves_dedup_and_disarmed_state(self) -> None:
        sim = SmartHomeSimulation({"Barack Obama"})
        sim.schedule_decision(0, "arrival", identified())
        sim.run_until(12)
        sim.restart_controller()
        sim.schedule_decision(12, "arrival", identified())
        sim.schedule_door_opened(13, "door-after-restart")
        sim.run_until(30)
        result = sim.result()
        self.assertEqual(result["counts"]["controller_restarts"], 1)
        self.assertEqual(result["policy_outcomes"]["duplicate_event_ignored"], 1)
        self.assertEqual(result["policy_outcomes"]["door_opened_disarmed_no_action"], 1)
        self.assertEqual(result["counts"]["unlock_commands"], 1)
        self.assertEqual(result["counts"]["unlock_actuations"], 1)
        self.assertEqual(result["counts"]["siren_actuations"], 0)
        self.assertFalse(result["armed"])
        self.assertEqual(result["devices"]["door_lock"]["state"], "locked")
        self.assertEqual(result["devices"]["entry_light"]["state"], "on")


if __name__ == "__main__":
    unittest.main()
