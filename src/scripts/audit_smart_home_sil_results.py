"""Independently recount the saved smart-home SIL traces against the prereg."""

from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "smart_home_sil_20261219"
PREREG = ROOT / "docs" / "02_软件与算法" / "prereg_smart_home_sil_20261219.md"
PREREG_SHA256 = "9c1eaa59c93a37e9845476b2da5a6cdd15fe59cb00420f0e4098c93db026ab2c"
BASE_SEED = 2026121900


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    results = json.loads((OUT / "results.json").read_text(encoding="utf-8"))
    recognizer = json.loads((OUT / "recognizer" / "recognizer.json").read_text(encoding="utf-8"))
    scenarios = json.loads((OUT / "scenarios.json").read_text(encoding="utf-8"))
    trials = json.loads((OUT / "random_trials.json").read_text(encoding="utf-8"))
    checks: list[tuple[str, bool]] = []

    def check(name: str, condition: bool) -> None:
        checks.append((name, bool(condition)))

    check("prereg hash matches frozen record and evaluator record",
          sha256_file(PREREG) == PREREG_SHA256 == results["prereg_sha256"])
    expected_names = {
        "S1_authorized_arrival", "S2_abstain_visitor", "S3_identified_not_allowlisted",
        "S4_forced_entry_alarm", "S5_duplicate_event_and_delivery", "S6_ack_loss_retry",
        "S7_expired_unlock_rejected", "S8_controller_restart_dedup",
    }
    check("exactly the eight frozen scenarios are present and pass",
          set(scenarios) == expected_names and all(row["passed"] for row in scenarios.values()))
    check("scenario summary 8/8 and 54/54 matches raw check records",
          results["curated"]["total"] == len(scenarios) == 8
          and results["curated"]["passed"] == 8
          and results["curated"]["checks_total"] == sum(len(row["checks"]) for row in scenarios.values()) == 54
          and results["curated"]["checks_passed"] == sum(sum(row["checks"].values()) for row in scenarios.values()) == 54)
    check("real recognizer precondition matches the frozen identified/abstain outcomes",
          recognizer["precondition_passed"] is True
          and all(row["passed"] for row in recognizer["decision_preconditions"])
          and [row["observed"] for row in recognizer["decision_preconditions"]]
          == [["identified", "Barack Obama", "reliable_first_frame"],
              ["identified", "Barack Obama", "reliable_first_frame"],
              ["abstain", None, "below_reliability_gate"]])

    def obs(name: str) -> dict:
        return scenarios[name]["observed"]

    check("S1 opens exactly once, lights once, then auto-relocks",
          obs("S1_authorized_arrival")["policy_outcomes"] == {"authorized": 1}
          and obs("S1_authorized_arrival")["counts"]["unlock_commands"] == 1
          and obs("S1_authorized_arrival")["counts"]["light_commands"] == 1
          and obs("S1_authorized_arrival")["counts"]["unlock_actuations"] == 1
          and obs("S1_authorized_arrival")["counts"]["light_actuations"] == 1
          and obs("S1_authorized_arrival")["devices"]["door_lock"]["state"] == "locked"
          and obs("S1_authorized_arrival")["devices"]["entry_light"]["state"] == "on"
          and obs("S1_authorized_arrival")["armed"] is False)
    for name, outcome in (("S2_abstain_visitor", "deferred_abstain"),
                          ("S3_identified_not_allowlisted", "denied_not_allowlisted")):
        o = obs(name)
        check(f"{name}: zero commands/actuations and still armed",
              o["policy_outcomes"] == {outcome: 1} and o["counts"]["commands_emitted"] == 0
              and o["counts"]["unlock_actuations"] == o["counts"]["light_actuations"]
              == o["counts"]["siren_actuations"] == 0 and o["armed"] is True)
    check("S4 armed door contact alarms once without unlocking or lighting",
          obs("S4_forced_entry_alarm")["policy_outcomes"] == {"forced_entry_alarm": 1}
          and obs("S4_forced_entry_alarm")["counts"]["siren_commands"] == 1
          and obs("S4_forced_entry_alarm")["counts"]["siren_actuations"] == 1
          and obs("S4_forced_entry_alarm")["counts"]["unlock_actuations"] == 0
          and obs("S4_forced_entry_alarm")["devices"]["siren"]["state"] == "on")
    check("S5 ignores duplicate event, suppresses duplicate delivery, opens once",
          obs("S5_duplicate_event_and_delivery")["policy_outcomes"]
          == {"authorized": 1, "duplicate_event_ignored": 1}
          and obs("S5_duplicate_event_and_delivery")["counts"]["duplicate_deliveries_suppressed"] == 1
          and obs("S5_duplicate_event_and_delivery")["counts"]["unlock_actuations"] == 1)
    check("S6 drops one ACK, retries same command once, and does not double-actuate",
          obs("S6_ack_loss_retry")["counts"]["ack_drops"] == 1
          and obs("S6_ack_loss_retry")["counts"]["retries"] == 1
          and obs("S6_ack_loss_retry")["counts"]["duplicate_deliveries_suppressed"] == 1
          and obs("S6_ack_loss_retry")["counts"]["unlock_actuations"] == 1)
    s7 = obs("S7_expired_unlock_rejected")
    s7_unlock = next(row for row in s7["commands"] if row["target"] == "door_lock")
    check("S7 rejects the expired unlock and fails closed",
          s7_unlock["final_status"] == "rejected_expired" and s7["counts"]["expired_rejections"] == 1
          and s7["counts"]["unlock_actuations"] == 0 and s7["devices"]["door_lock"]["state"] == "locked")
    s8 = obs("S8_controller_restart_dedup")
    check("S8 restart keeps dedup and disarmed state without new commands or siren",
          s8["counts"]["controller_restarts"] == 1
          and s8["policy_outcomes"] == {"authorized": 1, "duplicate_event_ignored": 1,
                                        "door_opened_disarmed_no_action": 1}
          and s8["counts"]["unlock_commands"] == 1 and s8["counts"]["unlock_actuations"] == 1
          and s8["counts"]["siren_commands"] == 0 and s8["counts"]["siren_actuations"] == 0
          and s8["armed"] is False)

    recomputed_behaviour = Counter()
    for row in scenarios.values():
        counts = row["observed"]["counts"]
        for key in ("commands_emitted", "ack_drops", "retries", "duplicate_deliveries_suppressed",
                    "expired_rejections", "unlock_actuations", "siren_actuations", "controller_restarts"):
            recomputed_behaviour[key] += counts[key]
    check("curated behaviour totals match the raw scenario records",
          dict(sorted(recomputed_behaviour.items())) == results["curated_behaviour_totals"])

    check("256 randomized trials are present in seed order with alternating allowlists",
          len(trials) == 256 and [row["trial"] for row in trials] == list(range(256))
          and [row["seed"] for row in trials] == [BASE_SEED + i for i in range(256)]
          and all(row["allowlist"] == (["Barack Obama"] if i % 2 == 0 else ["Joe Biden"])
                  for i, row in enumerate(trials)))
    shape_ok = True
    for i, row in enumerate(trials):
        events = row["events"]
        if len(events) != 24 or [e["time"] for e in events] != [12 * j for j in range(24)]:
            shape_ok = False
        if len({e["event_id"] for e in events}) != 24:
            shape_ok = False
        payloads = Counter((e["kind"], e.get("image")) for e in events)
        if payloads != Counter({("decision", "obama2.jpg"): 10, ("decision", "obama-240p.jpg"): 4,
                                ("decision", "alex-lacamoire.png"): 4, ("door_opened", None): 6}):
            shape_ok = False
        if any(e["kind"] == "decision" and e["state"] not in ("identified", "abstain") for e in events):
            shape_ok = False
        if any(e["time"] < 0 for e in events):
            shape_ok = False
    check("every randomized trial has the frozen 24-event composition and unique ids", shape_ok)

    aggregate = Counter()
    issues: list[str] = []
    for trial in trials:
        i = trial["trial"]
        allow = set(trial["allowlist"])
        events = trial["events"]
        by_id = {e["event_id"]: e for e in events}
        observed = trial["observed"]
        counts = observed["counts"]
        recs = {row["command_id"]: row for row in observed["commands"]}
        allowed_ids = {e["event_id"] for e in events if e["kind"] == "decision"
                       and e["state"] == "identified" and e["identity"] in allow}
        sensors = [e for e in events if e["kind"] == "door_opened"]
        first_auth = min((by_id[event_id]["time"] for event_id in allowed_ids), default=None)
        alarm_ids = {e["event_id"] for e in sensors if first_auth is None or e["time"] < first_auth}

        if len(recs) != len(observed["commands"]):
            issues.append(f"trial {i}: duplicate command ids")
        if any(not row["terminal"] for row in observed["commands"]):
            issues.append(f"trial {i}: unfinished command")
        unlock_cmd = Counter(row["event_id"] for row in observed["commands"]
                             if row["target"] == "door_lock" and row["value"] == "unlocked")
        light_cmd = Counter(row["event_id"] for row in observed["commands"] if row["target"] == "entry_light")
        siren_cmd = Counter(row["event_id"] for row in observed["commands"] if row["target"] == "siren")
        for e in events:
            expected_cmd = int(e["event_id"] in allowed_ids)
            if unlock_cmd[e["event_id"]] != expected_cmd or light_cmd[e["event_id"]] != expected_cmd:
                issues.append(f"trial {i} event {e['event_id']}: command count")
            expected_alarm = int(e["event_id"] in alarm_ids)
            if siren_cmd[e["event_id"]] != expected_alarm:
                issues.append(f"trial {i} event {e['event_id']}: siren command count")
        if set(siren_cmd) - {e["event_id"] for e in sensors}:
            issues.append(f"trial {i}: siren from non-sensor")
        if any(row["target"] not in ("door_lock", "entry_light", "siren") for row in observed["commands"]):
            issues.append(f"trial {i}: unknown command target")

        actual_by_event = Counter()
        for act in observed["devices"]["door_lock"]["actuations"]:
            rec = recs.get(act["command_id"])
            if rec is None or rec["event_id"] not in allowed_ids:
                issues.append(f"trial {i}: unauthorized unlock actuation")
                continue
            if act["from"] != "locked" or act["to"] != "unlocked" or act["time"] > rec["expires_at"]:
                issues.append(f"trial {i}: invalid or expired lock actuation")
            actual_by_event[rec["event_id"]] += 1
        for event_id in allowed_ids:
            expected_apply = int(trial["faults"]["delivery_delay"].get(f"{event_id}:unlock", 0) < 3)
            rec = recs.get(f"{event_id}:unlock")
            if rec is None:
                issues.append(f"trial {i}: missing authorized command")
                continue
            if actual_by_event[event_id] != expected_apply or rec["applied_deliveries"] != expected_apply:
                issues.append(f"trial {i}: authorized actuation mismatch")
            if expected_apply and not (rec["terminal"] and rec["acknowledged"]):
                issues.append(f"trial {i}: authorized command unacknowledged")
            if not expected_apply and rec["expired_rejections"] < 1:
                issues.append(f"trial {i}: expired command not rejected")
        if set(actual_by_event) - allowed_ids:
            issues.append(f"trial {i}: actuation for non-authorized event")

        recomputed_expected = {
            "authorized_events": len(allowed_ids),
            "expected_unlock_actuations": sum(
                trial["faults"]["delivery_delay"].get(f"{event_id}:unlock", 0) < 3 for event_id in allowed_ids),
            "expected_expired_commands": sum(
                trial["faults"]["delivery_delay"].get(f"{event_id}:unlock", 0) == 3 for event_id in allowed_ids),
            "expected_alarm_commands": len(alarm_ids),
            "expected_siren_actuations": int(bool(alarm_ids)),
            "expected_light_commands": len(allowed_ids),
            "expected_light_actuations": int(bool(allowed_ids)),
        }
        if recomputed_expected != trial["expected"]:
            issues.append(f"trial {i}: stored expected counts differ")
        if (counts["unlock_actuations"] != recomputed_expected["expected_unlock_actuations"]
                or counts["light_actuations"] != recomputed_expected["expected_light_actuations"]
                or counts["siren_actuations"] != recomputed_expected["expected_siren_actuations"]
                or counts["light_commands"] != recomputed_expected["expected_light_commands"]
                or counts["siren_commands"] != recomputed_expected["expected_alarm_commands"]):
            issues.append(f"trial {i}: observed totals disagree with event-level expectation")
        if trial["violations"] or not trial["passed"]:
            issues.append(f"trial {i}: evaluator recorded a violation")
        if observed["armed"] != (not bool(allowed_ids)):
            issues.append(f"trial {i}: final armed state")
        if counts["stale_rejections"] != 0:
            issues.append(f"trial {i}: unexpected stale rejection")
        if counts["retries"] != sum(row["retries"] for row in observed["commands"]):
            issues.append(f"trial {i}: retry count mismatch")
        if counts["ack_drops"] != sum(row["ack_drops"] for row in observed["commands"]):
            issues.append(f"trial {i}: ACK-drop count mismatch")
        aggregate.update(recomputed_expected)
        aggregate.update({
            "scheduled_events": len(events), "decision_events": sum(e["kind"] == "decision" for e in events),
            "sensor_events": len(sensors), "identified_events": sum(e["state"] == "identified" for e in events
                                                                  if e["kind"] == "decision"),
            "abstain_events": sum(e["state"] == "abstain" for e in events if e["kind"] == "decision"),
            "denied_identified_events": sum(e["state"] == "identified" and e["identity"] not in allow
                                            for e in events if e["kind"] == "decision"),
            "unlock_commands": sum(unlock_cmd.values()), "light_commands": sum(light_cmd.values()),
            "siren_commands": sum(siren_cmd.values()), "unlock_actuations": counts["unlock_actuations"],
            "light_actuations": counts["light_actuations"], "siren_actuations": counts["siren_actuations"],
            "expired_rejections": counts["expired_rejections"], "retries": counts["retries"],
            "ack_drops": counts["ack_drops"],
            "duplicate_deliveries_suppressed": counts["duplicate_deliveries_suppressed"],
            "stale_rejections": counts["stale_rejections"],
        })

    check("independent per-trial recount finds no invariant violations", not issues)
    summary = results["randomized"]
    numeric = {
        "scheduled_events": 6144, "decision_events": 4608, "sensor_events": 1536,
        "identified_events": 3584, "abstain_events": 1024, "authorized_events": 1792,
        "denied_identified_events": 1792, "expected_unlock_actuations": 1536,
        "expected_expired_commands": 256, "expected_alarm_commands": 828,
        "expected_siren_actuations": 171, "unlock_commands": 1792, "light_commands": 1792,
        "siren_commands": 828, "unlock_actuations": 1536, "light_actuations": 128,
        "siren_actuations": 171, "expired_rejections": 384, "retries": 356, "ack_drops": 458,
        "duplicate_deliveries_suppressed": 679, "stale_rejections": 0,
    }
    check("independent randomized totals equal the saved summary",
          all(summary[key] == value == aggregate[key] for key, value in numeric.items()))
    check("random summary reports 256/256 pass, zero violations and zero unsafe unlocks",
          summary["total"] == summary["trials"] == summary["passed_trials"] == 256
          and summary["all_passed"] is True and summary["violations"] == 0
          and summary["violation_counts"] == {} and summary["zero_unsafe_unlocks"] is True)
    check("primary gate requires both preregistered gates and is recorded true",
          results["primary_gate_passed"] is True and results["curated"]["all_passed"] is True
          and results["randomized"]["all_passed"] is True)
    check("all expected 256 expires-window failures are rejected rather than applied",
          aggregate["expected_expired_commands"] == 256 and aggregate["unlock_actuations"] == 1536)

    report = {"all_passed": all(passed for _, passed in checks), "checks_total": len(checks),
              "checks_passed": sum(passed for _, passed in checks), "failed": [name for name, passed in checks if not passed],
              "independent_issue_count": len(issues), "independent_issues_sample": issues[:10]}
    (OUT / "audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("all_passed", "checks_total", "checks_passed",
                                                   "independent_issue_count")}, ensure_ascii=False))
    if not report["all_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
