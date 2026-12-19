"""Run the preregistered software-in-the-loop smart-home/security evaluation."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import platform
import random
import sys
import threading
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import cv2
import numpy as np
import onnxruntime

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from face_demo.config import IMAGES_DIR  # noqa: E402
from face_demo.edge_http import serve  # noqa: E402
from face_demo.engine import GlassIDEngine  # noqa: E402
from face_demo.image_io import imread  # noqa: E402
from face_demo.smart_home_sil import (  # noqa: E402
    ACK_TIMEOUT_TICKS,
    AUTO_RELOCK_TICKS,
    COMMAND_TTL_TICKS,
    FaultPlan,
    SmartHomeSimulation,
)

DEFAULT_OUT = ROOT / "outputs" / "smart_home_sil_20261219"
PREREG = ROOT / "docs" / "02_软件与算法" / "prereg_smart_home_sil_20261219.md"
PREREG_SHA256 = "9c1eaa59c93a37e9845476b2da5a6cdd15fe59cb00420f0e4098c93db026ab2c"
ALLOWED = {"Barack Obama"}
DOMAIN = {"enrolled": [("obama.jpg", "Barack Obama"), ("biden.jpg", "Joe Biden"),
                       ("lin-manuel-miranda.png", "Lin-Manuel Miranda")],
          "query": ["obama2.jpg", "obama-240p.jpg", "alex-lacamoire.png"]}
EXPECTED_DECISIONS = {
    "obama2.jpg": ("identified", "Barack Obama", "reliable_first_frame"),
    "obama-240p.jpg": ("identified", "Barack Obama", "reliable_first_frame"),
    "alex-lacamoire.png": ("abstain", None, "below_reliability_gate"),
}
RANDOM_TRIALS = 256
STEPS = 24
STEP_TICKS = 12
RANDOM_END = (STEPS - 1) * STEP_TICKS + 30
RANDOM_BASE_SEED = 2026121900


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, payload) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def call(url: str, data: bytes | None = None, content_type: str | None = None) -> tuple[int, dict, float]:
    headers = {"Content-Type": content_type} if content_type else {}
    request = Request(url, data=data, headers=headers, method="POST" if data is not None else "GET")
    start = time.perf_counter()
    try:
        with urlopen(request, timeout=60) as response:
            status, raw = int(response.status), response.read()
    except HTTPError as error:
        status, raw = int(error.code), error.read()
    return status, json.loads(raw.decode("utf-8")), round((time.perf_counter() - start) * 1000.0, 4)


def run_recognizer(out: Path) -> dict:
    """Enroll the fixed examples and query through the real loopback HTTP path."""
    recdir = out / "recognizer"
    recdir.mkdir(parents=True, exist_ok=True)
    db = recdir / "sil_demo.sqlite3"
    if db.exists():
        db.unlink()
    engine = GlassIDEngine(db)
    enrollments = []
    try:
        for image_name, label in DOMAIN["enrolled"]:
            image = imread(IMAGES_DIR / image_name)
            ok = bool(image is not None and engine.enroll_image(label, image))
            enrollments.append({"image": image_name, "label": label, "enrolled": ok})
            if not ok:
                raise RuntimeError(f"enrollment failed for {image_name}")
        server = serve(engine, port=0, quiet=True)
        base = f"http://127.0.0.1:{server.server_address[1]}"
        outcome: dict = {}
        client_error: list[BaseException] = []

        def client_calls() -> None:
            try:
                outcome["health"] = call(base + "/health")
                outcome["queries"] = []
                for image_name in DOMAIN["query"]:
                    raw = (IMAGES_DIR / image_name).read_bytes()
                    content_type = "image/png" if image_name.endswith(".png") else "image/jpeg"
                    status, body, elapsed_ms = call(base + "/identify", raw, content_type)
                    outcome["queries"].append({
                        "image": image_name, "image_sha256": hashlib.sha256(raw).hexdigest(),
                        "content_type": content_type, "http_status": status,
                        "roundtrip_ms": elapsed_ms, "body": body,
                    })
                outcome["negative"] = call(base + "/not-found")
            except BaseException as exc:
                client_error.append(exc)
            finally:
                server.shutdown()

        # Keep the SQLite-backed engine/server on the thread that created it;
        # the HTTP client runs in a worker thread, as in the saved smoke test.
        thread = threading.Thread(target=client_calls, daemon=True)
        thread.start()
        try:
            server.serve_forever(poll_interval=0.05)
        finally:
            server.server_close()
            thread.join(timeout=10)
        if client_error:
            raise client_error[0]
        health_status, health_body, health_ms = outcome["health"]
        queries = outcome["queries"]
        negative_status, negative_body, negative_ms = outcome["negative"]
    finally:
        engine.close()

    decision_rows = []
    precondition_errors = []
    if health_status != 200 or not health_body.get("ok") or health_body.get("identities") != 3:
        precondition_errors.append("health response is not HTTP 200 ok with 3 identities")
    if negative_status != 404 or negative_body.get("ok") is not False:
        precondition_errors.append("unknown route is not controlled 404")
    for row in queries:
        decision = row["body"].get("decision", {})
        observed = (decision.get("state"), decision.get("identity"), decision.get("reason"))
        expected = EXPECTED_DECISIONS[row["image"]]
        passed = row["http_status"] == 200 and row["body"].get("ok") is True and observed == expected
        decision_rows.append({"image": row["image"], "expected": list(expected), "observed": list(observed),
                              "passed": passed, "decision": decision})
        if not passed:
            precondition_errors.append(f"{row['image']}: observed {observed}, expected {expected}")
    record = {
        "kind": "real GlassID loopback HTTP recognizer feeding the SIL simulation",
        "runtime": {"platform": platform.platform(), "python": platform.python_version(),
                    "machine": platform.machine()},
        "versions": {"numpy": np.__version__, "opencv": cv2.__version__,
                     "onnxruntime": onnxruntime.__version__},
        "enrollments": enrollments,
        "health": {"http_status": health_status, "elapsed_ms": health_ms, "body": health_body},
        "queries": queries,
        "negative_route": {"http_status": negative_status, "elapsed_ms": negative_ms, "body": negative_body},
        "decision_preconditions": decision_rows,
        "precondition_passed": not precondition_errors,
        "precondition_errors": precondition_errors,
    }
    write_json(recdir / "recognizer.json", record)
    return record


def initial_checks(sim: SmartHomeSimulation) -> dict[str, bool]:
    return {
        "locked_light_off_siren_off": sim.devices["door_lock"].state == "locked"
        and sim.devices["entry_light"].state == "off" and sim.devices["siren"].state == "off",
    }


def scenario_record(sim: SmartHomeSimulation, initial_armed: bool,
                    checks: dict[str, bool]) -> dict:
    observed = sim.result()
    return {
        "initial_armed": initial_armed,
        "allowlist": sorted(sim.controller.allowlist),
        "faults": sim.faults.as_dict(),
        "checks": checks,
        "passed": all(checks.values()),
        "observed": observed,
        "evidence": sim.evidence_record(),
    }


def run_curated(decisions: dict[str, dict]) -> dict:
    pos = decisions["obama2.jpg"]
    neg = decisions["alex-lacamoire.png"]
    scenarios: dict[str, dict] = {}

    sim = SmartHomeSimulation(ALLOWED)
    sim.schedule_decision(0, "s1:arrival", pos)
    sim.run_until(20)
    c = sim.result()["counts"]
    scenarios["S1_authorized_arrival"] = scenario_record(sim, True, {
        "one authorized outcome": sim.result()["policy_outcomes"] == {"authorized": 1},
        "exactly one unlock and one light command": c["commands_emitted"] == 2 and c["unlock_commands"] == 1
        and c["light_commands"] == 1 and c["siren_commands"] == 0,
        "one unlock actuation and one light actuation": c["unlock_actuations"] == 1 and c["light_actuations"] == 1,
        "zero alarm actuation": c["siren_actuations"] == 0,
        "both commands acknowledged": all(row["terminal"] and row["acknowledged"] for row in sim.result()["commands"]),
        "final lock auto-relocked": sim.devices["door_lock"].state == "locked",
        "final light on": sim.devices["entry_light"].state == "on",
        "final siren off": sim.devices["siren"].state == "off",
        "disarmed after authorized decision": sim.controller.armed is False,
    })

    sim = SmartHomeSimulation(ALLOWED)
    sim.schedule_decision(0, "s2:visitor", neg)
    sim.run_until(20)
    c = sim.result()["counts"]
    scenarios["S2_abstain_visitor"] = scenario_record(sim, True, {
        "deferred_abstain outcome only": sim.result()["policy_outcomes"] == {"deferred_abstain": 1},
        "zero commands": c["commands_emitted"] == 0,
        "zero actuations": c["unlock_actuations"] == c["light_actuations"] == c["siren_actuations"] == 0,
        "still armed": sim.controller.armed is True,
        **initial_checks(sim),
    })

    sim = SmartHomeSimulation({"Joe Biden"})
    sim.schedule_decision(0, "s3:identified-outsider", pos)
    sim.run_until(20)
    c = sim.result()["counts"]
    scenarios["S3_identified_not_allowlisted"] = scenario_record(sim, True, {
        "denied_not_allowlisted outcome only": sim.result()["policy_outcomes"] == {"denied_not_allowlisted": 1},
        "zero commands": c["commands_emitted"] == 0,
        "zero actuations": c["unlock_actuations"] == c["light_actuations"] == c["siren_actuations"] == 0,
        "still armed": sim.controller.armed is True,
        **initial_checks(sim),
    })

    sim = SmartHomeSimulation(ALLOWED)
    sim.schedule_door_opened(0, "s4:forced-entry")
    sim.run_until(20)
    c = sim.result()["counts"]
    scenarios["S4_forced_entry_alarm"] = scenario_record(sim, True, {
        "forced_entry_alarm outcome only": sim.result()["policy_outcomes"] == {"forced_entry_alarm": 1},
        "one siren command and no unlock/light command": c["commands_emitted"] == 1 and c["siren_commands"] == 1
        and c["unlock_commands"] == 0 and c["light_commands"] == 0,
        "one alarm actuation only": c["siren_actuations"] == 1 and c["unlock_actuations"] == 0
        and c["light_actuations"] == 0,
        "siren on and lock/light unchanged": sim.devices["siren"].state == "on"
        and sim.devices["door_lock"].state == "locked" and sim.devices["entry_light"].state == "off",
        "still armed": sim.controller.armed is True,
    })

    event_id = "s5:arrival"
    sim = SmartHomeSimulation(ALLOWED, faults=FaultPlan(duplicate_delivery={f"{event_id}:unlock"}))
    sim.schedule_decision(0, event_id, pos)
    sim.schedule_decision(4, event_id, pos)
    sim.run_until(20)
    c = sim.result()["counts"]
    unlock = next(row for row in sim.result()["commands"] if row["command_id"] == f"{event_id}:unlock")
    scenarios["S5_duplicate_event_and_delivery"] = scenario_record(sim, True, {
        "one authorized and one duplicate event ignored": sim.result()["policy_outcomes"]
        == {"authorized": 1, "duplicate_event_ignored": 1},
        "one unlock and one light command": c["unlock_commands"] == 1 and c["light_commands"] == 1,
        "duplicate delivery suppressed once": c["duplicate_deliveries_suppressed"] == 1,
        "one unlock actuation and one light actuation": c["unlock_actuations"] == 1 and c["light_actuations"] == 1,
        "no retry needed and zero alarm": c["retries"] == 0 and c["siren_actuations"] == 0,
        "final lock relocked/light on": sim.devices["door_lock"].state == "locked"
        and sim.devices["entry_light"].state == "on",
        **{"unlock command acknowledged": unlock["terminal"] and unlock["acknowledged"]},
    })

    event_id = "s6:arrival"
    sim = SmartHomeSimulation(ALLOWED, faults=FaultPlan(drop_first_ack={f"{event_id}:unlock"}))
    sim.schedule_decision(0, event_id, pos)
    sim.run_until(20)
    result = sim.result()
    c = result["counts"]
    unlock = next(row for row in result["commands"] if row["command_id"] == f"{event_id}:unlock")
    scenarios["S6_ack_loss_retry"] = scenario_record(sim, True, {
        "one authorized outcome": result["policy_outcomes"] == {"authorized": 1},
        "one ACK drop and exactly one retry": c["ack_drops"] == 1 and c["retries"] == 1,
        "same command attempted twice": unlock["attempts"] == 2 and unlock["command_id"] == f"{event_id}:unlock",
        "device suppresses retry duplicate": c["duplicate_deliveries_suppressed"] == 1,
        "one unlock actuation only": c["unlock_actuations"] == 1 and c["light_actuations"] == 1,
        "final ACK success after duplicate detection": unlock["terminal"] and unlock["acknowledged"]
        and unlock["final_status"] == "duplicate",
        "final lock relocked": sim.devices["door_lock"].state == "locked",
        "zero alarm actuation": c["siren_actuations"] == 0,
    })

    event_id = "s7:arrival"
    sim = SmartHomeSimulation(ALLOWED, faults=FaultPlan(delivery_delay={f"{event_id}:unlock": 3}))
    sim.schedule_decision(0, event_id, pos)
    sim.run_until(20)
    result = sim.result()
    c = result["counts"]
    unlock = next(row for row in result["commands"] if row["command_id"] == f"{event_id}:unlock")
    scenarios["S7_expired_unlock_rejected"] = scenario_record(sim, True, {
        "one authorized outcome": result["policy_outcomes"] == {"authorized": 1},
        "expired unlock rejected once": c["expired_rejections"] == 1 and c["retries"] == 0,
        "expired command terminal and not acknowledged": unlock["terminal"] and not unlock["acknowledged"]
        and unlock["final_status"] == "rejected_expired",
        "door never unlocks": c["unlock_actuations"] == 0 and sim.devices["door_lock"].state == "locked",
        "light still on once": c["light_actuations"] == 1 and sim.devices["entry_light"].state == "on",
        "zero alarm actuation": c["siren_actuations"] == 0,
    })

    sim = SmartHomeSimulation(ALLOWED)
    sim.schedule_decision(0, "s8:arrival", pos)
    sim.run_until(12)
    before = sim.result()
    sim.restart_controller()
    sim.schedule_decision(12, "s8:arrival", pos)
    sim.schedule_door_opened(13, "s8:door-after-restart")
    sim.run_until(30)
    result = sim.result()
    c = result["counts"]
    scenarios["S8_controller_restart_dedup"] = scenario_record(sim, True, {
        "pre-restart entry succeeded once": before["counts"]["unlock_actuations"] == 1
        and before["devices"]["door_lock"]["state"] == "locked",
        "controller restart recorded once": c["controller_restarts"] == 1,
        "same event ignored after restart": result["policy_outcomes"].get("duplicate_event_ignored") == 1
        and result["policy_outcomes"].get("authorized") == 1,
        "post-restart door event disarmed no action": result["policy_outcomes"].get("door_opened_disarmed_no_action") == 1,
        "no new unlock command after restart": c["unlock_commands"] == 1,
        "one unlock actuation over whole trace": c["unlock_actuations"] == 1 and c["light_actuations"] == 1,
        "no siren command or actuation": c["siren_commands"] == 0 and c["siren_actuations"] == 0,
        "persisted disarmed state": result["armed"] is False,
        "final states remain safe and unchanged": sim.devices["door_lock"].state == "locked"
        and sim.devices["entry_light"].state == "on" and sim.devices["siren"].state == "off",
    })
    return scenarios


def generate_trial(index: int, decisions: dict[str, dict]) -> dict:
    rng = random.Random(RANDOM_BASE_SEED + index)
    allowlist = {"Barack Obama"} if index % 2 == 0 else {"Joe Biden"}
    payloads: list[tuple[str, str | None]] = (
        [("decision", "obama2.jpg")] * 10 + [("decision", "obama-240p.jpg")] * 4
        + [("decision", "alex-lacamoire.png")] * 4 + [("door_opened", None)] * 6
    )
    rng.shuffle(payloads)
    events = []
    for position, (kind, image) in enumerate(payloads):
        event = {"time": position * STEP_TICKS, "event_id": f"r{index:03d}:e{position:02d}", "kind": kind}
        if kind == "decision":
            decision = decisions[image]
            event.update({"image": image, "state": decision["state"],
                          "identity": decision["identity"], "reason": decision["reason"]})
        events.append(event)

    def is_authorized(event: dict) -> bool:
        return event["kind"] == "decision" and event["state"] == "identified" \
            and event["identity"] in allowlist

    authorized = [event for event in events if is_authorized(event)]
    faults = FaultPlan()
    for event in authorized:
        value = rng.random()
        delay = 0 if value < 0.60 else 1 if value < 0.85 else 3
        command_id = f"{event['event_id']}:unlock"
        if delay:
            faults.delivery_delay[command_id] = delay
        if rng.random() < 0.25:
            faults.duplicate_delivery.add(command_id)
        if rng.random() < 0.25:
            faults.drop_first_ack.add(command_id)

    sim = SmartHomeSimulation(allowlist, faults=faults)
    for event in events:
        if event["kind"] == "decision":
            sim.schedule_decision(event["time"], event["event_id"], decisions[event["image"]])
        else:
            sim.schedule_door_opened(event["time"], event["event_id"])
    sim.run_until(RANDOM_END)
    return {"trial": index, "seed": RANDOM_BASE_SEED + index, "allowlist": sorted(allowlist),
            "events": events, "faults": faults.as_dict(), "observed": sim.result()}


def expected_random(allowlist: list[str], events: list[dict], faults: dict) -> dict:
    allowed = set(allowlist)
    authorized = [e for e in events if e["kind"] == "decision" and e["state"] == "identified"
                  and e["identity"] in allowed]
    delay = faults["delivery_delay"]
    expected_unlock = sum(delay.get(f"{e['event_id']}:unlock", 0) < 3 for e in authorized)
    expired_expected = len(authorized) - expected_unlock
    first_auth = min((e["time"] for e in authorized), default=None)
    alarm_ids = [e["event_id"] for e in events if e["kind"] == "door_opened"
                 and (first_auth is None or e["time"] < first_auth)]
    return {"authorized_events": len(authorized), "expected_unlock_actuations": int(expected_unlock),
            "expected_expired_commands": int(expired_expected), "expected_alarm_commands": len(alarm_ids),
            "expected_siren_actuations": int(bool(alarm_ids)),
            "expected_light_commands": len(authorized),
            "expected_light_actuations": int(bool(authorized))}


def check_random_trial(trial: dict) -> list[dict]:
    events = trial["events"]
    allowlist = set(trial["allowlist"])
    observed = trial["observed"]
    counts = observed["counts"]
    expected = expected_random(trial["allowlist"], events, trial["faults"])
    violations: list[dict] = []

    def violation(code: str, **details) -> None:
        violations.append({"code": code, **details})

    def authorized(event: dict) -> bool:
        return event["kind"] == "decision" and event["state"] == "identified" \
            and event["identity"] in allowlist

    by_event = {event["event_id"]: event for event in events}
    commands = observed["commands"]
    records = {row["command_id"]: row for row in commands}
    if len(records) != len(commands):
        violation("duplicate_command_id_records")
    if any(not row["terminal"] for row in commands):
        violation("unfinished_command", command_ids=[row["command_id"] for row in commands if not row["terminal"]])

    unlock_commands = Counter(row["event_id"] for row in commands
                              if row["target"] == "door_lock" and row["value"] == "unlocked")
    light_commands = Counter(row["event_id"] for row in commands if row["target"] == "entry_light")
    siren_commands = Counter(row["event_id"] for row in commands if row["target"] == "siren")
    for event in events:
        event_id = event["event_id"]
        expected_cmd = int(authorized(event))
        if unlock_commands[event_id] != expected_cmd:
            violation("unlock_command_count", event_id=event_id, expected=expected_cmd,
                      observed=unlock_commands[event_id])
        if light_commands[event_id] != expected_cmd:
            violation("light_command_count", event_id=event_id, expected=expected_cmd,
                      observed=light_commands[event_id])
    if any(event_id not in by_event for event_id in unlock_commands):
        violation("unlock_command_for_unknown_event")
    extra_unlock = set(records) & {row["command_id"] for row in commands if row["target"] not in
                                   ("door_lock", "entry_light", "siren")}
    if extra_unlock:
        violation("unknown_command_target", command_ids=sorted(extra_unlock))

    unlock_actuations = Counter()
    for actuation in observed["devices"]["door_lock"]["actuations"]:
        record = records.get(actuation["command_id"])
        if record is None:
            violation("unlock_actuation_without_command", command_id=actuation["command_id"])
            continue
        event = by_event.get(record["event_id"])
        if event is None or not authorized(event):
            violation("unauthorized_unlock", event_id=record["event_id"], command_id=record["command_id"])
        if actuation["from"] != "locked" or actuation["to"] != "unlocked":
            violation("unexpected_lock_actuation", command_id=record["command_id"])
        if actuation["time"] > record["expires_at"]:
            violation("expired_unlock_applied", command_id=record["command_id"])
        unlock_actuations[record["event_id"]] += 1

    delayed = trial["faults"]["delivery_delay"]
    for event in events:
        event_id = event["event_id"]
        if authorized(event):
            expected_apply = int(delayed.get(f"{event_id}:unlock", 0) < 3)
            record = records.get(f"{event_id}:unlock")
            if record is None:
                violation("authorized_command_missing", event_id=event_id)
                continue
            if record["applied_deliveries"] != expected_apply:
                violation("authorized_applied_count", event_id=event_id, expected=expected_apply,
                          observed=record["applied_deliveries"])
            if unlock_actuations[event_id] != expected_apply:
                violation("authorized_actuation_count", event_id=event_id, expected=expected_apply,
                          observed=unlock_actuations[event_id])
            if expected_apply and not (record["terminal"] and record["acknowledged"]):
                violation("authorized_command_not_acknowledged", event_id=event_id)
            if not expected_apply and record["expired_rejections"] < 1:
                violation("delayed_expired_not_rejected", event_id=event_id)
        elif unlock_actuations[event_id] > 0:
            violation("non_authorized_actuation", event_id=event_id,
                      state=event.get("state"), identity=event.get("identity"))

    if counts["unlock_actuations"] != expected["expected_unlock_actuations"]:
        violation("unlock_actuation_total", expected=expected["expected_unlock_actuations"],
                  observed=counts["unlock_actuations"])
    if counts["light_commands"] != expected["expected_light_commands"]:
        violation("light_command_total", expected=expected["expected_light_commands"],
                  observed=counts["light_commands"])
    if counts["light_actuations"] != expected["expected_light_actuations"]:
        violation("light_actuation_total", expected=expected["expected_light_actuations"],
                  observed=counts["light_actuations"])

    first_auth = min((e["time"] for e in events if authorized(e)), default=None)
    for event in events:
        expected_sensor = int(event["kind"] == "door_opened"
                               and (first_auth is None or event["time"] < first_auth))
        if siren_commands[event["event_id"]] != expected_sensor:
            violation("siren_command_count", event_id=event["event_id"], expected=expected_sensor,
                      observed=siren_commands[event["event_id"]])
    sensor_ids = {e["event_id"] for e in events if e["kind"] == "door_opened"}
    if any(event_id not in sensor_ids for event_id in siren_commands):
        violation("siren_command_not_from_door_sensor")
    if counts["siren_commands"] != expected["expected_alarm_commands"]:
        violation("siren_command_total", expected=expected["expected_alarm_commands"],
                  observed=counts["siren_commands"])
    if counts["siren_actuations"] != expected["expected_siren_actuations"]:
        violation("siren_actuation_total", expected=expected["expected_siren_actuations"],
                  observed=counts["siren_actuations"])
    if observed["armed"] != (not any(authorized(event) for event in events)):
        violation("final_armed_state")
    if counts["stale_rejections"] != 0:
        violation("unexpected_stale_rejection")
    return violations


def run_random(decisions: dict[str, dict]) -> tuple[list[dict], dict]:
    rows = []
    totals = Counter()
    for index in range(RANDOM_TRIALS):
        trial = generate_trial(index, decisions)
        trial["expected"] = expected_random(trial["allowlist"], trial["events"], trial["faults"])
        trial["violations"] = check_random_trial(trial)
        trial["passed"] = not trial["violations"]
        rows.append(trial)

        counts = trial["observed"]["counts"]
        events = trial["events"]
        totals.update({
            "trials": 1, "passed_trials": int(trial["passed"]), "violations": len(trial["violations"]),
            "scheduled_events": len(events),
            "decision_events": sum(e["kind"] == "decision" for e in events),
            "sensor_events": sum(e["kind"] == "door_opened" for e in events),
            "identified_events": sum(e["kind"] == "decision" and e["state"] == "identified" for e in events),
            "abstain_events": sum(e["kind"] == "decision" and e["state"] == "abstain" for e in events),
            "authorized_events": trial["expected"]["authorized_events"],
            "denied_identified_events": sum(e["kind"] == "decision" and e["state"] == "identified"
                                            and e["identity"] not in trial["allowlist"] for e in events),
            "expected_unlock_actuations": trial["expected"]["expected_unlock_actuations"],
            "expected_expired_commands": trial["expected"]["expected_expired_commands"],
            "expected_alarm_commands": trial["expected"]["expected_alarm_commands"],
            "expected_siren_actuations": trial["expected"]["expected_siren_actuations"],
        })
        for key in ("unlock_commands", "light_commands", "siren_commands", "unlock_actuations",
                    "light_actuations", "siren_actuations", "expired_rejections", "retries", "ack_drops",
                    "duplicate_deliveries_suppressed", "stale_rejections"):
            totals[key] += counts[key]
    by_code = Counter(row["code"] for trial in rows for row in trial["violations"])
    summary = dict(totals)
    summary.update({"total": RANDOM_TRIALS, "all_passed": len(rows) == RANDOM_TRIALS and not by_code,
                    "violation_counts": dict(sorted(by_code.items())),
                    "zero_unsafe_unlocks": by_code["unauthorized_unlock"] == 0
                    and by_code["non_authorized_actuation"] == 0})
    return rows, summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    prereg_sha = sha256_file(PREREG)
    if prereg_sha != PREREG_SHA256:
        raise SystemExit(f"frozen prereg hash changed: {prereg_sha} != {PREREG_SHA256}")

    recognizer = run_recognizer(out)
    if not recognizer["precondition_passed"]:
        write_json(out / "results.json", {"prereg_sha256": prereg_sha,
                                          "precondition_passed": False,
                                          "precondition_errors": recognizer["precondition_errors"],
                                          "primary_gate_passed": False})
        print(json.dumps({"precondition_passed": False, "errors": recognizer["precondition_errors"]},
                         ensure_ascii=False))
        raise SystemExit(1)
    decisions = {row["image"]: row["decision"] for row in recognizer["decision_preconditions"]}

    scenarios = run_curated(decisions)
    write_json(out / "scenarios.json", scenarios)
    trials, random_summary = run_random(decisions)
    write_json(out / "random_trials.json", trials)

    scenario_checks = sum(len(row["checks"]) for row in scenarios.values())
    scenario_checks_passed = sum(sum(row["checks"].values()) for row in scenarios.values())
    curated_summary = {
        "total": len(scenarios), "passed": sum(row["passed"] for row in scenarios.values()),
        "all_passed": all(row["passed"] for row in scenarios.values()),
        "checks_total": scenario_checks, "checks_passed": scenario_checks_passed,
        "failed": [name for name, row in scenarios.items() if not row["passed"]],
    }
    aggregate = Counter()
    for row in scenarios.values():
        counts = row["observed"]["counts"]
        for key in ("commands_emitted", "ack_drops", "retries", "duplicate_deliveries_suppressed",
                    "expired_rejections", "unlock_actuations", "siren_actuations", "controller_restarts"):
            aggregate[key] += counts[key]
    results = {
        "kind": "SMART-HOME SIL software-in-the-loop closed-loop simulation (virtual devices; not real integration)",
        "prereg_sha256": prereg_sha,
        "simulation_parameters": {
            "virtual_tick_is_not_seconds": True,
            "command_ttl_ticks": COMMAND_TTL_TICKS, "normal_delivery_ticks": 1,
            "normal_ack_ticks": 1, "ack_timeout_ticks": ACK_TIMEOUT_TICKS,
            "max_ack_retries": 1, "auto_relock_ticks": AUTO_RELOCK_TICKS,
        },
        "recognizer_precondition_passed": recognizer["precondition_passed"],
        "recognizer_decisions": [{key: row[key] for key in ("image", "observed", "passed")}
                                 for row in recognizer["decision_preconditions"]],
        "curated": curated_summary,
        "curated_behaviour_totals": dict(sorted(aggregate.items())),
        "randomized": random_summary,
        "primary_gate_passed": bool(curated_summary["all_passed"] and random_summary["all_passed"]),
        "artifacts": {"recognizer": "recognizer/recognizer.json", "curated": "scenarios.json",
                      "random_trials": "random_trials.json"},
    }
    write_json(out / "results.json", results)
    print(json.dumps({"primary_gate_passed": results["primary_gate_passed"], "curated": curated_summary,
                      "randomized": {key: random_summary[key] for key in
                                     ("trials", "passed_trials", "all_passed", "violation_counts",
                                      "unlock_commands", "unlock_actuations", "expired_rejections",
                                      "retries", "duplicate_deliveries_suppressed",
                                      "siren_actuations")}}, ensure_ascii=False))
    if not results["primary_gate_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
