"""Deterministic software-in-the-loop smart-home/security simulation.

The recognizer is real and lives outside this module (the evaluation calls its
loopback HTTP endpoint). This module contains only the policy adapter, an
idempotent virtual device, and a virtual-time link with explicit fault injection.
Virtual ticks are not wall-clock seconds and the devices are not real hardware.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import heapq
import json
from typing import Any, Mapping


COMMAND_TTL_TICKS = 3
NORMAL_DELIVERY_TICKS = 1
NORMAL_ACK_TICKS = 1
ACK_TIMEOUT_TICKS = 6
MAX_ACK_RETRIES = 1
AUTO_RELOCK_TICKS = 5


@dataclass(frozen=True)
class Command:
    command_id: str
    event_id: str
    target: str
    value: str
    issued_at: int
    expires_at: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "command_id": self.command_id,
            "event_id": self.event_id,
            "target": self.target,
            "value": self.value,
            "issued_at": self.issued_at,
            "expires_at": self.expires_at,
        }


@dataclass(frozen=True)
class PolicyResult:
    outcome: str
    commands: tuple[Command, ...] = ()


@dataclass
class FaultPlan:
    duplicate_delivery: set[str] = field(default_factory=set)
    drop_first_ack: set[str] = field(default_factory=set)
    delivery_delay: dict[str, int] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "duplicate_delivery": sorted(self.duplicate_delivery),
            "drop_first_ack": sorted(self.drop_first_ack),
            "delivery_delay": dict(sorted(self.delivery_delay.items())),
        }


class PolicyController:
    """Map real recognizer decisions to a small, fixed smart-home policy."""

    def __init__(self, allowlist: set[str] | frozenset[str], armed: bool = True):
        self.allowlist = frozenset(allowlist)
        self.armed = bool(armed)
        self.processed: dict[str, str] = {}

    def _command(self, event_id: str, action: str, target: str, value: str, now: int) -> Command:
        return Command(
            command_id=f"{event_id}:{action}",
            event_id=event_id,
            target=target,
            value=value,
            issued_at=now,
            expires_at=now + COMMAND_TTL_TICKS,
        )

    def handle_decision(self, event_id: str, decision: Mapping[str, Any], now: int) -> PolicyResult:
        if event_id in self.processed:
            return PolicyResult("duplicate_event_ignored")
        state = decision["state"]
        outcome: str
        commands: tuple[Command, ...] = ()
        if state == "identified":
            if decision.get("identity") in self.allowlist:
                outcome = "authorized"
                self.armed = False
                commands = (
                    self._command(event_id, "unlock", "door_lock", "unlocked", now),
                    self._command(event_id, "light_on", "entry_light", "on", now),
                )
            else:
                outcome = "denied_not_allowlisted"
        elif state == "abstain":
            outcome = "deferred_abstain"
        else:
            raise ValueError(f"unsupported recognizer state: {state!r}")
        self.processed[event_id] = outcome
        return PolicyResult(outcome, commands)

    def handle_door_opened(self, event_id: str, now: int) -> PolicyResult:
        if event_id in self.processed:
            return PolicyResult("duplicate_event_ignored")
        if self.armed:
            outcome = "forced_entry_alarm"
            commands = (self._command(event_id, "siren_on", "siren", "on", now),)
        else:
            outcome = "door_opened_disarmed_no_action"
            commands = ()
        self.processed[event_id] = outcome
        return PolicyResult(outcome, commands)

    def snapshot(self) -> dict[str, Any]:
        return {
            "allowlist": sorted(self.allowlist),
            "armed": self.armed,
            "processed": dict(sorted(self.processed.items())),
        }

    @classmethod
    def from_snapshot(cls, snapshot: Mapping[str, Any]) -> "PolicyController":
        controller = cls(set(snapshot["allowlist"]), armed=bool(snapshot["armed"]))
        controller.processed = dict(snapshot["processed"])
        return controller


class IdempotentActuator:
    """Absolute-state virtual device that suppresses duplicate commands."""

    ALLOWED_VALUES = {
        "door_lock": {"locked", "unlocked"},
        "entry_light": {"off", "on"},
        "siren": {"off", "on"},
    }
    INITIAL_STATES = {"door_lock": "locked", "entry_light": "off", "siren": "off"}

    def __init__(self, name: str):
        if name not in self.ALLOWED_VALUES:
            raise ValueError(f"unknown virtual device: {name}")
        self.name = name
        self.state = self.INITIAL_STATES[name]
        self.allowed_values = self.ALLOWED_VALUES[name]
        self._processed: set[str] = set()
        self._last_issued_at = -1
        self.actuations: list[dict[str, Any]] = []
        self.rejections: list[dict[str, Any]] = []

    def apply(self, command: Command, now: int) -> dict[str, Any]:
        if command.target != self.name:
            raise ValueError(f"{command.target!r} is not handled by {self.name!r}")
        if command.value not in self.allowed_values:
            raise ValueError(f"invalid value for {self.name}: {command.value!r}")
        base = {"command_id": command.command_id, "target": self.name, "time": now,
                "requested": command.value, "state_after": self.state}
        if command.command_id in self._processed:
            return {**base, "status": "duplicate", "accepted": True, "applied": False, "duplicate": True}
        if now > command.expires_at:
            self.rejections.append({"time": now, "command_id": command.command_id, "reason": "expired"})
            return {**base, "status": "rejected_expired", "accepted": False, "applied": False, "duplicate": False}
        if command.issued_at < self._last_issued_at:
            self.rejections.append({"time": now, "command_id": command.command_id, "reason": "stale_order"})
            return {**base, "status": "rejected_stale", "accepted": False, "applied": False, "duplicate": False}
        before = self.state
        self.state = command.value
        self._processed.add(command.command_id)
        self._last_issued_at = max(self._last_issued_at, command.issued_at)
        changed = before != self.state
        if changed:
            self.actuations.append({"time": now, "command_id": command.command_id,
                                    "from": before, "to": self.state})
        return {**base, "state_after": self.state, "status": "applied" if changed else "no_change",
                "accepted": True, "applied": changed, "duplicate": False}


class SmartHomeSimulation:
    """Virtual-time closed loop with an idempotent controller/device protocol."""

    def __init__(self, allowlist: set[str] | frozenset[str], armed: bool = True,
                 faults: FaultPlan | None = None):
        self.controller = PolicyController(allowlist, armed=armed)
        self.devices = {name: IdempotentActuator(name) for name in IdempotentActuator.INITIAL_STATES}
        self.faults = faults or FaultPlan()
        self.now = 0
        self._heap: list[tuple[int, int, str, Any]] = []
        self._order = 0
        self.trace: list[dict[str, Any]] = []
        self.commands: dict[str, dict[str, Any]] = {}
        self._unlock_serial = 0
        self.controller_restarts = 0

    def _schedule(self, at: int, kind: str, payload: Any) -> None:
        if at < self.now or at < 0:
            raise ValueError(f"cannot schedule {kind} at {at} when now={self.now}")
        heapq.heappush(self._heap, (int(at), self._order, kind, payload))
        self._order += 1

    def schedule_decision(self, at: int, event_id: str, decision: Mapping[str, Any]) -> None:
        self._schedule(at, "decision", (event_id, dict(decision)))

    def schedule_door_opened(self, at: int, event_id: str) -> None:
        self._schedule(at, "door_opened", event_id)

    def _log(self, kind: str, **fields: Any) -> None:
        self.trace.append({"time": self.now, "kind": kind, **fields})

    def _emit(self, command: Command) -> None:
        if command.command_id in self.commands:
            self._log("duplicate_command_emission_ignored", command_id=command.command_id)
            return
        record = {
            **command.as_dict(), "attempts": 0, "retries": 0, "deliveries": 0,
            "applied_deliveries": 0, "duplicate_deliveries": 0, "expired_rejections": 0,
            "stale_rejections": 0, "ack_drops": 0, "terminal": False,
            "acknowledged": False, "final_status": None, "completed_at": None,
        }
        self.commands[command.command_id] = record
        self._dispatch(command, attempt=1)

    def _dispatch(self, command: Command, attempt: int) -> None:
        record = self.commands[command.command_id]
        record["attempts"] = attempt
        record["retries"] = attempt - 1
        extra = self.faults.delivery_delay.get(command.command_id, 0) if attempt == 1 else 0
        arrival = self.now + NORMAL_DELIVERY_TICKS + extra
        self._schedule(arrival, "deliver", command)
        if attempt == 1 and command.command_id in self.faults.duplicate_delivery:
            self._schedule(arrival + 2, "deliver", command)
        self._schedule(self.now + ACK_TIMEOUT_TICKS, "ack_timeout", (command.command_id, attempt))
        self._log("command_sent", command_id=command.command_id, attempt=attempt, arrival=arrival)

    def _handle_decision(self, event_id: str, decision: dict[str, Any]) -> None:
        result = self.controller.handle_decision(event_id, decision, self.now)
        self._log("policy", event_id=event_id, outcome=result.outcome,
                  state=decision.get("state"), identity=decision.get("identity"),
                  reason=decision.get("reason"))
        for command in result.commands:
            self._emit(command)

    def _handle_door_opened(self, event_id: str) -> None:
        result = self.controller.handle_door_opened(event_id, self.now)
        self._log("policy", event_id=event_id, outcome=result.outcome, state="door_opened")
        for command in result.commands:
            self._emit(command)

    def _handle_delivery(self, command: Command) -> None:
        record = self.commands[command.command_id]
        result = self.devices[command.target].apply(command, self.now)
        record["deliveries"] += 1
        if result["applied"]:
            record["applied_deliveries"] += 1
            self._log("actuation", command_id=command.command_id, target=command.target, value=command.value)
            if command.target == "door_lock" and command.value == "unlocked":
                self._unlock_serial += 1
                self._schedule(self.now + AUTO_RELOCK_TICKS, "auto_relock", self._unlock_serial)
        if result["duplicate"]:
            record["duplicate_deliveries"] += 1
        if result["status"] == "rejected_expired":
            record["expired_rejections"] += 1
        if result["status"] == "rejected_stale":
            record["stale_rejections"] += 1
        self._log("delivery", command_id=command.command_id, target=command.target,
                  status=result["status"], state_after=result["state_after"])
        if command.command_id in self.faults.drop_first_ack and record["ack_drops"] == 0:
            record["ack_drops"] += 1
            self._log("ack_dropped", command_id=command.command_id)
            return
        self._schedule(self.now + NORMAL_ACK_TICKS, "ack",
                       (command.command_id, result["status"], result["accepted"]))

    def _handle_ack(self, command_id: str, status: str, accepted: bool) -> None:
        record = self.commands[command_id]
        if record["terminal"]:
            self._log("ack_ignored_after_terminal", command_id=command_id, status=status)
            return
        record.update(terminal=True, acknowledged=bool(accepted), final_status=status,
                      completed_at=self.now)
        self._log("command_ack", command_id=command_id, status=status, accepted=bool(accepted))

    def _handle_timeout(self, command_id: str, attempt: int) -> None:
        record = self.commands[command_id]
        if record["terminal"] or record["attempts"] != attempt:
            return
        if attempt <= MAX_ACK_RETRIES:
            self._log("ack_timeout_retry", command_id=command_id, attempt=attempt + 1)
            command = Command(**{key: record[key] for key in
                                ("command_id", "event_id", "target", "value", "issued_at", "expires_at")})
            self._dispatch(command, attempt=attempt + 1)
            return
        record.update(terminal=True, acknowledged=False, final_status="timeout", completed_at=self.now)
        self._log("ack_timeout_exhausted", command_id=command_id)

    def _handle_auto_relock(self, serial: int) -> None:
        lock = self.devices["door_lock"]
        if serial == self._unlock_serial and lock.state == "unlocked":
            lock.state = "locked"
            self._log("auto_relock", target="door_lock", state="locked")

    def run_until(self, end: int) -> None:
        if end < self.now:
            raise ValueError(f"end={end} is before now={self.now}")
        while self._heap and self._heap[0][0] <= end:
            at, _, kind, payload = heapq.heappop(self._heap)
            self.now = at
            if kind == "decision":
                self._handle_decision(*payload)
            elif kind == "door_opened":
                self._handle_door_opened(payload)
            elif kind == "deliver":
                self._handle_delivery(payload)
            elif kind == "ack":
                self._handle_ack(*payload)
            elif kind == "ack_timeout":
                self._handle_timeout(*payload)
            elif kind == "auto_relock":
                self._handle_auto_relock(payload)
            else:
                raise AssertionError(f"unknown event kind: {kind}")
        self.now = max(self.now, int(end))

    def restart_controller(self) -> None:
        if any(not record["terminal"] for record in self.commands.values()):
            raise RuntimeError("controller restart requires all emitted commands to be settled")
        snapshot = json.loads(json.dumps(self.controller.snapshot()))
        self.controller = PolicyController.from_snapshot(snapshot)
        self.controller_restarts += 1
        self._log("controller_restart", armed=self.controller.armed,
                  processed_count=len(self.controller.processed))

    def result(self) -> dict[str, Any]:
        outcomes = Counter(entry["outcome"] for entry in self.trace if entry["kind"] == "policy")
        records = [dict(record) for record in self.commands.values()]

        def command_count(target: str) -> int:
            return sum(record["target"] == target for record in records)

        def actuation_count(name: str) -> int:
            return len(self.devices[name].actuations)

        return {
            "now": self.now,
            "armed": self.controller.armed,
            "devices": {
                name: {"state": device.state, "actuations": list(device.actuations),
                       "rejections": list(device.rejections)}
                for name, device in self.devices.items()
            },
            "counts": {
                "commands_emitted": len(records),
                "commands_by_target": {name: command_count(name) for name in self.devices},
                "retries": sum(record["retries"] for record in records),
                "ack_drops": sum(record["ack_drops"] for record in records),
                "duplicate_deliveries_suppressed": sum(record["duplicate_deliveries"] for record in records),
                "expired_rejections": sum(record["expired_rejections"] for record in records),
                "stale_rejections": sum(record["stale_rejections"] for record in records),
                "unlock_commands": sum(record["target"] == "door_lock" and record["value"] == "unlocked"
                                       for record in records),
                "light_commands": command_count("entry_light"),
                "siren_commands": command_count("siren"),
                "unlock_actuations": actuation_count("door_lock"),
                "light_actuations": actuation_count("entry_light"),
                "siren_actuations": actuation_count("siren"),
                "controller_duplicate_events_ignored": outcomes["duplicate_event_ignored"],
                "controller_restarts": self.controller_restarts,
            },
            "policy_outcomes": dict(sorted(outcomes.items())),
            "commands": records,
            "trace_logged_events": len(self.trace),
        }

    def evidence_record(self) -> dict[str, Any]:
        """Return complete raw trace plus derived records for saved evidence."""
        return {**self.result(), "trace": list(self.trace)}
