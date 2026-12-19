"""A small, experience-oriented cache that favours rarely seen identities.

The proposal is not to maximise the overall hit rate. Its stated assumption is
that users remember frequent acquaintances themselves and more often need the
device's help with rare faces. The policy therefore keeps recurring identities
with the lowest recent encounter count, not the highest.
"""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class CacheEvent:
    """What one observed request did to the bounded cache."""

    hit: bool
    admitted: tuple[str, ...]
    evicted: tuple[str, ...]


class LowFrequencyCache:
    """Bounded cache with a rolling-frequency, lowest-count-first policy."""

    def __init__(self, capacity: int, window: int = 512, min_count: int = 2) -> None:
        if capacity < 1 or window < 1 or min_count < 1:
            raise ValueError("capacity, window and min_count must be positive")
        self.capacity = capacity
        self.window = window
        self.min_count = min_count
        self._history: deque[str] = deque()
        self._last_seen: dict[str, int] = {}
        self._entries: dict[str, Any] = {}
        self._clock = 0

    def observe(self, identity: str, feature: Any) -> CacheEvent:
        """Record a resolved query and return its pre-update hit and changes."""
        hit = identity in self._entries

        if len(self._history) == self.window:
            expired = self._history.popleft()
            if expired not in self._history:
                self._last_seen.pop(expired, None)
        self._clock += 1
        self._history.append(identity)
        self._last_seen[identity] = self._clock

        counts = Counter(self._history)
        eligible = [key for key, count in counts.items() if count >= self.min_count]
        # A one-off visitor is not eligible; among recurring identities a
        # higher count means lower priority. Most recent wins an equal count.
        eligible.sort(key=lambda key: (counts[key], -self._last_seen[key], key))
        desired = set(eligible[: self.capacity])

        evicted = tuple(key for key in self._entries if key not in desired)
        for key in evicted:
            del self._entries[key]
        admitted: tuple[str, ...] = ()
        if identity in desired and identity not in self._entries:
            self._entries[identity] = feature
            admitted = (identity,)

        return CacheEvent(hit, admitted, evicted)

    def contains(self, identity: str) -> bool:
        return identity in self._entries

    def get(self, identity: str) -> Any:
        return self._entries[identity]

    def invalidate(self, identity: str) -> bool:
        """Forget an identity after deletion or prototype replacement."""
        was_cached = identity in self._entries
        self._entries.pop(identity, None)
        self._history = deque(key for key in self._history if key != identity)
        self._last_seen.pop(identity, None)
        return was_cached

    def __len__(self) -> int:
        return len(self._entries)
