"""Feed simulator and watcher loop that releases items progressively or runs batches."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from queue import Queue
from typing import Any, Callable

from agent.schemas import FeedItem


class FeedSimulator:
    """Reads feed.json and releases validated FeedItems into an ordered stream."""

    def __init__(self, feed_path: Path) -> None:
        self.feed_path = Path(feed_path)
        raw = json.loads(self.feed_path.read_text(encoding="utf-8"))
        self.items: list[dict[str, Any]] = [FeedItem(**entry).model_dump() for entry in raw]
        self.cursor = 0

    def reset(self) -> None:
        self.cursor = 0

    def has_next(self) -> bool:
        return self.cursor < len(self.items)

    def next_item(self) -> dict[str, Any] | None:
        if not self.has_next():
            return None
        item = self.items[self.cursor]
        self.cursor += 1
        return item

    def remaining(self) -> int:
        return max(0, len(self.items) - self.cursor)


class BackgroundWatcher:
    """Background producer-consumer watcher so slow forensic tools never freeze the UI."""

    def __init__(
        self,
        simulator: FeedSimulator,
        process_fn: Callable[[dict[str, Any], list[dict[str, Any]]], Any],
        interval_sec: float = 0.5,
    ) -> None:
        self.simulator = simulator
        self.process_fn = process_fn
        self.interval_sec = interval_sec
        self.queue: Queue[dict[str, Any]] = Queue()
        self.seen_items: list[dict[str, Any]] = []
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self.is_running = False

    def start(self) -> None:
        if self.is_running:
            return
        self._stop_event.clear()
        self.is_running = True
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        self.is_running = False

    def _run_loop(self) -> None:
        try:
            while not self._stop_event.is_set() and self.simulator.has_next():
                item = self.simulator.next_item()
                if item is None:
                    break
                self.seen_items.append(item)
                self.process_fn(item, list(self.seen_items))
                if self.interval_sec > 0:
                    time.sleep(self.interval_sec)
        finally:
            self.is_running = False
