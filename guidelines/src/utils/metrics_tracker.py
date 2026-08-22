"""Execution time and engineering statistics tracker."""
import time
import os
import shutil
from typing import Dict, Any
from pathlib import Path

class MetricsTracker:
    """Tracks latency, throughput, chunk counts, and storage footprints."""

    def __init__(self):
        self._timers: Dict[str, float] = {}
        self._durations: Dict[str, float] = {}

    def start_timer(self, name: str) -> None:
        """Start recording elapsed time for an operation."""
        self._timers[name] = time.perf_counter()

    def stop_timer(self, name: str) -> float:
        """Stop timer and record elapsed seconds."""
        if name not in self._timers:
            return 0.0
        elapsed = time.perf_counter() - self._timers[name]
        self._durations[name] = elapsed
        return elapsed

    def get_duration(self, name: str) -> float:
        """Get duration in seconds."""
        return self._durations.get(name, 0.0)

    @staticmethod
    def get_directory_size_bytes(dir_path: str) -> int:
        """Recursively calculate disk usage of a directory in bytes."""
        path = Path(dir_path)
        if not path.exists():
            return 0
        total = 0
        for f in path.rglob('*'):
            if f.is_file():
                try:
                    total += f.stat().st_size
                except OSError:
                    pass
        return total

    @staticmethod
    def format_bytes(size_bytes: int) -> str:
        """Human-readable byte size."""
        for unit in ['B', 'KB', 'MB', 'GB']:
            if size_bytes < 1024.0:
                return f"{size_bytes:.2f} {unit}"
            size_bytes /= 1024.0
        return f"{size_bytes:.2f} TB"
