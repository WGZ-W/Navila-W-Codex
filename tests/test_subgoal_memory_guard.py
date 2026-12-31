import subprocess
from unittest.mock import Mock

from scripts.navigation import subgoal_memory_guard as guard


def test_host_memory_uses_reclaimable_available_memory(tmp_path):
    info = tmp_path / "meminfo"
    info.write_text("MemTotal: 1000 kB\nMemFree: 20 kB\nMemAvailable: 350 kB\n")
    assert guard.memory_used_percent(info) == 65


def test_guard_refuses_to_launch_above_threshold(monkeypatch):
    monkeypatch.setenv("SUBGOAL_MEMORY_STOP_PERCENT", "65")
    monkeypatch.setattr(guard, "memory_used_percent", lambda: 70)
    spawn = Mock()
    monkeypatch.setattr(guard.subprocess, "Popen", spawn)
    assert guard.main(["mock-command"]) == 75
    spawn.assert_not_called()


def test_guard_stops_its_workers_on_memory_pressure(monkeypatch):
    monkeypatch.setenv("SUBGOAL_MEMORY_STOP_PERCENT", "65")
    monkeypatch.setattr(guard, "memory_used_percent", Mock(side_effect=[40, 66]))
    child = Mock()
    child.wait.side_effect = subprocess.TimeoutExpired("mock", 0.25)
    child.poll.return_value = None
    monkeypatch.setattr(guard.subprocess, "Popen", Mock(return_value=child))
    monkeypatch.setattr(guard.signal, "signal", Mock())
    stop = Mock()
    monkeypatch.setattr(guard, "stop_workers", stop)
    assert guard.main(["mock-command"]) == 75
    stop.assert_called_once_with(child)
