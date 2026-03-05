"""Tests for ProceduralMemory (SQLite backend)."""

import pytest

from agentic_memory.procedural.sqlite_backend import SQLiteProceduralBackend


STEPS_A = [
    {"tool": "search", "input": "error code 401", "output": "Authentication issue"},
    {"tool": "read_file", "input": "auth.py", "output": "Token expiry bug found"},
    {"tool": "write_file", "input": "auth.py", "output": "Fixed"},
]


@pytest.fixture
def backend(tmp_path):
    return SQLiteProceduralBackend(db_path=str(tmp_path / "test_proc.db"))


def test_save_and_count(backend):
    assert backend.count() == 0
    proc = backend.save_procedure("debugging", STEPS_A)
    assert proc.procedure_id
    assert backend.count() == 1


def test_success_count_initialized(backend):
    proc = backend.save_procedure("debugging", STEPS_A, success=True)
    procs = backend.get_all_procedures()
    assert procs[0].success_count == 1
    assert procs[0].failure_count == 0


def test_failure_count_initialized(backend):
    proc = backend.save_procedure("debugging", STEPS_A, success=False)
    procs = backend.get_all_procedures()
    assert procs[0].success_count == 0
    assert procs[0].failure_count == 1


def test_get_best_procedure(backend):
    # Save two procedures for same task_type with different success rates
    backend.save_procedure("debugging", STEPS_A, success=True)
    proc2 = backend.save_procedure("debugging", STEPS_A, success=True)
    backend.update_outcome(proc2.procedure_id, success=True)  # proc2: 2 successes

    backend.save_procedure("writing", [{"tool": "write", "input": "doc.md", "output": "done"}], success=True)

    best = backend.get_best_procedure("debugging")
    assert best is not None
    assert best.task_type == "debugging"


def test_get_best_procedure_missing(backend):
    result = backend.get_best_procedure("nonexistent_task_type")
    assert result is None


def test_update_outcome_success(backend):
    proc = backend.save_procedure("debugging", STEPS_A, success=True)
    backend.update_outcome(proc.procedure_id, success=True)
    procs = backend.get_all_procedures()
    assert procs[0].success_count == 2


def test_update_outcome_failure(backend):
    proc = backend.save_procedure("debugging", STEPS_A, success=True)
    backend.update_outcome(proc.procedure_id, success=False)
    procs = backend.get_all_procedures()
    assert procs[0].failure_count == 1


def test_success_rate_property(backend):
    proc = backend.save_procedure("debugging", STEPS_A)
    backend.update_outcome(proc.procedure_id, success=True)
    backend.update_outcome(proc.procedure_id, success=False)
    procs = backend.get_all_procedures()
    # 2 success, 1 failure = 66.7%
    assert abs(procs[0].success_rate - 2/3) < 0.01


def test_delete_procedure(backend):
    proc = backend.save_procedure("debugging", STEPS_A)
    deleted = backend.delete_procedure(proc.procedure_id)
    assert deleted is True
    assert backend.count() == 0


def test_clear(backend):
    backend.save_procedure("debugging", STEPS_A)
    backend.save_procedure("writing", [])
    backend.clear()
    assert backend.count() == 0


def test_steps_roundtrip(backend):
    backend.save_procedure("debugging", STEPS_A)
    procs = backend.get_all_procedures()
    assert procs[0].steps == STEPS_A
