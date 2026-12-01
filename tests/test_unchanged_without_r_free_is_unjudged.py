"""A run that changed nothing while a required R-free went unmeasured is
unjudged (exit 3), not unchanged; the run id names no character a
filesystem refuses."""
import pathlib
from depverdict import endtoend


def _out(unmeasured):
    return {"verdict": endtoend.UNCHANGED,
            "local_loop": {"ran": True, "stop_reason": "routes_exhausted",
                           "model_changed": False, "cycles_accepted": 0,
                           "operations_failed": [],
                           "r_free_not_measured": unmeasured}}


def test_unmeasured_r_free_makes_an_unchanged_run_unjudged() -> None:
    out = endtoend._with_status(_out([{"model": "in.cif"}]))
    assert out["execution"] == "unjudged", out
    assert out["exit"] == 3, out


def test_a_measured_unchanged_run_is_still_completed() -> None:
    out = endtoend._with_status(_out([]))
    assert out["execution"] == "completed", out
    assert out["exit"] == 0, out


def test_the_run_id_is_built_without_a_colon() -> None:
    src = (pathlib.Path(endtoend.__file__).parent / "orchestrate"
           / "driver.py").read_text()
    line = [x for x in src.splitlines() if x.strip().startswith("run_id = ")]
    assert len(line) == 1 and "_now()" not in line[0], line
    assert '"%Y%m%dT%H%M%S"' in line[0], line
