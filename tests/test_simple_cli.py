"""Isolated worst/middle/best case tests for the short `career` CLI."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from career_agent.simple_cli import main


@pytest.mark.worst_case
def test_simple_cli_missing_cv_or_config_returns_nonzero(tmp_path: Path, capsys):
    rc = main(["audit", str(tmp_path / "missing_cv.txt"), "--mock"])
    assert rc == 1
    err = capsys.readouterr().err.lower()
    assert "not found" in err or "introuvable" in err

    rc_cfg = main(["Data Analyst", "--config", str(tmp_path / "missing.json"), "--mock"])
    assert rc_cfg == 1


@pytest.mark.middle_case
def test_simple_cli_target_shorthand_and_auto_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "career_agent.config.json").write_text(
        json.dumps({"audits": {"allowed_cv_tones": ["concise"]}}),
        encoding="utf-8",
    )
    out_file = tmp_path / "plan.json"
    rc = main(["Data Analyst", "--skills", "Python,SQL", "--tone", "concise", "--mock", "--out", str(out_file)])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["profile"]["career_goal"] == "Data Analyst"
    assert payload["profile"]["skills"] == ["Python", "SQL"]
    assert out_file.is_file()


@pytest.mark.best_case
def test_simple_cli_subcommands_and_module_entrypoint(tmp_path: Path, capsys):
    cv_path = tmp_path / "cv.txt"
    cv_path.write_text("2024-2026: Python and SQL data pipelines.", encoding="utf-8")

    assert main(["jobs", "Data Analyst", "--location", "Remote", "--mock"]) == 0
    jobs_out = json.loads(capsys.readouterr().out)
    assert jobs_out["status"] == "mock"

    assert main(["audit", str(cv_path), "--mock"]) == 0
    audit_out = json.loads(capsys.readouterr().out)
    assert isinstance(audit_out, list)

    assert main(["roadmap", "Analytics Engineer", "--hours", "10", "--mock"]) == 0
    road_out = json.loads(capsys.readouterr().out)
    assert road_out["total_hours_per_week"] == 10

    assert main(["cert", "dbt Certification", "--budget", "250", "--mock"]) == 0
    cert_out = json.loads(capsys.readouterr().out)
    assert cert_out["status"] == "mock"

    assert main(["cv", "Data Analyst", "--mock"]) == 0
    cv_out = json.loads(capsys.readouterr().out)
    assert "cv_text" in cv_out

    repo_root = Path(__file__).resolve().parents[1]
    proc = subprocess.run(
        [sys.executable, "-m", "career_agent", "Data Analyst", "--mock"],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    mod_out = json.loads(proc.stdout)
    assert mod_out["profile"]["career_goal"] == "Data Analyst"
