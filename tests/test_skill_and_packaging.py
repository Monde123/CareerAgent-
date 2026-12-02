"""Isolated Worst / Middle / Best case tests for public packaging, docs, and career-agent skill."""
from __future__ import annotations

import importlib
import importlib.util
import json
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SKILL_DIR = REPO_ROOT / "skills" / "career-agent"
RUNNER_PATH = SKILL_DIR / "scripts" / "run_career_plan.py"
INSTALLER_PATH = SKILL_DIR / "scripts" / "install_skill.py"


def _load_module(name: str, file_path: Path):
    spec = importlib.util.spec_from_file_location(name, file_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.worst_case
class TestSkillAndPackagingWorstCase:
    def test_pyproject_skill_manifest_and_governance_files_valid(self):
        pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        assert pyproject["project"]["name"] == "career-agent"
        assert "tests*" not in pyproject["tool"]["setuptools"]["packages"]["find"].get("include", [])
        scripts = pyproject["project"]["scripts"]
        for script_name, target in scripts.items():
            mod_name, attr_name = target.split(":", 1)
            mod = importlib.import_module(mod_name)
            assert callable(getattr(mod, attr_name)), f"Broken script target for {script_name}"

        manifest = json.loads((REPO_ROOT / ".agents" / "skills.json").read_text(encoding="utf-8"))
        entries = manifest["entries"]
        assert any((REPO_ROOT / entry["path"] / "career-agent" / "SKILL.md").is_file() for entry in entries)

        skill_md = (SKILL_DIR / "SKILL.md").read_text(encoding="utf-8")
        assert skill_md.startswith("---\n")
        assert "name: career-agent" in skill_md
        assert "description:" in skill_md

        for doc_name in ("LICENSE", "README.md", "CONTRIBUTING.md", "SECURITY.md"):
            content = (REPO_ROOT / doc_name).read_text(encoding="utf-8").strip()
            assert len(content) > 50, f"{doc_name} is missing or too short"

    def test_runner_rejects_missing_corrupt_binary_and_missing_required_flags(self, tmp_path, capsys, monkeypatch):
        runner = _load_module("run_career_plan_worst", RUNNER_PATH)

        # Missing profile
        rc = runner.run_cli(["--profile", str(tmp_path / "missing.json"), "--mock"])
        assert rc == 1
        assert "error" in json.loads(capsys.readouterr().err)

        # Non-object JSON profile
        bad_profile = tmp_path / "list.json"
        bad_profile.write_text("[1, 2, 3]", encoding="utf-8")
        rc = runner.run_cli(["--profile", str(bad_profile), "--mock"])
        assert rc == 1
        assert "error" in json.loads(capsys.readouterr().err)

        # Binary PDF CV blocked cleanly
        pdf_cv = tmp_path / "cv.pdf"
        pdf_cv.write_bytes(b"%PDF-1.5 fake")
        rc = runner.run_cli(["--mode", "cv-audit", "--cv", str(pdf_cv), "--mock"])
        assert rc == 1
        assert "PDF" in json.loads(capsys.readouterr().err)["error"]

        # Missing --role / --cert / invalid --hours
        sample_profile = SKILL_DIR / "examples" / "sample_profile.json"
        assert runner.run_cli(["--mode", "roadmap", "--profile", str(sample_profile), "--mock"]) == 1
        capsys.readouterr()
        assert runner.run_cli(["--mode", "cert-cost", "--mock"]) == 1
        capsys.readouterr()
        assert runner.run_cli(["--mode", "roadmap", "--profile", str(sample_profile), "--role", "Analyst", "--hours", "0", "--mock"]) == 1
        capsys.readouterr()

        # --mock must force offline mock even if API env keys exist
        monkeypatch.setenv("GEMINI_API_KEY", "should-be-ignored")
        monkeypatch.setenv("TAVILY_API_KEY", "should-be-ignored")
        rc_mock = runner.run_cli(["--mode", "pipeline", "--profile", str(sample_profile), "--mock"])
        assert rc_mock == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["meta"]["ai_is_mock"] is True
        assert payload["meta"]["search_is_mock"] is True

    def test_installer_refuses_self_overwrite_and_existing_dest_without_force(self, tmp_path):
        installer = _load_module("install_skill_worst", INSTALLER_PATH)

        with pytest.raises(ValueError, match="identical"):
            installer.install_skill(target_root=REPO_ROOT / "skills")

        dest = tmp_path / "skills_parent"
        existing = dest / "career-agent"
        existing.mkdir(parents=True)
        sentinel = existing / "keep.txt"
        sentinel.write_text("important", encoding="utf-8")

        with pytest.raises(FileExistsError):
            installer.install_skill(target_root=dest, force=False)
        assert sentinel.read_text(encoding="utf-8") == "important"


@pytest.mark.middle_case
class TestSkillAndPackagingMiddleCase:
    def test_installer_dry_run_then_install_and_force_reinstall(self, tmp_path):
        installer = _load_module("install_skill_mid", INSTALLER_PATH)
        target_parent = tmp_path / "agent_skills"

        dry_dest = installer.install_skill(target_root=target_parent, dry_run=True)
        assert not dry_dest.exists()

        installed_dest = installer.install_skill(target_root=target_parent)
        assert (installed_dest / "SKILL.md").is_file()
        assert (installed_dest / "scripts" / "run_career_plan.py").is_file()
        assert (installed_dest / "examples" / "sample_profile.json").is_file()
        assert (installed_dest / "references" / "schemas_and_env.md").is_file()
        assert not list(installed_dest.rglob("__pycache__"))

        stale_file = installed_dest / "stale.txt"
        stale_file.write_text("old", encoding="utf-8")
        installer.install_skill(target_root=target_parent, force=True)
        assert not stale_file.exists()
        assert (installed_dest / "SKILL.md").is_file()

    def test_runner_single_role_modes_cv_audit_and_cert_cost(self, tmp_path, capsys):
        runner = _load_module("run_career_plan_mid", RUNNER_PATH)
        cv_txt = tmp_path / "cv.txt"
        cv_txt.write_text("2024 Intern: Python, SQL, Docker", encoding="utf-8")

        rc1 = runner.run_cli(
            [
                "--mode",
                "cv-audit",
                "--profile",
                str(SKILL_DIR / "examples" / "sample_profile.json"),
                "--cv",
                str(cv_txt),
                "--mock",
            ]
        )
        assert rc1 == 0
        out1 = json.loads(capsys.readouterr().out)
        assert "Docker" in out1["profile"]["skills"]

        rc2 = runner.run_cli(
            [
                "--mode",
                "cert-cost",
                "--cert",
                "dbt Analytics Engineering Certification",
                "--budget",
                "250",
                "--mock",
            ]
        )
        assert rc2 == 0
        out2 = json.loads(capsys.readouterr().out)
        assert out2["is_mock"] is True
        assert out2["status"] == "mock"


@pytest.mark.best_case
class TestSkillAndPackagingBestCase:
    def test_runner_subprocess_pipeline_saves_atomic_output_cleanly(self, tmp_path):
        out_path = tmp_path / "out" / "plan.json"
        proc = subprocess.run(
            [
                sys.executable,
                str(RUNNER_PATH),
                "--profile",
                str(SKILL_DIR / "examples" / "sample_profile.json"),
                "--mode",
                "pipeline",
                "--mock",
                "--output",
                str(out_path),
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        stdout_json = json.loads(proc.stdout)
        saved_json = json.loads(out_path.read_text(encoding="utf-8"))
        assert stdout_json == saved_json
        assert saved_json["chosen_role"]
        assert len(saved_json["roadmap"]["milestones"]) >= 1
        assert saved_json["generated_cv"] is not None
