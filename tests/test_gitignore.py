"""Files that hold secrets or packed copies of the code must never be committable by accident."""
import os
import subprocess

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.mark.parametrize("path", [".env", "secrets.toml", ".streamlit/secrets.toml", "repomix-output.xml",
                                  "repomix-output.md", "resumes_real/labels.csv", "venv/pyvenv.cfg"])
def test_git_ignores_it(path):
    assert subprocess.run(["git", "check-ignore", "-q", path], cwd=ROOT).returncode == 0, f"{path} is not ignored"
