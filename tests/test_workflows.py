"""CI supply chain: every third-party GitHub Action is pinned to a full commit SHA."""
import re
from pathlib import Path

WORKFLOWS = sorted((Path(__file__).parent.parent / ".github" / "workflows").glob("*.yml"))
USES = re.compile(r"^\s*-?\s*uses:\s*(\S+)(.*)$")
PINNED = re.compile(r"^[\w.-]+/[\w./-]+@[0-9a-f]{40}$")
VERSION_COMMENT = re.compile(r"#\s*v\d+(\.\d+)*")


def uses_lines():
    for path in WORKFLOWS:
        for line in path.read_text(encoding="utf-8").splitlines():
            match = USES.match(line)
            if match and not match.group(1).startswith("./"):
                yield path.name, match.group(1), match.group(2)


def test_there_are_workflows_to_check():
    assert WORKFLOWS and list(uses_lines())


def test_every_action_is_pinned_to_a_full_sha_with_a_version_comment():
    for name, action, rest in uses_lines():
        assert PINNED.match(action), f"{name}: {action} is not pinned to a 40-character commit SHA"
        assert VERSION_COMMENT.search(rest), f"{name}: {action} needs a trailing '# vX.Y.Z' comment"
