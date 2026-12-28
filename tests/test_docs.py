"""The learning path and the code point at each other; keep both sides true."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
COURSE = ROOT / "docs" / "LEARNING_PATH.md"
_ENTRY = re.compile(r"^- \[`(?P<file>[^`]+)`\]\(\.\./(?P<link>[^)]+)\)(?P<names>.*)$")


def _course_entries() -> list[tuple[int, str, list[str]]]:
    """Return (stage, file, names) for each "In our code" line of the course."""
    entries = []
    stage = -1
    for line in COURSE.read_text().splitlines():
        if heading := re.match(r"### Stage (\d+):", line):
            stage = int(heading[1])
        elif entry := _ENTRY.match(line):
            assert entry["file"] == entry["link"]
            names = re.findall(r"`([^`]+)`", entry["names"])
            entries.append((stage, entry["file"], names))
    return entries


def test_course_names_only_code_that_exists() -> None:
    entries = _course_entries()
    assert {stage for stage, _, _ in entries} == set(range(11))
    missing = [
        f"Stage {stage}: {file} {name}"
        for stage, file, names in entries
        for name in names
        if not re.search(
            rf"^(?:(?:async )?def|class) {name}\b|^{name}\b.*=",
            (ROOT / file).read_text(),
            re.MULTILINE,
        )
    ]
    assert missing == []


def test_each_source_file_names_the_stage_that_introduces_it() -> None:
    first_stage: dict[str, int] = {}
    for stage, file, _ in _course_entries():
        first_stage.setdefault(file, stage)
    sources = [*ROOT.glob("agent/*.py"), *ROOT.glob("*.py"), *ROOT.glob("evals/*.py")]
    for source in sources:
        if source.name == "__init__.py":
            continue
        file = str(source.relative_to(ROOT))
        assert file in first_stage, f"{file} is not in the learning path"
        note = f"Learning path: Stage {first_stage[file]} (docs/LEARNING_PATH.md)."
        assert note in source.read_text(), f"{file} should say: {note}"


def test_links_between_the_guides_work() -> None:
    for doc in (COURSE, ROOT / "docs" / "ROADMAP.md"):
        prose = re.sub(r"```.*?```", "", doc.read_text(), flags=re.DOTALL)
        for link in re.findall(r"\]\((?!http)([^)]+)\)", prose):
            path, _, anchor = link.partition("#")
            target = doc.parent / path if path else doc
            assert target.exists(), f"{doc.name}: {link}"
            headings = re.findall(r"^#+ (.+)$", target.read_text(), re.MULTILINE)
            slugs = {
                re.sub(r"[^\w\- ]", "", heading.lower()).replace(" ", "-")
                for heading in headings
            }
            assert not anchor or anchor in slugs, f"{doc.name}: {link}"
