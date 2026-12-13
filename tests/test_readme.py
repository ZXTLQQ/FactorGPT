from __future__ import annotations

import re
from pathlib import Path


def test_readme_is_english_and_local_links_exist() -> None:
    root = Path(__file__).resolve().parents[1]
    readme = (root / "README.md").read_text(encoding="utf-8")
    assert not re.search(r"[\u4e00-\u9fff]", readme)

    links = re.findall(r"!?\[[^]]*\]\(([^)]+)\)", readme)
    local_links = {
        link.split("#", maxsplit=1)[0]
        for link in links
        if not link.startswith(("http://", "https://", "#"))
    }
    assert {"docs/assets/architecture.png", "docs/assets/synthetic_demo.png"} <= local_links
    for link in local_links:
        target = root / link
        assert target.exists(), link
        if target.is_file():
            assert target.stat().st_size > 0, link
