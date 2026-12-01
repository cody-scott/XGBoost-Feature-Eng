#!/usr/bin/env python3
"""Build index.html (standalone, for GitHub Pages / local use) from src/page.html.

src/page.html holds the page *content* (title, links, body markup, scripts) without a
document skeleton, which is the form claude.ai artifacts expect. This script wraps it
in a full HTML document so the same source also works as a static site.
"""
from pathlib import Path

ROOT = Path(__file__).parent
src = (ROOT / "src" / "page.html").read_text(encoding="utf-8")
split_at = src.index('<div class="topbar">')
head, body = src[:split_at].strip(), src[split_at:].strip()

doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
{head}
</head>
<body>
{body}
</body>
</html>
"""
(ROOT / "index.html").write_text(doc, encoding="utf-8")
print("wrote index.html")
