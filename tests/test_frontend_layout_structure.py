"""Keep the dataset workspace and admin controls in separate DOM sections."""

from html.parser import HTMLParser
from pathlib import Path


class _ElementTree(HTMLParser):
    VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source", "track", "wbr"}

    def __init__(self):
        super().__init__()
        self.stack = []
        self.ancestors = {}
        self.duplicates = set()

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        element_id = attrs.get("id")
        if element_id:
            if element_id in self.ancestors:
                self.duplicates.add(element_id)
            self.ancestors[element_id] = tuple(item[1] for item in self.stack if item[1])
        if tag not in self.VOID:
            self.stack.append((tag, element_id))

    def handle_endtag(self, tag):
        for index in range(len(self.stack) - 1, -1, -1):
            if self.stack[index][0] == tag:
                del self.stack[index:]
                return


def test_editor_and_admin_controls_have_distinct_parents():
    html = (Path(__file__).parents[1] / "frontend" / "index.html").read_text(encoding="utf-8")
    tree = _ElementTree()
    tree.feed(html)

    assert not tree.duplicates
    assert "editor-view" in tree.ancestors["editor-panel-precomputed"]
    assert "editor-view" in tree.ancestors["editor-panel-live"]
    assert "editor-panel-live" in tree.ancestors["live-db-total-articles"]
    assert "admin-view" in tree.ancestors["admin-dashboard"]
    assert "admin-view" in tree.ancestors["create-dataset-form-card"]
    assert "admin-view" in tree.ancestors["create-live-dataset-form-card"]
    assert "editor-view" not in tree.ancestors["admin-view"]
