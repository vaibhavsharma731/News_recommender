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


def test_live_recommendations_have_a_separate_workspace():
    html = (Path(__file__).parents[1] / "frontend" / "index.html").read_text(encoding="utf-8")
    tree = _ElementTree()
    tree.feed(html)
    parents = tree.ancestors

    assert parents["role-btn-live"] == parents["role-btn-reader"] == parents["role-btn-v2c"]
    assert parents["live-view"] == parents["reader-view"] == parents["v2c-view"]
    for control in ("hybrid-lab-dataset-select", "live-picker", "live-top-k", "live-run", "live-results"):
        assert "live-view" in parents[control]
    for control in ("precomp-picker", "top-k-slider", "use-diversity"):
        assert "reader-view" in parents[control]
    assert "tab-hybrid-lab" not in parents


def test_pipeline_walkthrough_is_below_overview_activity():
    html = (Path(__file__).parents[1] / "frontend" / "index.html").read_text(encoding="utf-8")
    tree = _ElementTree()
    tree.feed(html)
    assert "overview-view" in tree.ancestors["pipeline-walkthrough"]
    assert html.index('class="home-activity-grid"') < html.index('id="pipeline-walkthrough"')
    assert html.index('src="/js/pipeline_guide.js"') < html.index('src="/js/overview.js"')
    assert 'href="/css/pipeline_guide.css"' in html
