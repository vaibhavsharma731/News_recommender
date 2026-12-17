"""Keep the dataset workspace and admin controls in separate DOM sections."""

from html.parser import HTMLParser
from pathlib import Path


class _ElementTree(HTMLParser):
    VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source", "track", "wbr"}

    def __init__(self):
        super().__init__()
        self.stack = []
        self.ancestors = {}
        self.attributes = {}
        self.labels = {}
        self.duplicates = set()

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        element_id = attrs.get("id")
        if element_id:
            if element_id in self.ancestors:
                self.duplicates.add(element_id)
            self.ancestors[element_id] = tuple(item[1] for item in self.stack if item[1])
            self.attributes[element_id] = attrs
        if tag not in self.VOID:
            self.stack.append((tag, element_id))

    def handle_data(self, data):
        if self.stack and self.stack[-1][0] == "button" and data.strip():
            self.labels[self.stack[-1][1]] = data.strip()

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


def test_precompute_live_v2c_and_search_have_separate_workspaces():
    html = (Path(__file__).parents[1] / "frontend" / "index.html").read_text(encoding="utf-8")
    tree = _ElementTree()
    tree.feed(html)
    parents = tree.ancestors

    for button, view in (
        ("role-btn-reader", "reader-view"),
        ("role-btn-live", "live-view"),
        ("role-btn-v2c", "v2c-view"),
        ("nav-btn-search", "search-view"),
    ):
        assert parents[button] == parents["nav-btn-overview"]
        assert parents[view] == parents["overview-view"]
        assert tree.attributes[button]["aria-controls"] == view
        assert "role-view" in tree.attributes[view]["class"].split()
    assert tree.labels["role-btn-reader"] == "Precompute"
    assert tree.labels["nav-btn-search"] == "Search"
    assert "Recommend" not in tree.labels.values()
    for control in ("hybrid-lab-dataset-select", "live-picker", "live-top-k", "live-run", "live-results"):
        assert "live-view" in parents[control]
    for control in ("precomp-picker", "top-k-slider", "use-diversity"):
        assert "reader-view" in parents[control]
    for control in ("search-query-input", "search-dataset-select", "search-results-grid", "randomizer-feed"):
        assert "search-view" in parents[control]
    assert "tab-hybrid-lab" not in parents


def test_pipeline_walkthrough_is_below_overview_activity():
    html = (Path(__file__).parents[1] / "frontend" / "index.html").read_text(encoding="utf-8")
    tree = _ElementTree()
    tree.feed(html)
    assert "overview-view" in tree.ancestors["pipeline-walkthrough"]
    assert html.index('class="home-activity-grid"') < html.index('id="pipeline-walkthrough"')
    assert html.index('src="/js/pipeline_guide.js"') < html.index('src="/js/overview.js"')
    assert 'href="/css/pipeline_guide.css"' in html
