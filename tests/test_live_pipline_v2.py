"""V2 rules plus an opt-in database/HTTP lifecycle in an empty local test DB."""
import os
import re
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import config
from live_pipline_v2 import DIM
from live_pipline_v2.clustering import assign, rebuild
from live_pipline_v2.controls import Controls
from live_pipline_v2.evidence import features, posting_keys
from live_pipline_v2.ingestion import cursor, import_live, process, recipe, verify_worker, writer
from live_pipline_v2.ranking import rank, score
from live_pipline_v2.retrieval import recommend
from live_pipline_v2.routes import register
from live_pipline_v2.storage import activate, init, prepare, publish, status, withdraw

NOW = datetime(2025, 3, 3, tzinfo=timezone.utc)
URL = "/api/live_pipline_v2/recommend"


def item(key, title, **kwargs):
    return dict(id=key, title=title, date=NOW, embedding=np.ones(DIM), **kwargs)


def sample(key, title, **kwargs):
    return dict(id=key, title=title, published=NOW, cosine=.88, section="", url="",
                evidence=features(title, **kwargs))


def test_studio_freshness_only_decides_close_matches():
    source = sample("source", "Court hears petition 123/2014 on road repair")
    older = sample("older", "Court records petition 123/2014 on road repair")
    newer = sample("newer", "Court resolves petition 123/2014 on road repair")
    newer["published"] += timedelta(days=365)
    newer["cosine"] = older["cosine"] - .005

    def results(**options):
        return rank(source, [older, newer], 2, **options)[0]

    recent, prior = results(prefer_recent=True)
    assert [recent["id"], prior["id"]] == ["newer", "older"]
    assert recent["reasons"]["weights"]["freshness"] == .01
    assert prior["reasons"]["weights"]["freshness"] == .005
    assert prior["reasons"]["freshness_age_days"] == 365
    assert sum(prior["reasons"]["weights"].values()) == pytest.approx(prior["score"], abs=1e-6)
    off = results(prefer_recent=True, controls=Controls(freshness=False))
    assert off[0]["id"] == "older"
    assert all("freshness" not in r["reasons"]["weights"] for r in off)
    assert results()[0]["reasons"]["weights"]["freshness"] == .10

    newer["cosine"] = older["cosine"] - .04
    assert results(prefer_recent=True)[0]["id"] == "older"


@pytest.mark.parametrize("a,b", [
    ("AP EAMCET 2025 answer key", "AP EAPCET 2024 answer key"),
    ("JEE main 2025 first round", "JEE advanced 2025 first round"),
    ("NEET UG exam 2025", "NEET PG paper 2025"),
    ("Bihar elections 2025 campaign", "Bihar assembly polls 2020 results"),
    ("Bihar assembly election results 2025", "Bihar Lok Sabha election results 2025"),
    ("Court hears FIR 123/2025", "Court hears FIR 125/2025"),
    ("Tata Q1 FY25 income", "Tata Q2 FY2025 earnings"),
    ("CBSE Class 10 2025 schedule", "CBSE 12th 2025 schedule"),
    ("UP Board Class 10 results 2025", "UP Board 12th results 2025"),
    ("UP Board 10th 12th 2024 results", "UP Board Class 10 2025 results"),
    ("Andhra Pradesh assembly elections 2024", "Arunachal Pradesh assembly elections 2024"),
    ("IPL RR vs GT playing XI", "IPL GT vs PBKS playing XI"),
])
def test_conflicting_identifiers_veto_even_dense_link(a, b):
    assert score(sample("a", a, links=["b"]), sample("b", b))[1] == "conflict"


def test_keys_are_bounded_and_aliases_match():
    many = [{"label": "person", "entity_key": f"name{i}"} for i in range(50)]
    a = sample("a", "AP EAPCET 2025 application process for students", entities=many)
    b = sample("b", "AP EAMCET 2025 latest date for hall tickets")
    assert len(posting_keys(a["evidence"])) <= 14
    assert len(a["evidence"]["names"]) == 8
    assert score(a, b)[0][1]["event_keys"] == ["exam:ap eamcet:2025"]


@pytest.mark.parametrize("left,right", [
    ("UP Board roll numbers 2024", "UP Board 10th 12th results 2024"),
    ("CBSE 10th and 12th hall tickets", "CBSE Class 12 hall tickets"),
    ("CBSE hall tickets on May 10", "CBSE Class 12 hall tickets"),
    ("CBSE hall tickets on 10th May", "CBSE Class 12 hall tickets"),
    ("CBSE hall tickets on May 10th", "CBSE Class 12 hall tickets"),
    ("IPL CSK vs MI preview", "IPL MI vs CSK preview and prediction"),
])
def test_compatible_partial_identifiers(left, right):
    assert score(sample("a", left), sample("b", right))[1] is None


def test_summary_paraphrase_expires():
    a = sample("a", "Utilities shut down overnight", description="Cyclone leaves coastal villages dark")
    b = sample("b", "Repairs start at dawn", description="Power restored to coastal villages after cyclone")
    b["cosine"] = .77
    assert score(a, b)[0][1]["support_terms"] == ["coastal", "cyclone", "village"]
    b["published"] -= timedelta(days=3)
    assert score(a, b)[1] == "weak_evidence"


def test_distinct_market_sessions():
    a = sample("a", "Stock market highlights today Nifty falls")
    b = sample("b", "Stock market live Nifty rises")
    assert score(a, b)[0]
    b["published"] -= timedelta(days=8)
    assert score(a, b)[1] == "recurring_bulletin"
    a["evidence"]["links"].append("b")
    assert score(a, b)[0]


@pytest.mark.parametrize("headline", ["Weather forecast", "Bus accident", "Fire breaks out"])
def test_recurring_incidents(headline):
    a = sample("a", headline + " in Delhi")
    b = sample("b", headline + " in Mumbai")
    b["published"] -= timedelta(days=7)
    assert score(a, b)[0]
    b["published"] -= timedelta(seconds=1)
    assert score(a, b)[1] == "recurring_bulletin"


def test_old_match_requires_lasting_support():
    a = sample("a", "Airport terminals close")
    b = sample("b", "Airport terminals reopen")
    b["published"] -= timedelta(days=100)
    assert score(a, b)[1] == "stale_evidence"
    b["evidence"]["links"].append(a["id"])
    assert score(a, b)[0]


def test_expired_pool_checkout_skips_query(monkeypatch):
    from contextlib import nullcontext
    from live_pipline_v2 import routes

    monkeypatch.setattr(routes, "cursor", lambda engine: nullcontext(None))
    monkeypatch.setattr(routes, "recommend", lambda *args: pytest.fail("Ran expired lookup"))
    with pytest.raises(routes.Unavailable, match="checkout"):
        routes._lookup("a", 5, routes.monotonic() - 1)


def test_http_benchmark_counts_failures(monkeypatch):
    from live_pipline_v2 import benchmark

    class Local:
        def __init__(self, host, port, timeout):
            assert host == "127.0.0.1" and port == 8030

        def request(self, method, path):
            assert method == "GET"
            self.status = 200 if path.endswith("article_id=a%26b") else 503

        def getresponse(self):
            return self

        def read(self):
            return b'{"article_id":"a&b","results":[],"considered":3}'

        def close(self):
            pass

    monkeypatch.setattr(benchmark, "queries", lambda *_: ["a&b", "bad"])
    monkeypatch.setattr(benchmark, "HTTPConnection", Local)
    report = benchmark.measure(None, 2, 1, 0, 8030)
    assert report["successful_within_500ms"] == 1
    assert report["empty"] == 1 and report["errors"] == {"HTTP 503": 1}
    with pytest.raises(ValueError):
        benchmark.measure(None, loopback_port=-1)


def test_person_alone_is_weak_and_editorial_links_can_rescue_paraphrase():
    name = [{"label": "person", "entity_key": "Test Person"}]
    a = sample("1", "Budget proposal faces resistance", entities=name)
    b = sample("2", "Wedding pictures emerge", entities=name)
    b["cosine"] = .43
    assert score(a, b)[1] == "weak_evidence"
    a["evidence"]["links"].append("2")
    assert score(a, b)[0][1]["editorial_link"]


def test_repeated_deadline_and_plural_lexical_match():
    a = sample("a", "JEE Main 2025 application ends today")
    b = sample("b", "JEE Main 2025 last date for registration")
    b["published"] -= timedelta(days=9)
    assert score(a, b)[1] == "repeated_deadline"
    assert "t:payment" in posting_keys(features("Lenders extend payments"))
    assert "t:payment" in posting_keys(features("Lenders amend payment schedule"))


def test_order_dedup_and_short_list():
    a = sample("a", "City council debates road plans")
    b = sample("b", "Council rejects road plans")
    c = sample("c", "Council rejects road plans!")
    d = sample("d", "City council debates road plans")
    e = sample("e", "Travelling across oceans")
    first = rank(a, [b, c, d, e], 5)
    assert first == rank(a, [d, e, c, b], 5)
    assert [r["id"] for r in first[0]] == ["b"]
    assert first[1] == {"duplicate": 2, "weak_evidence": 1}


@pytest.mark.parametrize("invalid", [
    {"embedding": [1.]}, {"embedding": np.zeros(DIM)}, {"embedding": [np.nan] * DIM},
    {"date": NOW.replace(tzinfo=None)}, {"title": " "}, {"id": ""},
])
def test_validate_prepared_rows(invalid):
    with pytest.raises(ValueError):
        prepare({**item("1", "Some title"), **invalid})


def test_worker_mismatch(monkeypatch):
    monkeypatch.setattr("src.model_registry.verify_remote_worker",
                        lambda *args, **kwargs: {"worker_role": "live", "embed_model": "wrong"})
    with pytest.raises(ValueError, match="embed_model"):
        verify_worker(SimpleNamespace(base_url="http://localhost"))


def test_opt_in_only(monkeypatch):
    monkeypatch.delenv("NEWSREC_LIVE_V2_ENABLED", raising=False)
    app = FastAPI()
    register(app)
    assert TestClient(app).get(URL).status_code == 404
    monkeypatch.setenv("NEWSREC_LIVE_V2_ENABLED", "1")
    register(app)
    assert TestClient(app).get(URL, params={"article_id": "x", "top_k": 21}).status_code == 422


def test_timeout_does_not_release_occupied_slot(monkeypatch):
    from threading import BoundedSemaphore, Event
    from live_pipline_v2 import routes

    started, finish = Event(), Event()
    slots = BoundedSemaphore(1)

    def slow(*args):
        started.set()
        finish.wait(5)

    monkeypatch.setattr(routes, "engine", object())
    monkeypatch.setattr(routes, "_capacity", slots)
    monkeypatch.setattr(routes, "LOOKUP_SECONDS", .05)
    monkeypatch.setattr(routes, "_lookup", slow)
    app = FastAPI()
    app.include_router(routes.router)
    try:
        with TestClient(app) as client:
            assert client.get(URL, params={"article_id": "a"}).status_code == 503
            assert started.wait(1)
            assert not slots.acquire(blocking=False)
            assert client.get(URL, params={"article_id": "b"}).status_code == 503
    finally:
        finish.set()
        assert slots.acquire(timeout=2)


def cluster_row(key, title="Chennai council road repair funding", day=0, **kwargs):
    row = sample(key, title, **kwargs)
    row.update(embedding=np.ones(DIM), published=NOW + timedelta(days=day))
    return row


def test_clusters_guard_against_recurrence_and_conflicts():
    pairs = [
        [cluster_row("a", "CBSE class 10 exam schedule and guidelines"),
         cluster_row("b", "CBSE class 12 exam schedule and guidelines")],
        [cluster_row("a", "Stock market live sensex nifty trading"),
         cluster_row("b", "Stock market today sensex nifty trading", 4)],
        [cluster_row("a"), cluster_row("b", day=91)],
        [cluster_row("a", "Chennai roads", entities=[dict(label="person", surface="ABC")]),
         cluster_row("b", "Chennai floods", entities=[dict(label="person", surface="ABC")])],
    ]
    for pair in pairs:
        assert assign(pair, "b")["a"]
        for mode in ("c", "d"):
            assert assign(pair, mode) == {"a": (), "b": ()}
    a, b = pairs[0]
    a["clusters"] = b["clusters"] = ["~v1:b:e:example"]
    assert score(a, b)[1] == "conflict"


def test_event_needs_independent_evidence_and_narratives_span_events():
    plain = [cluster_row(k, "Chennai bridge") for k in "ab"]
    assert not assign(plain, "c")["a"]
    named = [cluster_row(k, "Chennai bridge", entities=[dict(label="district", surface="Chennai")])
             for k in "ab"]
    assert assign(named, "c")["a"]
    rows = [cluster_row("a"), cluster_row("b", day=1),
            cluster_row("c", day=30), cluster_row("d", day=32)]
    single = assign(rows[:2], "d")
    assert len(single["a"]) == 1
    labels = assign(rows, "d")
    assert labels["a"][0] == single["a"][0]
    assert labels["a"] == labels["b"] and labels["c"] == labels["d"]
    assert labels["a"][0] != labels["c"][0]
    assert labels["a"][1] == labels["c"][1]
    assert labels["a"][1].startswith("~v1:d:n:")
    assert assign(rows, "c")["a"] != assign(rows, "c")["c"]


def test_clustering_strict_order_window_and_no_chain_drift(monkeypatch):
    rows = [cluster_row(str(i).zfill(3)) for i in range(130)]
    with pytest.raises(ValueError, match="publication"):
        assign(rows[::-1], "c")
    with pytest.raises(ValueError):
        assign(rows, "invalid")
    assert len(set(assign(rows, "c").values())) == 1
    # An orthogonal intervening story should evict the original from a one-row window.
    monkeypatch.setattr("live_pipline_v2.clustering.WINDOW", 1)
    rows[1]["embedding"][::2] = -1
    assert not any(assign(rows[:3], "d").values())
    # 30 degrees per step. B can join A, C cannot follow B away from A.
    for row, angle in zip(rows, (0, 30, 60)):
        row["embedding"] = np.zeros(DIM)
        row["embedding"][:2] = [np.cos(np.radians(angle)), np.sin(np.radians(angle))]
    groups = assign(rows[:3], "b")
    assert groups["000"] == groups["001"] and groups["000"] and not groups["002"]


def test_diversity_limits_repetition_and_keeps_editorial_priority():
    src, a, b, c = [sample(k, "Chennai council bridge budget " + word)
                    for k, word in zip("sabc", ("debate", "approved", "funding", "design"))]
    event, story = "~v1:d:e:1", "~v1:d:n:1"
    src["clusters"] = a["clusters"] = b["clusters"] = (event, story)
    c["clusters"] = (story,)
    assert [r["id"] for r in rank(src, [a, b, c], 3, allow_diversity=False)[0]] == ["a", "b", "c"]
    result = rank(src, [c, b, a], 3)[0]
    assert [r["id"] for r in result] == ["a", "c", "b"]
    assert result[1]["reasons"]["cluster"] == "narrative"
    assert 0 < result[2]["reasons"]["redundancy_penalty"] <= .08
    src["evidence"]["links"] = ["a", "b"]
    linked = rank(src, [c, b, a], 3)[0]
    assert [r["id"] for r in linked] == ["a", "b", "c"]
    assert "redundancy_penalty" not in linked[1]["reasons"]


def check_cluster_recall(cur):
    """Close ANN decoys crowd out a real follow-up whose only shared words are in the lead."""
    common = "Cyclone cuts power across coastal villages"
    source = item("rescue-a", "Utilities shut down overnight", description=common)
    target = item("rescue-b", "Repairs start at dawn", description=common)
    target["embedding"][::2] = .35
    decoys = [item(f"rescue-c{i:02d}", f"Financial report {i}") for i in range(64)]
    rows = [source, target, *decoys]
    publish(cur, rows, recipe())
    assert not recommend(cur, source["id"])["results"]
    rebuild(cur, "c")
    results = recommend(cur, source["id"])["results"]
    assert [r["id"] for r in results] == [target["id"]]
    assert results[0]["reasons"]["cluster"] == "event"
    rebuild(cur, "off")
    assert not recommend(cur, source["id"])["results"]
    assert withdraw(cur, [r["id"] for r in rows]) == len(rows)


def check_cluster_publication(engine, get, a, b):
    """Exercise the CLI transaction body on the lifecycle test's isolated database."""
    before = get("a").json()["results"]
    with writer(engine), cursor(engine) as cur:
        result = rebuild(cur, "c")
        assert result["scanned"] == 2 and result["grouped"] == 2
        assert status(cur)["cluster_postings"] == {"c:e": 2}
        assert recommend(cur, "a")["results"][0]["reasons"]["cluster"] == "event"
        assert get("a").json()["results"] == before
    assert get("a").json()["results"][0]["reasons"]["cluster"] == "event"
    with pytest.raises(RuntimeError, match="cancel"):
        with cursor(engine) as cur:
            rebuild(cur, "off")
            raise RuntimeError("cancel")
    with cursor(engine) as cur:
        repeated = rebuild(cur, "c")
        assert repeated["inserted"] == repeated["deleted"] == 0
        assert publish(cur, [a, b], recipe()) == 0
        assert status(cur)["cluster_postings"] == {"c:e": 2}
        assert rebuild(cur, "d")["deleted"] == 2
        assert withdraw(cur, ["b"]) == 1
        assert status(cur)["cluster_postings"] == {"d:e": 1}
        assert recommend(cur, "a")["results"] == []
        publish(cur, [b], recipe())
        assert rebuild(cur, "off")["deleted"] == 1
        assert recommend(cur, "a")["results"] == before
        rebuild(cur, "b")
        publish(cur, [{**b, "title": "Corrected article"}], recipe())
        assert status(cur)["cluster_postings"] == {"b:e": 1}
        publish(cur, [b], recipe())
        rebuild(cur, "off")
        check_cluster_recall(cur)
    assert get("a").json()["results"] == before


@pytest.mark.skipif(not os.getenv("DB_TEST_NAME"), reason="Requires fresh isolated loopback DB")
def test_lifecycle(monkeypatch):
    from db.connection import engine
    name = os.environ["DB_TEST_NAME"]
    assert re.fullmatch(r"newsrec_probe_[0-9a-f]{12}", name)
    assert engine.url.database == name and engine.url.host in ("localhost", "::1", "127.0.0.1")
    with writer(engine):
        with pytest.raises(RuntimeError, match="Another Live V2 writer"):
            with writer(engine):
                pytest.fail("Second writer acquired lock")
    with writer(engine):
        pass
    with cursor(engine) as cur:
        cur.execute("SELECT current_database(),to_regnamespace('live_pipline_v2')")
        assert cur.fetchone() == (name, None)
    monkeypatch.setenv("NEWSREC_LIVE_V2_ENABLED", "1")
    app = FastAPI()
    register(app)
    client = TestClient(app)

    def get(key):
        return client.get(URL, params={"article_id": key})

    assert get("a").status_code == 503
    a = item("a", "Chennai council vote on roads", description="District funding", linked_ids='["b"]')
    b = item("b", "Chennai council approves roads", description="District funding")
    future = {**item("c", "Chennai council election on roads"),
              "date": datetime.now(timezone.utc) + timedelta(days=1)}
    with cursor(engine) as cur:
        init(cur, recipe())
        assert publish(cur, [a, b, future], recipe()) == 3
        assert publish(cur, [a, b], recipe()) == 0
        with pytest.raises(ValueError):
            publish(cur, [a], "wrong")
    assert get("a").status_code == 503
    with cursor(engine) as cur:
        activate(cur)
        assert status(cur)["ready"]
    assert get("c").status_code == get("unknown").status_code == 404
    assert get("a").json()["results"][0]["id"] == "b"
    check_cluster_publication(engine, get, a, b)
    with cursor(engine) as cur:
        assert len(recommend(cur, "a")["results"]) == 1
        assert publish(cur, [{**b, "title": "Police announce new rules"}], recipe()) == 1
        cur.execute("SELECT count(*) FROM live_pipline_v2.postings WHERE id='b' AND key='t:road'")
        assert cur.fetchone() == (0,)
        # A second connection sees the prior committed article until the edit commits.
        assert get("a").json()["results"][0]["title"] == b["title"]
    assert get("a").json()["results"][0]["title"].startswith("Police")
    with cursor(engine) as cur:
        assert withdraw(cur, ["b"]) == 1
        cur.execute("SELECT count(*) FROM live_pipline_v2.postings WHERE id='b'")
        assert cur.fetchone() == (0,)
    assert get("a").json()["results"] == []

    calls = []

    def fake_worker(**kwargs):
        calls.append(kwargs["ids"])
        return {"vectors": [np.ones(DIM)], "entities": [[]]}

    worker = SimpleNamespace(process_batch=fake_worker)
    record = {**a, "text_embed": a["title"]}
    assert process(engine, [record], worker) == 1
    assert process(engine, [record], worker) == 0
    assert calls == [["a"]]
    with pytest.raises(ValueError):
        process(engine, [{**record, "title": "edited"}, {**record, "id": "x"}], worker)
    assert get("x").status_code == 404

    with cursor(engine) as cur:
        cur.execute("""
            CREATE TABLE public.datasets(id text, schema_name text, pipeline_type text);
            INSERT INTO public.datasets VALUES ('old','ds_live_test','live'),
                                               ('bad','ds_live_test','cached');
            CREATE SCHEMA ds_live_test;
            CREATE TABLE ds_live_test.articles AS SELECT id,title,'' AS description,url,section,
              published AS date,'[]' AS linked_ids,embedding,'old' AS entity_signal_version,
              'ok' AS entity_extraction_status FROM live_pipline_v2.articles WHERE id='a';
            CREATE TABLE ds_live_test.article_entities(article_id text,extraction_version text,
              label text,entity_key text,score float);
            INSERT INTO ds_live_test.article_entities VALUES ('a','old','person','stale',1.);
        """)
    with pytest.raises(ValueError):
        import_live(engine, "bad", config.EMBEDDING_REVISION)
    assert import_live(engine, "old", config.EMBEDDING_REVISION)["eligible"] == 1
    with cursor(engine) as cur:
        cur.execute("SELECT evidence->'names' FROM live_pipline_v2.articles WHERE id='a'")
        assert cur.fetchone() == ([],)
        cur.execute("DROP INDEX live_pipline_v2.v2_hnsw")
    assert get("a").status_code == 503
    with cursor(engine) as cur:
        cur.execute("CREATE INDEX v2_hnsw ON live_pipline_v2.articles(title)")
    assert get("a").status_code == 503
