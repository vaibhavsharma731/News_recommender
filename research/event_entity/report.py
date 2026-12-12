"""Render the Markdown result into ooo/ using the measured local outputs."""
import csv
import json
import statistics
from collections import Counter
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
work=ROOT/"scratch/entity_run"
def load(name):
    return json.loads((work/(name+".json")).read_text(encoding="utf8"))
def read(name):
    with (ROOT/f"docs/event_entity_{name}.csv").open(encoding="utf-8-sig") as f:return list(csv.DictReader(f))
metric={(r["test"],r["model"],r["group"],r["metric"]):(float(r["value"]),int(r["n"])) for r in read("metrics")}
def val(test,m,g,k):
    v=metric.get((test,m,g,k))
    return f"{v[0]:.3f}" if v else "—"
def table(headers,rows):
    return "\n".join("| "+" | ".join(map(str,r))+" |" for r in [headers,["---"]*len(headers),*rows])
sample=load("sample")
articles=load("articles")
counts=load("counts")
models=["en_core_web_sm","en_core_web_md","gliner"]
names=dict(zip(models,["spaCy small","spaCy medium","GLiNER small"]))
names["identifier_terms"]="Identifier and term baseline"
sections=Counter(articles[k]["section"] for k in sample)
refsections=Counter(articles[k]["section"] for k in sample[:84])
srsections=Counter(articles[k]["section"] for k in sample[:60])
categories=table(["Archive section","Corpus","Sample","Reference","Sources","GLiNER exact F1¹"],
    [[s,counts[s],sections[s],refsections[s],srsections[s],val("entities","gliner","section/"+s,"exact_f1")] for s in sorted(counts,key=counts.get,reverse=True)])
entities=table(["Model","Shared P","Shared R","Shared F1","Shared overlap F1","Family correct²","Newsroom exact F1"],
    [[names[m],*[val("entities",m,"shared native",k) for k in ("exact_precision","exact_recall","exact_f1","partial_f1","type_accuracy_on_exact")],
      val("entities",m,"all salient","exact_f1")] for m in names])
def recall(m,g):
    value,n=metric["entities",m,g,"exact_recall"]
    return f"{round(value*n)}/{n}"
regional=table(["Model","Indian people","Indian places below national level","Acronyms","Headline recall","Headline recall with lead supplied"],
    [[names[m],*[recall(m,g) for g in ("Indian personal names","Indian subnational locations","acronyms")],
      val("entities",m,"all salient","exact_recall"),val("context",m,"lead","headline_exact_recall")] for m in names])
ranking=table(["Run","Weight","Dev P@2","Dev NDCG@2","Held P@2","Held NDCG@2","Held DCG wins / losses"],
    [[name,w,*[val("ranking",m,g,k) for g in ("dev","held") for k in ("P@2","NDCG@2")],
      " / ".join(str(round(metric["ranking",m,"held",k][0]*32)) for k in ("improved_sources","regressed_sources"))]
     for name,w,m in [("Live V2 (A and B)","0","A_live_0")]+[(names[m],w,m+"_"+str(w)) for m in models for w in [.1,.2,.3]]])
costrows=[]
for m in models:
    t=load(m+"_stats")
    full=load(m+"_full")
    lead=t["lead"]
    costrows.append([names[m],f"{t['load_s']:.2f}",f"{t['bytes']/2**20:.1f}",f"{max(t['peak_rss'],full['peak_rss'])/2**20:.0f}",
          *[f"{t[k]['n']/t[k]['seconds']:.1f}" for k in ("headline","lead","body")],
          f"{full['n']/full['seconds']:.2f}",f"{lead['seconds']*1000/lead['n']:.1f}",
          f"{lead['seconds']/lead['n']*50000/60:.1f}",f"{lead['json_bytes']/lead['n']*50000/2**20:.1f}"])
b=load("baseline_stats")
costrows.insert(0,["Current extractor",f"{b['load_s']:.2f}","rules",f"{b['peak_rss']/2**20:.0f}",
                   *[f"{240/load('baseline_'+k)['seconds']:.0f}" for k in ("headline","lead","body")],
                   "caps body",f"{1000*load('baseline_lead')['seconds']/240:.2f}",f"{load('baseline_lead')['seconds']/240*50000/60:.2f}",
                   f"{b['json_bytes']/240*50000/2**20:.1f}"])
cost=table(["Extractor","Load s","Model MiB","Peak process MiB","Headlines/s","Leads/s","Capped bodies/s","Whole bodies/s","ms/lead","50k leads min³","50k JSON MiB³"],costrows)
review=read("manual_review")
rels=Counter(r["reference"] for r in review if r["kind"]=="pair")
timings=load("timings")
latency=statistics.median(r["total_ms"] for r in timings)
scoring=", ".join(f"{names[m]} {val('cost',m,'stored','microseconds_per_pair')} µs" for m in models)
report=f"""# Event and entity feasibility in the local newsroom archive

**Decision — refine Level 1.** Retain the current live ordering. GLiNER small achieved 0.672 exact-span F1 on shared entity families. Adding its features to live V2 at 10% reduced held-out Precision@2 from 0.625 to 0.609 and NDCG@2 from 0.824 to 0.796. Two sources regressed and none improved by DCG. The strongest extraction model still promoted a Goa election result for a reader following Nagpur. These provisional judgments support improving event identity and context before committing to deployment or training a relationship ranker.

## Archive and sampling

The existing local SQLAlchemy live connection reached PostgreSQL on loopback. Experiments used read-only transactions against `ds_live_render_demo_120k_d45470`. The 50,000 articles span 1 September 2023 through 15 October 2026. Article IDs, titles, descriptions, bodies, dates, sections, subsections, editorial links, story arrays, search text and 384-dimensional embeddings are available. There is no dedicated language or tag column. All 240 sampled IDs and titles were distinct and all had descriptions and body text. Only one had a populated subsection. No headline or summary contained a character in U+0900–U+0DFF. This script check cannot identify language, transliteration or code-switching. A separate capped search of 10,000 recent titles found no Devanagari title.

Sampling used seed 97135. Within each section, IDs were ordered by MD5 of seed plus ID. The sampler traversed one article per section per round, using a seeded section order and redistributing exhausted sections' slots. A metadata-only window query produced 240 IDs; content was fetched by primary key. The first 84 and first 60 form nested stratified reference and source sets. This design oversamples small desks. Business is 41.6% of the archive. Aggregate metrics describe a section-balanced experiment. Crime, law and regional reporting span editorial sections. Eight separately chosen headlines test district, legal and institutional names. No village-level or multilingual accuracy estimate is available.

{categories}

¹ Provisional micro F1 for salient headline spans in each section. Some sections have a single reference or none with salient spans. Per-model section and held-source ranking metrics are in the CSV. Small denominators preclude reliable desk comparisons.

## Existing system and experimental boundary

`src/story_signals.py` applies Unicode NFKC, lowercase, dash and whitespace normalization. Its case/FIR and other legal-number regexes strip spaces and hyphens. It also extracts capitalized phrases and frequent terms, fixed event groups and election-linked years. On headlines, descriptions and the first 1,200 body characters it returned terms for 240/240 articles, event groups for 108, election years for 24 and formal identifiers for zero. The term list is an untyped retrieval aid. Its salient-span evaluation below measures what it can recover when treated as candidate mentions. Identifier recall for formal case numbers is unmeasured.

Live retrieval in `db/repository.py` merges stored-vector cosine, focused lexical, identifier and editorial-link branches. Each is bounded at 50 and up to 80 rows are hydrated. V2 can reorder the lexical branch with candidate BM25. In `_score_candidates` in `api/recommendations/live_story.py`, direct relevance is 0.70 + 0.16 × strength + 0.07 × positive cosine + 0.04 × clipped lexical score. Related features use 0.30 + 0.65 × cosine + 0.05 × clipped lexical score. Broader-topic fill uses 0.20 + 0.25 × cosine. Metadata boosts follow eligibility. V2 duplicate suppression precedes ranking. Live identifiers, lexical agreement and freshness were already active.

Cached V2 merges dense and BM25 pools via reciprocal ranks, shortlists up to 40, then combines 0.55 cross-encoder probability, 0.15 self-normalized BM25 and 0.30 cosine percentile. Metadata and agreement adjustments precede MMR. Both paths use stored BGE-small-en-v1.5 representations. See the [existing readiness analysis](../docs/event_ranking_readiness.md).

## Extraction and annotation

An independent single-pass inspection of the first 84 headlines recorded important surface spans, newsroom types and a short event or explainer description before viewing model predictions. Only the first occurrence per surface was marked. The reference prioritizes salient mentions. It does not exhaustively label numeric quantities, national adjectives or all temporal expressions. Consequently, even a valid extra date or number may count against newsroom precision. Extra spans in the failure file require review. There is no second annotator or inter-rater agreement estimate.

The experiment ran spaCy 3.8.18 with English small and medium 3.8.0 (MIT) and GLiNER 0.2.30 with English small-v2.1 (Apache-2.0, checkpoint 4e091416), PyTorch 2.15.0 CPU and Transformers 4.57.6. GLiNER used 14 labels for people, organizations, locations, political parties, companies, products, schemes, legislation, cases, teams, tournaments, dates, acronyms and events at threshold 0.5. The fast DeBERTa tokenizer warned about byte fallback and regex compatibility. The run used its default conversion. Models were downloaded separately and inference used local files offline. The transformer spaCy pipeline was optional and was omitted on this CPU-only machine after the lighter tests failed to establish a ranking benefit. [spaCy English models](https://spacy.io/models/en) · [GLiNER checkpoint and license](https://huggingface.co/urchade/gliner_small-v2.1)

{entities}

² Shared scoring includes people, organizations, locations, dates, products and events. Company, party and team map to organization, tournament to event. Both predictions and references are filtered to the shared families. Unsupported newsroom labels have a separate coverage result. Scores use one-to-one offset matching after surface deduplication. Overlap allows any positive character intersection and is lenient. Type correctness is conditional on an exact match. The wider newsroom F1 includes salience and extractions outside the annotated inventory.

{regional}

Indian people and subnational locations are curated mention lists. Acronyms include annotated acronym terms and uppercase salient names. Context recall counts only annotated headline mentions in both runs. Summary-only entities have no exhaustive ground truth.

* **Names and places.** On 3472809, spaCy medium returned “Rawat” as an organization. GLiNER returned “Ramniwas Rawat” as a person. On Nagpur result 3509175, spaCy medium labeled “Nagpur Lok Sabha” as a person. On 3281640, GLiNER extended “Osian” to “Osian Rajasthan Assembly Constituency” and labeled “Candidates” a person.
* **Specialized categories.** On 3578800 GLiNER returned no entities for a headline naming the Bhartiya Vayuyan Vidheyak Bill 2024 and the Aircraft Act. It recognized “Central Protection Act” as legislation on 3584544. On 3573160 it returned “Bokaro” and “Giridih districts”. On 3265460 both models treated Bangladesh and Afghanistan as places in a match preview. On 3516771 GLiNER recognized the sanitation scheme but omitted “(Grameen)”. Eight challenge headlines have positive anchors only and are excluded from the 84-headline scores.
* **Event features.** The parser supplies verb lemmas, noun phrases governed by verbs, subject/object candidates and dated or located mentions. On the Delhi hospital fire (3501749), small spaCy added “kill”, “rescue” and “seven babies”, alongside noisy participants “ANI” and “several critical - Details”. It found a verb in 238/240 leads. These features help describe the report but cannot specify which hospital experienced the fire. GLiNER provides spans and uses small spaCy for linguistic features in the ranking test.
* **Normalization.** Exact normalized text ignores case, Unicode and punctuation variation. It leaves aliases, initials, abbreviations and coreference unresolved. Recognizing “RBI” and “Reserve Bank of India” does not establish a shared entity ID.

## Recommendation experiment

Sixty sources ran through the actual live V2 computation with stored embeddings, default boosts, top four, MMR and display calibration disabled. The archive cutoff was 7 December 2026 UTC. For each source the review pool retained up to three leading results and one middle candidate outside the returned four. Five sources returned zero recommendations, three returned one, four returned two and 48 contributed three to the review. Control candidates can be outside the shortlist for several reasons. Diagnostic controls never receive production ranks.

The 215 source–candidate judgments used headlines and selected leads and dates. Model scores, extracted entities and reranking outputs were hidden during grading. Candidates were displayed in retrieval order, a possible positional bias. Relations and counts were {", ".join(k.replace("_"," ")+" "+str(v) for k,v in rels.most_common())}. Same event and substantive development score 3, useful background 2, other judged relations 0. One uncertain pair was withheld. For three additional copy controls, the opening 400 body characters matched in a bounded 2,400-row recent slice. Whole-body token sequence similarity was 0.921–0.986 and each copy was the first raw retrieval hit. These controls were excluded from relevance tuning and general accuracy estimates.

The reranker compares stored features within the existing presentation tier. Shared normalized person, organization, product, event or place is required. That anchor gates overlap of action lemmas (0.55), explicit temporal expressions (0.25) and multiword verb-dependent phrases (0.20). Final experimental score = live boosted score × (1 + weight × gated evidence). Raw embedding similarity, lexical score, article age and existing identifiers receive no second additive contribution. Correlated phrases and locations can still repeat evidence. Missing anchors retain the original score. A and B are identical because identifiers already contribute to A. GLiNER plus the small parser is the combined run. The development results did not warrant a larger ensemble.

{ranking}

Source ID hash modulo three reserves a development third. Repeated stories can cross the source split. For P@2, 19 development and 32 held sources had at least two candidates and complete grades in the fixed ranked pool. NDCG@2 uses 14 and 27 respectively with positive ideal gain. IDCG is local to the judged pool. The experiment measures reordering of the first three eligible items, with no claim about unrestricted retrieval recall, default MMR presentation, or historical as-published replay.

Taking the lowest weight tied for best development NDCG selects GLiNER plus small spaCy at 10%. On held sources wrong-event or otherwise irrelevant slots increased from 24/64 to 25/64. Same-event slots stayed at five, follow-ups at six, and useful background fell from 29 to 28. The 20% medium-spaCy exploratory result gained on one source and lost on one. Selecting it using held-out results would invalidate the comparison.

* **Election regression.** For Nagpur (3509175), Goa results (3510878) displaced the Maharashtra overview (3509929) at rank two under GLiNER 10%. Correctly recognizing parties and people still permits a constituency mismatch.
* **Route regression.** For Delhi–Ayodhya service (3346910), Lucknow–Dehradun (3440133) displaced the Ayodhya guide (3372631) at rank one. A shared train brand and action need route-level role agreement.
* **Retrieval limitations.** Six of 60 diagnostic controls were provisionally useful background. The other 54 were judged irrelevant. Those six show an opportunity beyond reranking the returned prefix. One control per source cannot identify corpus-wide misses or isolate the effect of eligibility from the top-four cutoff.

## Cost on the local CPU

The machine exposed eight logical CPUs, 15.9 GiB total RAM and about 4.2 GiB available at preflight, with no CUDA device. The isolated Python 3.13.3 environment used batch size 16 for spaCy and four for GLiNER. Peak working set is whole-process memory. Loads exclude library imports for neural models; the baseline measurement includes importing its dependencies. The baseline uses no model weights. Capped bodies include the first 1,200 body characters (24 model documents, 240 baseline documents). Whole-body timings use 12 documents totaling 38,494 characters. GLiNER processed 64 bounded windows; mentions across window boundaries can be lost.

{cost}

³ Linear CPU-time and compact UTF-8 JSON payload extrapolations from 240 headline-plus-description records, excluding I/O, indexes, database row overhead, retries and concurrent ingestion. The baseline payload describes existing signals. Deploying GLiNER with small spaCy would also incur parser cost and require a storage design that avoids redundant spans. Timings are per-batch averages from one local run. Other experimental processes overlapped for part of the run.

The median existing V2 computation was {latency:.1f} ms for 60 sources. Pre-normalized in-memory scoring cost per pair was {scoring}, measured across 21,500 comparisons per variant. For 80 candidates the pure comparison loop is sub-millisecond. Fetching, decoding, sorting and service concurrency were outside that microbenchmark. No request loaded an NLP model for article-to-article scoring.

## Decision and next evaluation

Use GLiNER small for offline candidate annotations where Indian-name and party coverage matter. Small spaCy supplies inexpensive actions and role candidates. Preserve existing live ranking while refining typed roles, alias resolution and event-specific location and date agreement. Have editors first review the held-out regressions, repeat elections, legal names, chronology and background value. Freeze an adjudicated story-disjoint test set before adjusting weights. A trained relationship model becomes a justified comparison once the remaining errors persist on that set with reliable candidates and annotations. This experiment cannot establish that training is necessary.

Future integration points, if an adjudicated test passes, are live/cached ingestion after text cleaning for reusable versioned features, the existing bounded live eligibility/scoring step after retrieval, and cached `db/pipeline.py::_rank_and_build` before diversification. Preserve separate qualification for useful background. The experiment changed only research artifacts.

## Reproduction and local evidence

From the repository root run `research/event_entity/collect.py` with the project interpreter. Run `infer.py` once each for `en_core_web_sm`, `en_core_web_md` and `gliner` with the isolated interpreter. Run `full_body.py en_core_web_sm en_core_web_md gliner`, `baseline_cost.py`, `challenge.py`, `copy_probe.py`, `duplicate_controls.py`, `evaluate.py` and `report.py` with the project interpreter. Frozen provisional references reside beside the scripts. Scripts expect the experiment environment and Hugging Face cache under ignored `scratch/`. Model inputs and intermediate outputs stay local. ID-based annotations must be revisited if the database snapshot changes.

[Metrics and denominators](../docs/event_entity_metrics.csv) · [Failure and boundary examples](../docs/event_entity_failure_examples.csv) · [Manual review with judgments, predictions and ranks](../docs/event_entity_manual_review.csv) · [Reusable experiments](../research/event_entity/)
"""
out=ROOT/"ooo"
out.mkdir(exist_ok=True)
(out/"event_entity_feasibility_report.md").write_text(report,encoding="utf8")
