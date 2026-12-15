# Operator UI capture index

Chromium captured 40 baseline and 84 updated views at 1440 and 390 pixels. The browser used controlled API responses to reproduce loading, partial availability, errors and recovery. The baseline is commit a97cf87. The figures in the captures are test data.

[Open the bookmarked capture book](operator-ui-captures.pdf). The table gives the page range for each feature. Each range starts with the updated desktop and mobile captures when available, followed by the baseline.

The header animates outstanding API calls. Data reads processing progress from the job endpoint. The count, stage label and last known reading remain legible with motion reduced. The resource status announces failure and recovery to assistive technology. [W3C guidance on status messages](https://www.w3.org/WAI/WCAG21/Understanding/status-messages.html) and [MDN reduced-motion guidance](https://developer.mozilla.org/en-US/docs/Web/CSS/Reference/At-rules/%40media/prefers-reduced-motion).

## Overview and connections

| Feature | What the capture shows | Pages |
| --- | --- | --- |
| Overview | Edition, archive totals, newest articles, recent jobs and workstation shortcuts. | [1–4](operator-ui-captures.pdf#page=1) |
| Pipeline architecture | Expanded description of the Saved and Live paths. | [5–6](operator-ui-captures.pdf#page=5) |
| Connection chooser | Cloud or laptop selection, endpoint input and connection feedback. | [7–10](operator-ui-captures.pdf#page=7) |
| Partial coverage and mixed worker health | A failed Saved store leaves the Live count visible. The header reports mixed worker health. | [11–12](operator-ui-captures.pdf#page=11) |
| Registry unavailable | Unknown counts, recent stories and execution history each use their own response. | [13–16](operator-ui-captures.pdf#page=13) |
| Worker and storage health | The model reports ready while the storage probe is unavailable. | [17–18](operator-ui-captures.pdf#page=17) |
| Concurrent transfers | Two outstanding API calls share one activity strip showing their destination. | [19–20](operator-ui-captures.pdf#page=19) |
| Failed transfers | After both requests settle the strip reports the failed count. | [21–22](operator-ui-captures.pdf#page=21) |

## Saved Data

| Feature | What the capture shows | Pages |
| --- | --- | --- |
| Saved datasets | Active dataset, schema, archive totals and batch history. | [23–26](operator-ui-captures.pdf#page=23) |
| Clone an archive | Source dataset and embedding-copy option. | [27–28](operator-ui-captures.pdf#page=27) |
| Import a CSV | File selection, sample ingestion, compute target and job controls. | [29–32](operator-ui-captures.pdf#page=29) |
| Saved job in progress | Cleaning is running. Later stages are waiting for work. | [33–34](operator-ui-captures.pdf#page=33) |
| Saved job cancelled | The stage records cancellation at the last reported percentage. | [35–36](operator-ui-captures.pdf#page=35) |
| Publish an article | Article fields, source metadata and precompute action. | [37–40](operator-ui-captures.pdf#page=37) |
| Inspect saved embeddings | Corpus statistics and the article evidence selector. | [41–44](operator-ui-captures.pdf#page=41) |
| Article comparison | The embedding inspector presents source and recommended articles side by side. | [45–48](operator-ui-captures.pdf#page=45) |

## Live Data

| Feature | What the capture shows | Pages |
| --- | --- | --- |
| Live datasets | Dataset selection, PostgreSQL status, archive totals and jobs. | [49–52](operator-ui-captures.pdf#page=49) |
| Stream an archive | File selection, batch size and import action. | [53–56](operator-ui-captures.pdf#page=53) |
| Concurrent processing stages | Embedding and entity extraction can run in the same backend stage. | [57–58](operator-ui-captures.pdf#page=57) |
| Entity data reused | The job completed using existing GLiNER results. | [59–60](operator-ui-captures.pdf#page=59) |
| Publish to the Live corpus | Article entry and database selection. | [61–64](operator-ui-captures.pdf#page=61) |
| Live preprocessing controls | Batch size, recomputation, progress and job actions. | [65–68](operator-ui-captures.pdf#page=65) |
| Live embedding in progress | Stage, progress, elapsed time and the last worker message. | [69–70](operator-ui-captures.pdf#page=69) |
| Embedding failure | The stage identifies the failure at the last reported progress. | [71–72](operator-ui-captures.pdf#page=71) |
| No work required | A scan found no articles needing new vectors. Remaining stages show Skipped. | [73–74](operator-ui-captures.pdf#page=73) |

## Monitoring

| Feature | What the capture shows | Pages |
| --- | --- | --- |
| Monitoring dashboard | Resources, live-query percentiles, database storage, duration trend and execution filters. | [75–78](operator-ui-captures.pdf#page=75) |
| Store and sampling controls | Split-store selection, manual refresh and five-second automatic sampling. | [79–80](operator-ui-captures.pdf#page=79) |
| Run states | Completed, running, pending, cancelled and failed records with individual inspection. | [81–82](operator-ui-captures.pdf#page=81) |
| Run details | Execution metadata, measurements and recorded stage timings. | [83–86](operator-ui-captures.pdf#page=83) |
| Empty filtered history | The selected filter returned zero executions. | [87–90](operator-ui-captures.pdf#page=87) |
| Stale telemetry | The timestamp stays visible and a failed refresh marks the reading stale. | [91–92](operator-ui-captures.pdf#page=91) |
| Retired multi-run comparison | The earlier Monitoring screen supported selecting several runs. | [93–94](operator-ui-captures.pdf#page=93) |

## Settings

| Feature | What the capture shows | Pages |
| --- | --- | --- |
| Locked Settings | Operator token entry and the scope of protected controls. | [95–98](operator-ui-captures.pdf#page=95) |
| Rejected login | The response appears beside the token form. | [99–100](operator-ui-captures.pdf#page=99) |
| Operator dashboard | Connections, database routing, billing freshness, worker controls, maintenance and datasets. | [101–104](operator-ui-captures.pdf#page=101) |
| Unavailable control status | Unknown state labels and an explanation of which details may be stale. | [105–106](operator-ui-captures.pdf#page=105) |
| Create a Saved dataset | The protected form exposes dataset naming and creation controls. | [107–108](operator-ui-captures.pdf#page=107) |
| Create a Live dataset | The protected form targets the Live pipeline. | [109–110](operator-ui-captures.pdf#page=109) |

## Reader and Search

| Feature | What the capture shows | Pages |
| --- | --- | --- |
| Search | Archive query, dataset selection and search controls. | [111–112](operator-ui-captures.pdf#page=111) |
| Saved Reader | Story list and saved recommendations. | [113–116](operator-ui-captures.pdf#page=113) |
| Reader ranking explanation | The Inspect Evidence action opens the recommendation evidence drawer. | [117–120](operator-ui-captures.pdf#page=117) |
| Live Reader | Live retrieval controls, source article and dataset selection. | [121–122](operator-ui-captures.pdf#page=121) |
| Live ranking switches | Historical capture of retrieval and entity controls. The experimental influence and shadow controls have since been removed. | [123–124](operator-ui-captures.pdf#page=123) |
