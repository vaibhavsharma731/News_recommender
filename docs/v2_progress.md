# V2 implementation checklist

Release checked: `a363ca2` on Render. **Tested** applies only to the evidence stated. **Implemented** means the code exists but the requested behavior still needs verification. Pending and blocked rows are open.

| Requirement | Status | Evidence or remaining check |
| --- | --- | --- |
| Filter live anchor articles by a single year; simplify the sidebar | implemented | Year picker and year filter shipped in `a8995ce`. Verify anchor year and sidebar interaction in a browser. |
| Run related articles only on explicit click | implemented | The live picker selects an anchor and the Run button requests results. Browser request-count check pending. |
| Expand milliseconds into individual stage timings | implemented | Live timing details render the API stage durations. Verify an expanded report for a real recommendation. |
| Use settings without typing for routine actions | implemented | Cloud/local selection, saved worker reconnect and schema verification have buttons. First-time custom URLs and admin authentication require input. |
| Improve header and admin layout; identify both database providers | tested | Previous production browser check showed separate RDS and Supabase online indicators and dataset tables without page errors. Local and Kaggle indicators exist; their online transitions still need a device check. |
| Keep cloud precompute on Supabase, including during an RDS outage | tested | Two-store test verified independent registration, cached reads and upload-worker binding with primary checkout forced to fail. Render health reported an empty Supabase dataset and 50,000 live articles on RDS. |
| Remove old RDS precompute data; start fresh | tested | Production deleted the 531-article cached dataset. The subsequent registry listed only Supabase Precompute and Render Demo 50k. |
| Migrate the old precomputed articles | intentionally skipped | User explicitly chose deletion and a fresh dataset. |
| Create and delete datasets from the protected admin panel on either store | tested | Prior production API create/delete and admin UI check with fixture data; disposable two-store test created and deleted on both. End-to-end clicking Delete on production live data was intentionally avoided. |
| Start/stop RDS and use local live storage when stopped | implemented | Stop handler attempts local selection if the saved backend uses the same Supabase project. Actual AWS stop/start and laptop handoff unverified. |
| Global online/offline selection for both pipelines | implemented | Admin selects Render or the saved laptop backend. Both-local operation depends on laptop database configuration and has not been verified end to end. |
| Independent Supabase on/off button | pending | Admin shows status and schema verification. There is no independent power control. |
| Monitor storage and fit about 4,000 precomputed articles in the free allowance | implemented | Storage endpoint and usage meter exist. Capacity remains unverified without representative article, vector and recommendation sizes. |
| Report AWS credits remaining and RDS usage | implemented | Panel has separate balance and usage fields, including an unavailable state. Production billing amounts have not been verified. |
| Connect Kaggle/Colab GPU and show its status | implemented | Admin accepts a worker URL and displays the reported device. A live GPU-backed recommendation has not been verified. |
| Confirm connected account identities and AWS IAM inventory | pending | Project and database endpoints were verified previously. Account ownership, AWS root email and IAM roles were not established by those checks. |
| Deploy updates and verify the running version | tested | Render reported `a363ca2` live. Production health confirmed both provider hosts and article counts. |
| Verify pipeline behavior and performance across the regression suite | blocked | Full suite ran and did not pass. See verification below. |

## Verification

- Targeted: all four tests in `tests/test_split_storage.py` passed with two disposable local PostgreSQL/pgvector databases. The first attempt hit a Windows temp-directory permission error; retry used a fresh pytest base directory.
- Regression: `python -m pytest -q --tb=short --disable-warnings` finished with **145 passed, 9 failed, 6 errors, 6 skipped** on disposable local PostgreSQL in single-store light mode with model downloads disabled. The dedicated run above covers split mode.
- Open failures: model activation and ingestion tests received unexpected response codes or lacked the expected `state` field; a text-query test received 409; a live ranking test received 404. These are observed symptoms. The suite did not establish their causes or validate all pipeline behavior.
