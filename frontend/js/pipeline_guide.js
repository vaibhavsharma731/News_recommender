/** Read-only maps of the default article pipelines. All copy is local to this file. */
const PipelineGuide = (() => {
  function box(icon, title, metric, body, note, kind = '') {
    return { icon, title, metric, body, note, kind };
  }

  // A row describes logical branches, independent of worker scheduling.
  function stage(name, caption, ...rows) {
    return { name, caption, rows: rows.map(row => Array.isArray(row) ? row : [row]) };
  }

  function boost(icon, title, body, operator, amount, condition, metric = operator + amount) {
    const after = (operator === '×' ? 0.6 * Number(amount) : 0.6 + Number(amount)).toFixed(3);
    return box(icon, title, metric, body,
      condition + ' · 0.600 ' + operator + ' ' + amount + ' = ' + after, 'boost');
  }

  // src/scoring.py domain_boost_parts is shared. Live supplies its own freshness multiplier.
  function editorialBoosts(live) {
    return [
      boost('link', 'Editorial link', 'If the source article links directly to a candidate, multiply its score by 1.40. Each example here isolates one boost. In a real ranking, the applicable multipliers stack.',
        '×', '1.40', 'Direct link'),
      boost('section', 'Same section', 'A shared specialist section gives a 10% lift. A broad section can cover very different stories, so broad or unclassified sections get just 2% when they match.',
        '×', '1.10', 'Focused section', '×1.02 or ×1.10'),
      boost('section', 'Same subsection', 'When both section and subsection match, apply an extra 5% in a specialist section or 2% in a broad or unclassified one. This stacks with the section boost.',
        '×', '1.05', 'Focused subsection', '×1.02 or ×1.05'),
      boost('chart', 'Popularity', 'Page views add up to 1.5%. A logarithmic scale gives smaller stories some credit and limits the advantage of a viral article. Zero views leave the score unchanged.',
        '×', '1.015', 'Highest views', 'Up to ×1.015'),
      boost('clock', 'Recency', live
        ? 'Live compares each story with the newest eligible result. The newest gets 4% extra. The lift halves every 730 days, so older archive stories can still compete.'
        : 'Compare dates against the source article when available. The lift starts at 4% and halves at a rate set by the editorial section, subsection or live blog category.',
      '×', '1.04', 'Maximum lift', 'Up to ×1.04'),
    ];
  }

  const product = box('math', 'Apply multipliers', 'Base × matching boosts',
    'Multiply the base score by each applicable editorial factor. A missing signal leaves the score alone.',
    'Direct link and focused section · 0.600 × 1.40 × 1.10 = 0.924', 'merge');

  // db/pipeline.py, src/retrieval.py and src/scoring.py
  const saved = [
    stage('Prepare', 'During import',
      box('paper', 'Article intake', 'CSV or manual entry', 'Precompute builds a ready-to-read list for each story during import. First, clean the CSV or manual entry, remove duplicates and prepare two versions of the text.',
        'Allow 254 content tokens for embedding and 126 per article in a comparison.', 'start'),
      box('filter', 'Clean and deduplicate', 'Check article IDs and text',
        'Normalize the incoming records, identify changed stories and prepare the inputs for each model.',
        'Only changed embedding inputs need fresh vectors.'),
      [
        box('text', 'Keyword index', 'Tokenized article text',
          'Split article text into searchable terms and build the BM25 index.',
          'Rare matches can distinguish two reports about a specific topic.'),
        box('vector', 'BGE-small embeddings', '384 dimensions', 'BGE-small turns each changed article into a vector. Similar stories land near each other even if their headlines use different words. Unchanged stories can reuse stored vectors.',
          'Each embedding contains 384 numbers. The batch also builds a keyword index.'),
        box('pair', 'Pair preparation', '126 tokens per story',
          'Prepare a shorter version of each story for the pairwise model. Each comparison needs room for both articles.',
          'Allow 254 content tokens for embedding and 126 per article in a comparison.'),
      ],
      box('db', 'Indexed archive', 'PostgreSQL + search indexes',
        'Combine stored articles and reusable vectors with the keyword index for this run.',
        'The batch can revisit older articles affected by a new upload.', 'store')),
    stage('Retrieve', 'Per source article',
      box('paper', 'Source selection', 'New and affected articles',
        'Select the articles whose saved lists need a refresh. New coverage can change the recommendations attached to an older report.',
        'Each selected source goes through both searches.'),
      [
        box('search', 'BM25 keyword search', 'Top 50 by terms',
          'Score matches by term frequency, term rarity and document length. Distinctive words count more than common ones.', 'Take up to 50 candidates from each search before merging the lists.'),
        box('vector', 'Dense search', 'Top 50 by cosine similarity',
          'Compare the source vector to the other vectors to find semantically related reports, including ones that use different words.', 'Take up to 50 candidates from each search before merging the lists.'),
      ],
      box('merge', 'Reciprocal rank fusion', '1 ÷ (60 + rank)', 'Reciprocal rank fusion adds 1 ÷ (60 + rank) for each list where a story appears. Remove near duplicates and reserve space for strong results from either search.',
        'Reserve 12 fused, 5 dense and 3 keyword slots, then fill up to 40 by default.', 'merge'),
      box('filter', 'Candidate selection', 'Up to 40 distinct matches',
        'Discard near duplicates and keep room for strong matches from each search before filling from the fused list.', 'Reserve 12 fused, 5 dense and 3 keyword slots, then fill up to 40 by default.')),
    stage('Score', 'Per candidate',
      [
        box('pair', 'MiniLM-L4 reranker', '55% · cross-encoder', 'The MiniLM-L4 cross-encoder reads the source and a candidate together to judge how closely they relate. The worker scores pairs in batches and can reuse unchanged comparisons.',
          'A candidate with matching words but a different story can drop here.'),
        box('vector', 'Dense percentile', '30% · vector similarity',
          'Convert the candidate’s cosine similarity to its percentile among the comparison scores.', '55% cross-encoder + 30% dense + 15% keywords'),
        box('text', 'Normalized BM25', '15% · keyword relevance',
          'Rescale the BM25 score so that keyword evidence can contribute alongside the two model signals.', '55% cross-encoder + 30% dense + 15% keywords'),
      ],
      box('math', 'Weighted blend', 'Base relevance score', 'The pair score carries the most weight. The remaining weight goes to the candidate’s percentile for vector similarity and its normalized BM25 keyword score.',
        '55% cross-encoder + 30% dense + 15% keywords', 'merge')),
    stage('Boosts', 'Multiply, then adjust',
      editorialBoosts(false), product,
      box('chart', 'Agreement adjustment', '−0.03 to +0.03', 'Top five in both searches with a reranker score of at least 0.55 earns 0.03 extra. A keyword match with weak support can lose up to 0.03. Direct editorial links skip this adjustment.',
        'Strong agreement · 0.600 + 0.03 = 0.630', 'boost')),
    stage('Deliver', 'Saved results',
      box('shuffle', 'MMR diversity', 'λ 0.91 · threshold 0.76', 'Maximal marginal relevance (MMR) balances relevance against similarity to stories already picked. With more than ten options, it can move a repetitive article down the list.',
        'Relevance weight 0.91 · Similarity penalty starts above 0.76'),
      box('chart', 'Confidence calibration', 'Blend, agreement and gap', 'Calibration uses the original blend, the number of signals that agree and the gap to the next score. It keeps confidence separate from the boosted ranking.',
        'A large editorial boost can change rank without inflating the underlying evidence.'),
      box('db', 'Save rankings', 'PostgreSQL · top 10', 'Store the top matches, raw and diverse ranks, and reusable pair scores in PostgreSQL. Recommend can now read the list immediately. Future imports revisit affected older stories.',
        'Default list size · 10 saved matches per source when enough qualify.', 'store'),
      box('list', 'Recommend', 'Read the saved list',
        'When an article is opened, the application looks up its stored recommendations. The expensive pair comparisons already ran during import.',
        'Default list size · 10 saved matches per source when enough qualify.', 'end')),
  ];

  // api/recommendations/live_story.py and src/live_features.py
  const live = [
    stage('Prepare', 'During import',
      box('paper', 'Archive intake', 'Clean and index articles', 'Live indexes the archive during import and builds a list on request. Clean the text and keep article IDs, publication dates, searchable words and editorial links.',
        'A new or edited story can enter the index without rebuilding every recommendation list.', 'start'),
      box('filter', 'Prepare model inputs', 'Check each feature for reuse',
        'Prepare the text and metadata for each article. Only request the model features that need updating. The worker can process embeddings and entities in one batch.',
        'An existing vector can still be valid when the article needs fresh names.'),
      [
        box('vector', 'BGE-small embeddings', '384 dimensions', 'A worker converts the article text into a 384-number vector for meaning-based search. The importer can reuse the vector if that input has stayed the same.',
          'Embedding and entity extraction can share a batch. Each has its own reuse check.'),
        box('entity', 'GLiNER entities', 'Typed names', 'GLiNER identifies people, places and organizations in the text. Store each name with its type and extraction status so it can contribute to ranking later.',
          'Missing or stale names can be backfilled independently of the vectors.'),
        box('text', 'Story references', 'Terms, IDs and links',
          'Index the article’s words and keep precise references such as a case number, an election year or an editorial link.',
          'These features can connect reports even if their titles differ.'),
      ],
      box('db', 'Searchable archive', 'PostgreSQL + pgvector',
        'Store vectors, names and story references with each article. Live looks up the candidates when a reader requests recommendations.',
        'A new or edited story can enter the index without rebuilding every recommendation list.', 'store')),
    stage('Retrieve', 'On request',
      box('filter', 'Article and filters', 'Cutoff, year and section',
        'Load the source article. Apply the requested year, section and publication cutoff. Hybrid mode combines all available branches. Dense only uses vectors. Lexical only skips vector retrieval.',
        'The size of this pool influences which vector search runs.'),
      [
        box('vector', 'Vector search', 'HNSW or exact', 'When a reader opens an article, PostgreSQL looks up its stored vector. The HNSW index quickly finds approximate neighbours. Small filtered pools can use an exact comparison.',
          'Exact search threshold · 12,000 articles in the filtered pool.'),
        box('search', 'Full-text search', 'GIN · ts_rank_cd',
          'PostgreSQL uses the GIN index to find story terms. Its cover density score rewards matching words that occur close together. Live normalizes the score before combining it with other evidence.',
          'Normalized keyword score = raw score ÷ (raw score + 0.10). A raw score of 0.10 becomes 0.50.'),
        box('key', 'Identifier lookup', 'Shared story IDs',
          'Look for shared, specific identifiers to catch direct developments that use different words.', 'Default hybrid search · Up to 50 results per branch, including dense search.'),
        box('link', 'Link lookup', 'Editorial references',
          'Look for editorial links in either direction. A linked story still needs supporting evidence.', 'Default hybrid search · Up to 50 results per branch, including dense search.'),
      ],
      box('merge', 'Merge by article ID', 'Up to 80 candidates', 'Combine branch ranks with reciprocal rank fusion. Reserve space for strong identifier, link and keyword matches. Exclude the source and collapse duplicate hits into one entry per article.',
        'Keep up to 80 candidates after merging the searches.', 'merge')),
    stage('Score', 'One route per match',
      box('filter', 'Eligibility and match type', 'Check dates, facts and overlap', 'Reject near duplicates, conflicting identities and dates beyond the cutoff. Classify direct developments and related features separately from broader topic matches.',
        'Broader coverage needs at least two independent shared terms and supporting evidence.'),
      [
        box('link', 'Direct development', 'Starts at 0.70',
          'A precise story ID or a corroborated editorial link can establish a direct development.',
          '0.70 + 0.16 × strength + 0.07 × similarity + 0.04 × normalized keywords'),
        box('pair', 'Related feature', 'Starts at 0.30',
          'Independent shared terms and strong semantic similarity can qualify a feature. In keyword-only mode the normalized word score carries 60%.',
          'Hybrid · 0.30 + 0.65 × similarity + 0.05 × normalized keywords'),
        box('section', 'Broader topic', 'Starts at 0.20',
          'When too few close matches qualify, broader coverage can fill the remaining slots. It needs independent shared terms and supporting evidence.',
          'Hybrid · 0.20 + 0.25 × similarity + 0.05 × normalized keywords'),
      ],
      box('math', 'Base relevance', 'Match-specific formula',
        'Use the formula for the selected match type, then apply the enabled boosts.',
        'A related feature with similarity 0.80 and keyword score 0.60 starts at 0.850.', 'merge')),
    stage('Boosts', 'Per candidate',
      editorialBoosts(true), product,
      boost('entity', 'Entity agreement', 'Each distinct name with a matching type earns a third of the default 8% lift, up to three matches. Dates, locations and acronyms are excluded. Conflicts can cancel up to five percentage points. Missing or stale GLiNER data has no effect.', '×', '1.08', 'Maximum lift', 'Up to ×1.08')),
    stage('Deliver', 'Live results',
      box('shuffle', 'MMR diversity', 'Balance relevance and variety', 'Maximal marginal relevance (MMR) checks how much each new pick repeats earlier picks. It chooses a set that still prioritizes the strongest story connections.',
        'Two nearly identical reports can give way to a report and a related feature.'),
      box('list', 'Relevance ordering', 'Broader topics last',
        'Order the chosen articles using their final score within each priority group.',
        'More precise matches appear before broader topic matches.'),
      [
        box('chart', 'Confidence estimate', 'Display only',
          'After selection, use relevance and up to two matching retrieval branches to estimate confidence. Turning this off shows the raw ranking score.',
          'Confidence never changes which articles are selected or their order.', 'optional'),
        box('section', 'More from the section', 'Only if slots remain',
          'When too few matches qualify, look up additional popular stories from the section. Exclude the source and ranked matches. Order these extras by similarity when the source has a vector.',
          'Extra reading appears separately below the ranked list.', 'optional'),
      ],
      box('list', 'Live results', 'Top 10 with reasons', 'Return the selected stories with their scores, match evidence and timing details. Keep extra section stories separate.',
        'Live defaults to 10 matches. The reader can request 3 to 15.', 'end')),
  ];

  // live_pipline_v2/{build,ingestion,clustering,evidence,retrieval,ranking}.py
  const v2c = [
    stage('Prepare', 'During import',
      box('paper', 'CSV upload', 'New or updated articles',
        'Start an import into the selected V2-C dataset. Readers can keep using the last published snapshot while the new one is prepared.',
        'Each article needs a stable ID so a later upload can update the same record.', 'start'),
      box('pair', 'Verify the model worker', 'V2-C protocol and model versions',
        'Before preparing the batches, check that the connected worker supports V2-C and the expected embedding and entity models.',
        'A compatible worker returns vectors and typed names in article order.'),
      box('filter', 'Validate and check for reuse', 'Article IDs and input hashes',
        'Clean the CSV, check IDs and titles, and compare inputs with earlier work. Send the pending text to the model worker in batches.',
        'An unchanged article can reuse its stored work. A matching batch checkpoint can also save inference time.'),
      [
        box('vector', 'BGE-small embeddings', '384 dimensions', 'The model worker turns article text into a vector. V2-C uses these numbers both to find similar reports when grouping events and to retrieve candidates later.',
          'The worker can return the 384-number vector and GLiNER names in the same batch.'),
        box('entity', 'GLiNER entities', 'Up to 8 typed names', 'Extract typed names from the text. Keeping the type with the name helps distinguish a person from a place with the same spelling.',
          'Keep up to eight distinct typed names as evidence per story.'),
      ],
      box('db', 'Stage the batch', 'Align vectors and names by ID',
        'Check the order of the worker response and keep the model outputs with their original articles. With checkpoints enabled, completed batches can be resumed.',
        'The import prepares batches before publishing the updated archive.', 'store'),
      [
        box('text', 'Text evidence', 'Headline, lead and bigrams',
          'Extract keywords and pairs of adjacent words from the text. Keep headline and lead evidence for comparison at request time.',
          'A term that moves from the headline into the lead can still support a match.'),
        box('key', 'Event keys', 'Exam years and case IDs',
          'Build explicit keys from specific facts in the headline, such as an exam and year or a case number.', 'A case number and year can connect two headlines that use different wording.'),
        box('link', 'Story links', 'Linked IDs and Also Read',
          'Collect supplied article IDs and resolve matching “Also Read” references so the index can connect related reports.',
          'A link in either direction can add evidence during scoring.'),
      ],
      box('db', 'Evidence index', 'PostgreSQL · articles and postings', 'Keep headline and opening words, paired words and editorial links. Create explicit event keys from facts such as an exam and year or a case number.',
        'A case number and year can connect two headlines that use different wording.', 'store'),
      box('vector', 'Event neighbours', 'Nearest 12 of 2,048',
        'Consider old and new articles together in publication order. Use the vector for each story to find earlier reports in the rolling history.',
        'Mode C checks a 21-day window for event membership.'),
      box('cluster', 'Mode C event groups', '21 days · verify the anchor', 'Read old and new stories together in publication order. Compare up to 12 nearest reports from the previous 2,048. Check the original group anchor to avoid gradually drifting to another topic.',
        'Mode C uses a 21-day event window. An article with no partner stays ungrouped.'),
      box('db', 'Publish snapshot', 'Index and groups together', 'Switch the prepared article index and refreshed event groups into service together. Readers see a consistent version even while another upload is being prepared.',
        'After a second upload, earlier stories can gain new neighbours.', 'store')),
    stage('Retrieve', 'On request',
      box('paper', 'Source article', 'Read the published snapshot',
        'Use the requested article’s vector, evidence and event membership to look for other reports. Only the enabled searches run.',
        'The retrieval switches apply to this request.'),
      [
        box('vector', 'Vector search', 'HNSW · up to 41', 'For an article request, the HNSW index finds nearby vectors. This approximate nearest neighbour search is one way into the candidate pool.',
          'The ANN branch asks for up to 41 neighbours, which can include the source itself.'),
        box('search', 'Keywords', 'Terms and bigrams',
          'Look up reports that share distinctive words or adjacent word pairs with the source.', 'For each key, take up to five reports at or before the source time and four later ones.'),
        box('entity', 'Entity lookup', 'Name and type',
          'Retrieve articles that contain the same name with a matching entity label.', 'For each key, take up to five reports at or before the source time and four later ones.'),
        box('key', 'Key lookup', 'Explicit events',
          'Look up articles with a specific event identifier extracted from their headlines.', 'For each key, take up to five reports at or before the source time and four later ones.'),
        box('cluster', 'Group lookup', 'Mode C members',
          'Look for other articles in the source’s published event group. A singleton has no group to search.', 'For each key, take up to five reports at or before the source time and four later ones.'),
        box('link', 'Linked articles', 'Outgoing IDs',
          'Add the source article’s outgoing editorial links to the candidate pool.',
          'The ranking step can also recognize a reverse link in a candidate found by another search.'),
      ],
      box('merge', 'Merge candidate IDs', 'Remove source and apply cutoff', 'Also look up keywords, typed names, explicit event keys and event groups. Add outgoing editorial links, merge the IDs and remove the source and anything beyond the time cutoff.',
        'For each key, take up to five reports at or before the source time and four later ones.', 'merge')),
    stage('Score', 'Per candidate',
      box('filter', 'Conflict and duplicate checks', 'Compare facts, titles and URLs',
        'Exclude conflicting facts and near duplicates, including articles that share a URL with the source.',
        'Two reports about the same exam in different years can be rejected as a conflict.'),
      box('clock', 'Recurring reports', 'Deadlines and bulletins',
        'Filter repeated exam deadline notices and recurring bulletins that look like a single developing story.',
        'Two exam deadline notices more than two days apart can be excluded.'),
      box('filter', 'Evidence checks', 'Reject weak or stale matches',
        'Test whether the match is timely, specific or corroborated. Older stories need evidence of a lasting connection.',
        'An editorial link can pass both checks. A shared event key can support an older connection.'),
      [
        box('vector', 'Cosine similarity', 'Weight 0.60',
          'Compare the stored article vectors. Vector similarity still contributes when the ANN retrieval branch is disabled.', 'Example · 0.60 × 0.90 similarity + 0.10 × 0.60 overlap = 0.600'),
        box('text', 'Headline overlap', 'Weight 0.10',
          'Measure normalized overlap between headline terms. This score still contributes when keyword retrieval is disabled.', 'Example · 0.60 × 0.90 similarity + 0.10 × 0.60 overlap = 0.600'),
      ],
      box('math', 'Base score', 'Meaning + headline', 'Add 60% of vector similarity and 10% of normalized headline overlap. These two scores still count when the ANN or keyword retrieval switch is off.',
        'Example · 0.60 × 0.90 similarity + 0.10 × 0.60 overlap = 0.600', 'merge')),
    stage('Boosts', 'Add enabled signals',
      [
        boost('text', 'Headline and lead', 'Add up to 0.20 for normalized word overlap across headlines and opening text. A detail can move into the summary as the story develops. The examples show one addition at a time.', '+', '0.10', '50% overlap', 'Up to +0.20'),
        boost('entity', 'Shared entities', 'Award 0.02 for each shared typed name, up to two. The name and its label must agree. Additional shared names do not raise this contribution above 0.04.', '+', '0.04', 'Two matches', 'Up to +0.04'),
        boost('key', 'Shared key', 'Add 0.06 once if both articles share a specific event key, such as the same case number and year. This clue comes directly from facts in the headline.', '+', '0.06', 'Matching key'),
        boost('cluster', 'Same group', 'Add 0.055 if both reports belong to the same published C event group. This is separate from an explicit event key, so a pair can earn both additions.', '+', '0.055', 'Shared group'),
        boost('link', 'Editorial link', 'A direct link in either direction adds 0.14 once. Links can come from supplied article IDs or a matched “Also Read” reference. V2-C adds this amount to the score.', '+', '0.14', 'Either direction'),
        boost('clock', 'Freshness', 'Add up to 0.10 based on the gap between publication dates. The lift halves every 21 days by default, every 3 days for weather or market terms, and every 120 days for case IDs.', '+', '0.05', 'One half-life', 'Up to +0.10'),
      ],
      box('math', 'Sum the evidence', 'Base + enabled additions', 'Sum the base score and enabled additions. Sort by score and suppress duplicates in the results. V2-C skips popularity and MMR. The total measures ranking evidence and can exceed 1.',
        'Example · 0.600 base + 0.140 link + 0.055 group = 0.795', 'merge')),
    stage('Deliver', 'V2-C results',
      box('list', 'Rank candidates', 'Score, date and article ID',
        'Sort by the combined evidence score. Break ties by newest publication time, then by article ID. V2-C skips popularity and MMR.',
        'The total can exceed 1 because it measures ranking evidence.'),
      box('filter', 'Suppress duplicates', 'Keep distinct results',
        'Check the ranked articles for repetitions as the result list fills. A short list is valid when few distinct reports qualify.',
        'The number requested sets the maximum list size.'),
      box('list', 'Live V2-C results', 'Top 5 with evidence', 'Return the strongest matches with the words, entities, dates and weights behind them. All eight V2-C switches start on. Changing them affects that request only.',
        'Default · 5 stories, up to 20 on request. A short or empty list is valid.', 'end')),
  ];

  const pipelines = {
    saved: { name: 'Precompute', summary: 'Build ranked lists during import and read them on demand.', stages: saved },
    live: { name: 'Live', summary: 'The default hybrid search ranks matches for a selected article.', stages: live },
    v2c: { name: 'Live V2-C', summary: 'Group reports by event, then rank by shared evidence.', stages: v2c },
  };

  const icons = {
    paper: 'M5 3h10l4 4v14H5z M14 3v5h5 M9 12h6 M9 16h4',
    filter: 'M3 4h18l-7 9v6l-4 2v-8z',
    vector: 'M4 16V8m4 12V4m4 13V7m4 12V5m4 10V9',
    text: 'M4 5h16M4 10h12M4 15h16M4 20h8',
    pair: 'M3 4h7v16H3z M14 4h7v16h-7z M7 9h10m-3-3 3 3-3 3',
    db: 'M3 6a9 3 0 1 0 18 0a9 3 0 1 0-18 0v12a9 3 0 0 0 18 0V6M3 12a9 3 0 0 0 18 0',
    search: 'M17 10a7 7 0 1 1-14 0a7 7 0 1 1 14 0m-2 5 6 6',
    merge: 'M4 3v3c0 5 8 4 8 9v6M20 3v3c0 5-8 4-8 9m-4 2 4 4 4-4',
    chart: 'M4 20V9m6 11V4m6 16v-6m5 6H3',
    section: 'M3 5h7l2 3h9v12H3zM7 12h10m-10 4h6',
    link: 'M10 13a4 4 0 0 1 0-6l3-3a5 5 0 0 1 7 7l-3 3m-7-4-6 5a4 4 0 1 0 6 6l5-5a4 4 0 0 0 0-6',
    clock: 'M21 12a9 9 0 1 1-18 0a9 9 0 1 1 18 0M12 7v5l4 2',
    entity: 'M16 8a4 4 0 1 1-8 0a4 4 0 0 1 8 0M4 21v-2a4 4 0 0 1 4-4h8a4 4 0 0 1 4 4v2',
    math: 'M19 7V4H5l8 8-8 8h14v-3',
    key: 'M14 10a5 5 0 1 1 6 1 5 5 0 0 1-6-1L4 20m3-3 2 2m1-5 2 2',
    cluster: 'M14 5a2 2 0 1 1-4 0a2 2 0 1 1 4 0m-2 2v5m-7 4v-4h14v4M8 19H2v-3h6zm14 0h-6v-3h6z',
    shuffle: 'M3 5h3c5 0 7 14 12 14h3m-3-3 3 3-3 3M3 19h3c5 0 7-14 12-14h3m-3-3 3 3-3 3',
    list: 'M4 6h1m4 0h11M4 12h1m4 0h11M4 18h1m4 0h11',
  };

  function icon(path) {
    return `<svg class="desk-icon" aria-hidden="true" viewBox="0 0 24 24"><path d="${path}"/></svg>`;
  }

  function diagram(pipeline) {
    let index = 0;
    return pipeline.stages.map(({ name, caption, rows }, i) => `
      <section class="guide-stage" data-stage="${name}">
        <h3><span>0${i + 1}</span>${name}<small>${caption}</small></h3>
        ${rows.map(row => `
          <div class="guide-row" data-size="${row.length}">
            ${row.map(node => `
              <button type="button" class="guide-box" data-index="${index++}" data-kind="${node.kind}" aria-haspopup="dialog">
                ${icon(icons[node.icon])}
                <span>${node.title}<small>${node.metric}</small></span>
              </button>`).join('')}
          </div>`).join('')}
      </section>`).join('');
  }

  // Round the corners of an orthogonal path, including very short segments.
  function pathThrough(points) {
    let path = 'M' + points[0];
    for (let i = 1; i < points.length - 1; i++) {
      const [x, y] = points[i];
      const [a, b] = points[i - 1];
      const [c, d] = points[i + 1];
      const radius = Math.min(9, Math.hypot(a - x, b - y) / 2, Math.hypot(c - x, d - y) / 2);
      const toward = (u, v) => [x + Math.sign(u - x) * radius, y + Math.sign(v - y) * radius];
      path += `L${toward(a, b)}Q${x},${y} ${toward(c, d)}`;
    }
    return path + 'L' + points[points.length - 1];
  }

  function geometry(row) {
    const nodes = [...row.children];
    const stacked = nodes[0].offsetTop !== nodes[nodes.length - 1].offsetTop;
    return nodes.map(node => {
      const { offsetLeft: left, offsetTop: top, offsetWidth: w, offsetHeight: h } = node;
      return { left, top, right: left + w, bottom: top + h, x: left + w / 2, y: top + h / 2, stacked };
    });
  }

  // On small screens parallel boxes share two side rails. A stacked branch
  // still connects to its parent and its merge, never through its siblings.
  function route(a, b, splitting, gap) {
    const from = [a.x, a.bottom], to = [b.x, b.top];
    if (b.stacked) {
      const rail = b.left - 16, branch = a.bottom + gap;
      return [from, [a.x, branch], [rail, branch], [rail, b.y], [b.left, b.y]];
    }
    if (a.stacked) {
      const rail = a.right + 16, branch = b.top - gap;
      return [[a.right, a.y], [rail, a.y], [rail, branch], [b.x, branch], to];
    }
    if (Math.abs(a.x - b.x) < 1) return [from, to];
    const branch = splitting ? b.top - gap : a.bottom + gap;
    return [from, [a.x, branch], [b.x, branch], to];
  }

  function drawEdges(map) {
    if (!map.offsetWidth) return;
    const rows = [...map.querySelectorAll('.guide-row')].map(geometry);
    const gap = Math.min(20, (rows[1][0].top - rows[0][0].bottom) / 2);
    const paths = [], merges = [], tips = [];
    rows.slice(1).forEach((row, i) => {
      for (const b of row) {
        for (const a of rows[i]) {
          // Animate converging edges from their common end in reverse so
          // pulses stay aligned along the shared part of the line.
          const merging = rows[i].length > 1;
          const points = route(a, b, row.length > 1, gap);
          const d = pathThrough(merging ? points.reverse() : points);
          (merging ? merges : paths).push(`<path d="${d}"/>`);
        }
        tips.push(b.stacked ? `M${b.left} ${b.y}l-7 -4v8Z` : `M${b.x} ${b.top}l-4 -7h8Z`);
      }
    });
    map.querySelector('.guide-wires').innerHTML = `
      <g id="guide-lines">${paths.join('')}</g>
      <g id="guide-merges">${merges.join('')}</g>
      <use class="guide-pulses" href="#guide-lines"/>
      <use class="guide-pulses guide-return" href="#guide-merges"/>
      <path class="guide-arrows" d="${tips.join('')}"/>`;
  }

  function mount(root) {
    if (!root || root.dataset.mounted) return;
    root.dataset.mounted = 'true';
    const map = root.querySelector('.guide-map');
    const toolbar = root.querySelector('.guide-toolbar');
    const motion = root.querySelector('[data-action="motion"]');
    const density = root.querySelector('[data-action="density"]');
    const jump = root.querySelector('.guide-jump');
    const dialog = root.querySelector('.guide-detail');
    const buttons = root.querySelectorAll('[data-pipeline]');
    const chrome = document.querySelector('.wb-chrome');
    const reduced = window.matchMedia('(prefers-reduced-motion: reduce)');
    let pipeline, components;

    function updateOffsets() {
      const top = chrome && getComputedStyle(chrome).position === 'sticky' ? chrome.offsetHeight : 0;
      root.style.setProperty('--guide-top', top + 'px');
      root.style.setProperty('--guide-toolbar', toolbar.offsetHeight + 'px');
    }

    function motionEnabled(enabled) {
      root.dataset.motion = enabled ? 'on' : 'off';
      motion.innerHTML = enabled ? icon('M8 5v14M16 5v14') + 'Pause edges'
        : icon('M6 4l13 8-13 8z') + 'Animate edges';
    }

    function render(id) {
      pipeline = pipelines[id];
      components = pipeline.stages.flatMap(stage => stage.rows.flat());
      buttons.forEach(button => button.setAttribute('aria-pressed', String(button.dataset.pipeline === id)));
      jump.innerHTML = '<option value="">Go to stage</option>' + pipeline.stages
        .map(({ name }, i) => `<option value="${i}">0${i + 1} · ${name}</option>`).join('');
      root.querySelector('.guide-summary').innerHTML = `<strong>${pipeline.name}</strong>
        <span>${pipeline.summary}</span><small>${components.length} components</small>`;
      map.innerHTML = '<svg class="guide-wires" aria-hidden="true"></svg>' + diagram(pipeline);
      drawEdges(map);
    }

    function fromStart(change) {
      const scrolled = toolbar.getBoundingClientRect().top > root.querySelector('.guide-summary').getBoundingClientRect().top;
      change();
      if (scrolled) root.scrollIntoView({ block: 'start' });
    }

    buttons.forEach(button => button.addEventListener('click', () => {
      if (button.getAttribute('aria-pressed') === 'true') return;
      fromStart(() => render(button.dataset.pipeline));
    }));
    jump.addEventListener('change', () => {
      if (jump.value === '') return;
      map.querySelectorAll('.guide-stage')[Number(jump.value)].scrollIntoView({ block: 'start' });
      jump.value = '';
    });
    density.addEventListener('click', () => fromStart(() => {
      const compact = root.classList.toggle('is-compact');
      density.setAttribute('aria-pressed', String(compact));
      drawEdges(map);
    }));
    motion.addEventListener('click', () => motionEnabled(root.dataset.motion !== 'on'));
    reduced.addEventListener('change', () => motionEnabled(!reduced.matches));
    map.addEventListener('click', event => {
      const button = event.target.closest('.guide-box');
      if (!button) return;
      const node = components[button.dataset.index];
      const stage = button.closest('.guide-stage').dataset.stage;
      dialog.querySelector('.guide-explanation').innerHTML = `
        <p class="desk-overline"><i></i>${pipeline.name} / ${stage}</p>
        <h3 id="guide-detail-title">${node.title}</h3>
        <p>${node.body}</p><aside>${node.note}</aside>`;
      dialog.showModal();
    });
    dialog.addEventListener('click', event => {
      if (event.target === dialog) dialog.close();
    });

    render('saved');
    motionEnabled(!reduced.matches);
    const offsets = new ResizeObserver(updateOffsets);
    offsets.observe(toolbar);
    if (chrome) offsets.observe(chrome);
    new ResizeObserver(() => drawEdges(map)).observe(map);
    new IntersectionObserver(([entry]) => {
      root.classList.toggle('in-view', entry.isIntersecting);
    }).observe(map);
  }

  return { mount };
})();
