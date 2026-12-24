/** Read-only maps of the default article pipelines. All copy is local to this file. */
const PipelineGuide = (() => {
  function box(icon, title, metric, body, note, kind = '') {
    return { icon, title, metric, body, note, kind };
  }

  // A row describes logical branches, independent of worker scheduling.
  function group(label, nodes) {
    nodes.label = label;
    return nodes;
  }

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
    return group('Editorial score factors', [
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
    ]);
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
      group('Search and scoring inputs', [
        box('text', 'Keyword index', 'Tokenized article text',
          'Split article text into searchable terms and build the BM25 index.',
          'Rare matches can distinguish two reports about a specific topic.'),
        box('vector', 'BGE-small embeddings', '384 dimensions', 'BGE-small turns each changed article into a vector. Similar stories land near each other even if their headlines use different words. Unchanged stories can reuse stored vectors.',
          'Each embedding contains 384 numbers. The batch also builds a keyword index.'),
        box('pair', 'Pair preparation', '126 tokens per story',
          'Prepare a shorter version of each story for the pairwise model. Each comparison needs room for both articles.',
          'Allow 254 content tokens for embedding and 126 per article in a comparison.'),
      ]),
      box('db', 'Indexed archive', 'PostgreSQL + search indexes',
        'Combine stored articles and reusable vectors with the keyword index for this run.',
        'The batch can revisit older articles affected by a new upload.', 'store')),
    stage('Retrieve', 'Per source article',
      box('paper', 'Source selection', 'New and affected articles',
        'Select the articles whose saved lists need a refresh. New coverage can change the recommendations attached to an older report.',
        'Each selected source goes through both searches.'),
      group('Two ways to find candidates', [
        box('search', 'BM25 keyword search', 'Top 50 by terms',
          'Score matches by term frequency, term rarity and document length. Distinctive words count more than common ones.', 'Take up to 50 candidates from each search before merging the lists.'),
        box('vector', 'Dense search', 'Top 50 by cosine similarity',
          'Compare the source vector to the other vectors to find semantically related reports, including ones that use different words.', 'Take up to 50 candidates from each search before merging the lists.'),
      ]),
      box('merge', 'Reciprocal rank fusion', '1 ÷ (60 + rank)', 'Reciprocal rank fusion adds 1 ÷ (60 + rank) for each list where a story appears. Remove near duplicates and reserve space for strong results from either search.',
        'Reserve 12 fused, 5 dense and 3 keyword slots, then fill up to 40 by default.', 'merge'),
      box('filter', 'Candidate selection', 'Up to 40 distinct matches',
        'Discard near duplicates and keep room for strong matches from each search before filling from the fused list.', 'Reserve 12 fused, 5 dense and 3 keyword slots, then fill up to 40 by default.')),
    stage('Score', 'Per candidate',
      group('Three parts of the base score', [
        box('pair', 'MiniLM-L4 reranker', '55% · cross-encoder', 'The MiniLM-L4 cross-encoder reads the source and a candidate together to judge how closely they relate. The worker scores pairs in batches and can reuse unchanged comparisons.',
          'A candidate with matching words but a different story can drop here.'),
        box('vector', 'Dense percentile', '30% · vector similarity',
          'Convert the candidate’s cosine similarity to its percentile among the comparison scores.', '55% cross-encoder + 30% dense + 15% keywords'),
        box('text', 'Normalized BM25', '15% · keyword relevance',
          'Rescale the BM25 score so that keyword evidence can contribute alongside the two model signals.', '55% cross-encoder + 30% dense + 15% keywords'),
      ]),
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
      box('db', 'Save rankings', 'PostgreSQL · top 10', 'Store the top matches, raw and diverse ranks, and reusable pair scores in PostgreSQL. Precompute can now read the list immediately. Future imports revisit affected older stories.',
        'Default list size · 10 saved matches per source when enough qualify.', 'store'),
      box('list', 'Precompute', 'Read the saved list',
        'When an article is opened, the application looks up its stored recommendations. The expensive pair comparisons already ran during import.',
        'Default list size · 10 saved matches per source when enough qualify.', 'end')),
  ];

  // api/recommendations/live_story.py and src/live_features.py
  const live = [
    stage('Prepare', 'During import',
      box('paper', 'Archive intake', 'Clean and index articles', 'Live indexes the archive during import and builds a list on request. Clean the text and keep article IDs, publication dates, searchable words and editorial links.',
        'A new or edited story can enter the index without rebuilding every recommendation list.', 'start'),
      box('filter', 'Prepare article text', 'Check for a reusable vector',
        'Clean the headline and article text. Compare the embedding input with the last import.',
        'Only a change to the embedding input requires a new vector.'),
      group('Article search signals', [
        box('vector', 'BGE-small embeddings', '384 dimensions', 'Convert the article text into a vector so Live can find reports with similar meaning.',
          'Unchanged articles reuse their saved vector.'),
        box('text', 'Story references', 'Terms, IDs and links',
          'Index the article’s words and keep precise references such as a case number, an election year or an editorial link.',
          'These features can connect reports even if their titles differ.'),
      ]),
      box('db', 'Searchable archive', 'PostgreSQL + pgvector',
        'Store vectors and story references with each article. Live looks up the candidates when a reader requests recommendations.',
        'A new or edited story can enter the index without rebuilding every recommendation list.', 'store')),
    stage('Retrieve', 'On request',
      box('filter', 'Article and filters', 'Cutoff, year and section',
        'Load the source article. Apply the requested year, section and publication cutoff. Hybrid mode combines all available branches. Dense only uses vectors. Lexical only skips vector retrieval.',
        'The size of this pool influences which vector search runs.'),
      group('Four ways to find related articles', [
        box('vector', 'Vector search', 'HNSW or exact', 'When a reader opens an article, PostgreSQL looks up its stored vector. The HNSW index quickly finds approximate neighbours. Small filtered pools can use an exact comparison.',
          'Exact search threshold · 12,000 articles in the filtered pool.'),
        box('search', 'Full-text search', 'GIN · ts_rank_cd',
          'PostgreSQL uses the GIN index to find story terms. Its cover density score rewards matching words that occur close together. Live normalizes the score before combining it with other evidence.',
          'Normalized keyword score = raw score ÷ (raw score + 0.10). A raw score of 0.10 becomes 0.50.'),
        box('key', 'Identifier lookup', 'Shared story IDs',
          'Look for shared, specific identifiers to catch direct developments that use different words.', 'Default hybrid search · Up to 50 results per branch, including dense search.'),
        box('link', 'Link lookup', 'Editorial references',
          'Look for editorial links in either direction. A linked story still needs supporting evidence.', 'Default hybrid search · Up to 50 results per branch, including dense search.'),
      ]),
      box('merge', 'Merge by article ID', 'Up to 80 candidates', 'Combine branch ranks with reciprocal rank fusion. Reserve space for strong identifier, link and keyword matches. Exclude the source and collapse duplicate hits into one entry per article.',
        'Keep up to 80 candidates after merging the searches.', 'merge')),
    stage('Score', 'One route per match',
      box('filter', 'Eligibility and match type', 'Check dates, facts and overlap', 'Reject near duplicates, conflicting identities and dates beyond the cutoff. Classify direct developments and related features separately from broader topic matches.',
        'Broader coverage needs at least two independent shared terms and supporting evidence.'),
      group('Possible match types', [
        box('link', 'Direct development', 'Starts at 0.70',
          'A precise story ID or a corroborated editorial link can establish a direct development.',
          '0.70 + 0.16 × strength + 0.07 × similarity + 0.04 × normalized keywords'),
        box('pair', 'Related feature', 'Starts at 0.30',
          'Independent shared terms and strong semantic similarity can qualify a feature. In keyword-only mode the normalized word score carries 60%.',
          'Hybrid · 0.30 + 0.65 × similarity + 0.05 × normalized keywords'),
        box('section', 'Broader topic', 'Starts at 0.20',
          'When too few close matches qualify, broader coverage can fill the remaining slots. It needs independent shared terms and supporting evidence.',
          'Hybrid · 0.20 + 0.25 × similarity + 0.05 × normalized keywords'),
      ]),
      box('math', 'Base relevance', 'Match-specific formula',
        'Use the formula for the selected match type, then apply the enabled boosts.',
        'A related feature with similarity 0.80 and keyword score 0.60 starts at 0.850.', 'merge')),
    stage('Boosts', 'Per candidate',
      editorialBoosts(true), product),
    stage('Deliver', 'Live results',
      box('shuffle', 'MMR diversity', 'Balance relevance and variety', 'Maximal marginal relevance (MMR) checks how much each new pick repeats earlier picks. It chooses a set that still prioritizes the strongest story connections.',
        'Two nearly identical reports can give way to a report and a related feature.'),
      box('list', 'Relevance ordering', 'Broader topics last',
        'Order the chosen articles using their final score within each priority group.',
        'More precise matches appear before broader topic matches.'),
      group('Information returned with the list', [
        box('chart', 'Confidence estimate', 'Display only',
          'After selection, use relevance and up to two matching retrieval branches to estimate confidence. Turning this off shows the raw ranking score.',
          'Confidence never changes which articles are selected or their order.', 'optional'),
        box('section', 'More from the section', 'Only if slots remain',
          'When too few matches qualify, look up additional popular stories from the section. Exclude the source and ranked matches. Order these extras by similarity when the source has a vector.',
          'Extra reading appears separately below the ranked list.', 'optional'),
      ]),
      box('list', 'Live results', 'Top 10 with reasons', 'Return the selected stories with their scores, match evidence and timing details. Keep extra section stories separate.',
        'Live defaults to 10 matches. The reader can request 3 to 15.', 'end')),
  ];

  // live_pipline_v2/{build,ingestion,clustering,evidence,retrieval,ranking}.py
  const postingWindow = 'For each key, check up to five reports at or before the anchor, the next four and the two newest later reports.';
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
      group('Worker outputs', [
        box('vector', 'BGE-small embeddings', '384 dimensions', 'The model worker turns article text into a vector. V2-C uses these numbers both to find similar reports when grouping events and to retrieve candidates later.',
          'The worker can return the 384-number vector and GLiNER names in the same batch.'),
        box('entity', 'GLiNER entities', 'Up to 8 typed names', 'Extract typed names from the text. Keeping the type with the name helps distinguish a person from a place with the same spelling.',
          'Keep up to eight distinct typed names as evidence per story.'),
      ]),
      box('db', 'Stage the batch', 'Align vectors and names by ID',
        'Check the order of the worker response and keep the model outputs with their original articles. With checkpoints enabled, completed batches can be resumed.',
        'The import prepares batches before publishing the updated archive.', 'store'),
      group('Article evidence', [
        box('text', 'Text evidence', 'Headline, lead and bigrams',
          'Extract keywords and pairs of adjacent words from the text. Keep headline and lead evidence for comparison at request time.',
          'A term that moves from the headline into the lead can still support a match.'),
        box('key', 'Event keys', 'Exam years and case IDs',
          'Build explicit keys from specific facts in the headline, such as an exam and year or a case number.', 'A case number and year can connect two headlines that use different wording.'),
        box('link', 'Story links', 'Linked IDs and Also Read',
          'Collect supplied article IDs and resolve matching “Also Read” references so the index can connect related reports.',
          'A link in either direction can add evidence during scoring.'),
      ]),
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
      group('Six ways to find related articles', [
        box('vector', 'Vector search', 'Saved IDs or live HNSW', 'The “Use saved similarities” switch lets you reuse IDs from the current archive or a recent search. Switch it off to run a fresh HNSW search on every request. Both methods rank the candidates live.',
          'The ANN branch asks for up to 41 neighbours, which can include the source itself.'),
        box('search', 'Keywords', 'Terms and bigrams',
          'Look up reports that share distinctive words or adjacent word pairs with the source.', postingWindow),
        box('entity', 'Entity lookup', 'Name and type',
          'Retrieve articles that contain the same name with a matching entity label.', postingWindow),
        box('key', 'Key lookup', 'Explicit events',
          'Look up articles with a specific event identifier extracted from their headlines.', postingWindow),
        box('cluster', 'Group lookup', 'Mode C members',
          'Look for other articles in the source’s published event group. A singleton has no group to search.', postingWindow),
        box('link', 'Linked articles', 'Outgoing IDs',
          'Add the source article’s outgoing editorial links to the candidate pool.',
          'The ranking step can also recognize a reverse link in a candidate found by another search.'),
      ]),
      box('merge', 'Merge candidate IDs', 'Remove source and apply cutoff', 'Also look up keywords, typed names, explicit event keys and event groups. Add outgoing editorial links, merge the IDs and remove the source and anything beyond the time cutoff.',
        postingWindow, 'merge')),
    stage('Score', 'Per candidate',
      box('filter', 'Conflict and duplicate checks', 'Compare facts, titles and URLs',
        'Exclude conflicting facts and near duplicates, including articles that share a URL with the source.',
        'Two reports about the same exam in different years can be rejected as a conflict.'),
      box('clock', 'Recurring reports', 'Deadlines and bulletins',
        'Filter repeated exam deadline notices and recurring bulletins that look like a single developing story.',
        'Two exam deadline notices more than two days apart can be excluded.'),
      box('filter', 'Evidence checks', 'Reject weak or stale matches',
        'Test whether the match is timely, specific or corroborated. Reports years apart need evidence of a lasting connection.',
        'An editorial link can pass both checks. A shared event key can support an older connection.'),
      group('Two parts of the base score', [
        box('vector', 'Cosine similarity', 'Weight 0.60',
          'Compare the stored article vectors. Vector similarity still contributes when the ANN retrieval branch is disabled.', 'Example · 0.60 × 0.90 similarity + 0.10 × 0.60 overlap = 0.600'),
        box('text', 'Headline overlap', 'Weight 0.10',
          'Measure normalized overlap between headline terms. This score still contributes when keyword retrieval is disabled.', 'Example · 0.60 × 0.90 similarity + 0.10 × 0.60 overlap = 0.600'),
      ]),
      box('math', 'Base score', 'Meaning + headline', 'Add 60% of vector similarity and 10% of normalized headline overlap. These two scores still count when the ANN or keyword retrieval switch is off.',
        'Example · 0.60 × 0.90 similarity + 0.10 × 0.60 overlap = 0.600', 'merge')),
    stage('Boosts', 'Add enabled signals',
      group('Evidence added to the base score', [
        boost('text', 'Headline and lead', 'Add up to 0.20 for normalized word overlap across headlines and opening text. A detail can move into the summary as the story develops. The examples show one addition at a time.', '+', '0.10', '50% overlap', 'Up to +0.20'),
        boost('entity', 'Shared entities', 'Award 0.02 for each shared typed name, up to two. The name and its label must agree. Additional shared names do not raise this contribution above 0.04.', '+', '0.04', 'Two matches', 'Up to +0.04'),
        boost('key', 'Shared key', 'Add 0.06 once if both articles share a specific event key, such as the same case number and year. This clue comes directly from facts in the headline.', '+', '0.06', 'Matching key'),
        boost('cluster', 'Same group', 'Add 0.055 if both reports belong to the same published C event group. This is separate from an explicit event key, so a pair can earn both additions.', '+', '0.055', 'Shared group'),
        boost('link', 'Editorial link', 'A direct link in either direction adds 0.14 once. Links can come from supplied article IDs or a matched “Also Read” reference. V2-C adds this amount to the score.', '+', '0.14', 'Either direction'),
        boost('clock', 'Freshness', 'When relevance is close, prefer newer coverage. The newest eligible match gains 0.01 points. Each 365 days further back halves that bonus.', '+', '0.005', '365 days earlier', 'Up to +0.01'),
      ]),
      box('math', 'Sum the evidence', 'Base + enabled additions', 'Sum the base score and enabled additions. Sort by score and suppress duplicates in the results. V2-C skips popularity and MMR. The total measures ranking evidence and can exceed 1.',
        'Example · 0.600 base + 0.140 link + 0.055 group = 0.795', 'merge')),
    stage('Deliver', 'V2-C results',
      box('list', 'Rank candidates', 'Score, date and article ID',
        'Sort by the combined evidence score. Break ties by newest publication time, then by article ID. V2-C skips popularity and MMR.',
        'The total can exceed 1 because it measures ranking evidence.'),
      box('filter', 'Suppress duplicates', 'Keep distinct results',
        'Check the ranked articles for repetitions as the result list fills. A short list is valid when few distinct reports qualify.',
        'The number requested sets the maximum list size.'),
      box('list', 'Live V2-C results', 'Top 5 with evidence', 'Open Ranking evidence to see which GLiNER names matched, which event details agreed and how many points each added.',
        'For a shared event, select “Why were these grouped?” to compare each later article with the first report.', 'end')),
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
          <div class="guide-step">
            ${row.label ? `<fieldset class="guide-group"><legend>${row.label}</legend>` : ''}
            <div class="guide-row" data-size="${row.length}">
              ${row.map(node => `
                <button type="button" class="guide-box" data-index="${index++}" data-kind="${node.kind}" aria-haspopup="dialog">
                  ${icon(icons[node.icon])}
                  <span>${node.title}<small>${node.metric}</small></span>
                </button>`).join('')}
            </div>
            ${row.label ? '</fieldset>' : ''}
          </div>`).join('')}
      </section>`).join('');
  }

  function mountDesign(root) {
    const routes = ['v2c', 'saved', 'live'];
    let route = routes[0], stageIndex = 0, index = 0, timer;
    root.innerHTML = `
      <header class="flow-head">
        <div><small>DESIGN / ARTICLE RECOMMENDATIONS</small><h1>From article to recommendations</h1></div>
        <div class="flow-routes" role="group" aria-label="Pipeline">${routes.map(id =>
          `<button data-route="${id}">${pipelines[id].name}</button>`).join('')}</div>
        <p></p>
      </header>
      <div class="flow-track" role="group" aria-label="Stages"></div>
      <div class="flow-body">
        <aside>
          <div class="flow-controls"><button data-move="-1" aria-label="Previous step">&larr;</button>
            <button class="flow-play">Play</button><button data-move="1" aria-label="Next step">&rarr;</button></div>
          <article aria-live="polite"></article>
        </aside>
        <div class="flow-map"></div>
      </div>`;
    const get = selector => root.querySelector(selector);
    const play = get('.flow-play');
    const stages = () => pipelines[route].stages;
    const steps = () => stages()[stageIndex].rows.flat();
    const last = () => stageIndex === stages().length - 1 && index === steps().length - 1;
    function pause() {
      clearInterval(timer);
      timer = null;
      play.textContent = last() ? 'Replay' : 'Play';
    }
    function explain() {
      const item = steps()[index];
      root.querySelectorAll('[data-step]').forEach(b =>
        b.setAttribute('aria-pressed', String(+b.dataset.step === index)));
      get('article').innerHTML = `<small>${stages()[stageIndex].name} / ${index + 1} of ${steps().length}</small>
        <h2>${item.title}</h2><p>${item.body}</p><footer>${item.note}</footer>`;
      get('[data-move="-1"]').disabled = !stageIndex && !index;
      get('[data-move="1"]').disabled = last();
      if (last() || !timer) pause();
    }
    function draw() {
      const pipeline = pipelines[route];
      get('header p').textContent = pipeline.summary;
      root.querySelectorAll('[data-route]').forEach(b =>
        b.setAttribute('aria-pressed', String(b.dataset.route === route)));
      get('.flow-track').innerHTML = pipeline.stages.map((s, i) =>
        `<button data-stage="${i}" aria-pressed="${stageIndex === i}"><b>0${i+1} &middot; ${s.name}</b>${s.caption}</button>`).join('');
      let n = 0;
      get('.flow-map').innerHTML = stages()[stageIndex].rows.map(row =>
        `<div class="flow-row">${row.label ? `<small>${row.label}</small>` : ''}
          ${row.map(item => `<button data-step="${n++}">${icon(icons[item.icon])}
            <span><b>${item.title}</b>${item.metric}</span></button>`).join('')}</div>`).join('');
      explain();
    }
    function advance(direction) {
      index += direction;
      if (index >= 0 && index < steps().length) return explain();
      stageIndex += direction;
      index = direction > 0 ? 0 : steps().length - 1;
      draw();
    }
    root.onclick = event => {
      const button = event.target.closest('button');
      if (!button) return;
      if (button === play && timer) return pause();
      pause();
      const {route: id, stage, step, move} = button.dataset;
      if (move) return advance(+move);
      if (step !== undefined) {
        index = +step;
        explain();
        if (get('aside').getBoundingClientRect().top < 0) get('aside').scrollIntoView({block:'center'});
        return;
      }
      if (button === play) {
        if (last()) { stageIndex = index = 0; draw(); }
        play.textContent = 'Pause';
        timer = setInterval(() => advance(1), 8500);
        return;
      }
      if (id) route = id;
      stageIndex = Number(stage || 0);
      index = 0;
      draw();
      if (!id) get('[data-stage="' + stageIndex + '"]').focus({preventScroll:true});
    };
    new MutationObserver(() => {
      if (root.classList.contains('hidden')) pause();
    }).observe(root, {attributes:true, attributeFilter:['class']});
    document.addEventListener('visibilitychange', () => { if (document.hidden) pause(); });
    draw();
  }

  function mount(root, initial = 'saved') {
    if (initial === 'design') return mountDesign(root);
    if (!root || root.dataset.mounted) return;
    root.dataset.mounted = 'true';
    const map = root.querySelector('.guide-map');
    const toolbar = root.querySelector('.guide-toolbar');
    const motion = root.querySelector('[data-action="motion"]');
    const density = root.querySelector('[data-action="density"]');
    const jump = root.querySelector('.guide-jump');
    const dialog = root.querySelector('.guide-detail');
    const buttons = root.querySelectorAll('[data-pipeline]');
    const presentation = root.closest('#vc-map');
    const chrome = !presentation && document.querySelector('.wb-chrome');
    const detailTitle = dialog.getAttribute('aria-labelledby');
    const reduced = window.matchMedia('(prefers-reduced-motion: reduce)');
    let pipeline, components;

    function updateOffsets() {
      const top = chrome && getComputedStyle(chrome).position === 'sticky' ? chrome.offsetHeight : 0;
      root.style.setProperty('--guide-top', top + 'px');
      root.style.setProperty('--guide-toolbar', toolbar.offsetHeight + 'px');
    }

    const previous = root.querySelector('[data-action="previous"]');
    const next = root.querySelector('[data-action="next"]');
    const full = root.querySelector('[data-action="full"]');
    const explanation = document.createElement('p');
    explanation.className = 'guide-narration';
    explanation.setAttribute('role', 'status');
    let boxes = [], index = -1, timer = null, playing = false;

    function controls() {
      full.hidden = index < 0;
      previous.disabled = index <= 0;
      next.disabled = index >= boxes.length - 1;
      motion.textContent = playing ? 'Pause' : index < 0 ? 'Play walkthrough'
        : index === boxes.length - 1 ? 'Replay' : 'Resume';
    }

    function pause() {
      clearTimeout(timer);
      playing = false;
      controls();
    }

    function showStep(position) {
      clearTimeout(timer);
      index = position;
      const active = boxes[index];
      const node = components[index];
      boxes.forEach((box, i) => {
        box.classList.toggle('guide-upcoming', i > index);
        box.classList.toggle('guide-current', i === index);
      });
      toolbar.append(explanation);
      explanation.textContent = `Step ${index + 1} of ${boxes.length}. ${node.title}. ${node.body}`;
      controls();
      updateOffsets();
      // Keep the group heading in view while the highlighted item is on its first row.
      const group = active.closest('.guide-group');
      const target = group && active.offsetTop === group.querySelector('.guide-box').offsetTop
        ? group : active;
      target.scrollIntoView({block: 'start', behavior: reduced.matches ? 'instant' : 'smooth'});
      if (playing) {
        const readingTime = Math.max(6500, (node.body.split(/\s+/).length + 5) * 340);
        timer = setTimeout(() => index + 1 < boxes.length ? showStep(index + 1) : pause(), readingTime);
      }
    }

    function showAll() {
      pause();
      index = -1;
      explanation.remove();
      boxes.forEach(box => box.classList.remove('guide-upcoming', 'guide-current'));
      controls();
    }

    function render(id) {
      showAll();
      pipeline = pipelines[id];
      components = pipeline.stages.flatMap(stage => stage.rows.flat());
      buttons.forEach(button => button.setAttribute('aria-pressed', String(button.dataset.pipeline === id)));
      jump.innerHTML = '<option value="">Go to stage</option>' + pipeline.stages
        .map(({ name }, i) => `<option value="${i}">0${i + 1} · ${name}</option>`).join('');
      root.querySelector('.guide-summary').innerHTML = `<strong>${pipeline.name}</strong>
        <span>${pipeline.summary}</span><small>${components.length} components</small>`;
      map.innerHTML = diagram(pipeline);
      boxes = [...map.querySelectorAll('.guide-box')];
      controls();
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
      showAll();
      map.querySelectorAll('.guide-stage')[Number(jump.value)].scrollIntoView({ block: 'start' });
      jump.value = '';
    });
    density.addEventListener('click', () => fromStart(() => {
      const compact = root.classList.toggle('is-compact');
      density.setAttribute('aria-pressed', String(compact));
    }));
    full.addEventListener('click', () => fromStart(showAll));
    previous.addEventListener('click', () => { pause(); showStep(index - 1); });
    next.addEventListener('click', () => { pause(); showStep(index + 1); });
    motion.addEventListener('click', () => {
      if (playing) { pause(); return; }
      playing = true;
      showStep(index < 0 || index === boxes.length - 1 ? 0 : index);
    });
    document.addEventListener('visibilitychange', () => { if (document.hidden) pause(); });
    map.addEventListener('click', event => {
      const button = event.target.closest('.guide-box');
      if (!button) return;
      pause();
      const node = components[button.dataset.index];
      const stage = button.closest('.guide-stage').dataset.stage;
      dialog.querySelector('.guide-explanation').innerHTML = `
        <p class="desk-overline"><i></i>${pipeline.name} / ${stage}</p>
        <h3 id="${detailTitle}">${node.title}</h3>
        <p>${node.body}</p><aside>${node.note}</aside>`;
      dialog.showModal();
    });
    dialog.addEventListener('click', event => {
      if (event.target === dialog) dialog.close();
    });

    render(initial);
    presentation?.addEventListener('close', showAll);
    const offsets = new ResizeObserver(updateOffsets);
    offsets.observe(toolbar);
    if (chrome) offsets.observe(chrome);
    new IntersectionObserver(([entry]) => {
      if (!entry.isIntersecting) pause();
    }).observe(root);
  }

  return { mount };
})();
