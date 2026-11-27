## Pre-launch review (2026-10-28)

Numbers below were computed on the 50K vocabulary with a one-off Python
script that mirrors `embeddings.js` (unit-normalized vectors,
query = normalize(b − a + c), cosine top-n). The script is not in the repo
yet. Smoke tests: 35/35 passed then (39/39 as of 2026-11-18).

### Needs a decision from timv (undisclosed choices that change results)

- [x] **Analogies exclude the three input words.** `embeddings.js:88` passes
  `new Set([a, b, c])` to `mostSimilar`. With the inputs kept, the top answer
  for man : woman :: X is X itself for every occupation in the table (doctor,
  programmer, boss, scientist, nurse, teacher, homemaker, assistant) and for
  king. For doctor, "nurse" is second. This is the critique in Nissim, van
  Noord & van der Goot (2020), "Fair is better than sensational: man is to
  doctor as woman is to doctor". The doctor → nurse example depends on this
  choice and the article doesn't mention it. Decide how to present it.
  - Scores with nothing removed (cosine to normalize(b − a + c)):
    king 0.84, queen 0.77, monarch 0.68; doctor 0.87, nurse 0.77,
    physician 0.72; homemaker 0.91, housewife 0.74; programmer 0.85,
    educator 0.59.
  - What depends on it: all analogy plots (king, doctor before/after, "Try
    your own", explorer default): the answer words shown, the highlight and
    the parallelogram's 4th corner. Also the "Try your own" sentence and
    "Also:" list (shown after clicking ?), the occupation table, and the prose
    at `index.html:279`, `:353`, `:359`, `:366`. `:353` is false as written:
    "the nearest neighbor to doctor + (woman − man) is nurse"; it's doctor.
  - Prior work: the rule comes from Mikolov et al.'s analogy test (word2vec,
    gensim). Linzen (2016, RepEval) found that without it, the nearest word
    to a* − a + b is b in 93% of cases. Bolukbasi et al. searched for whole
    pairs (x, y) with ‖x − y‖ ≤ 1 rather than solving a : b :: c : ?.
    Nissim et al. recommend reporting the full top-N whenever a rank-N word
    is reported.
  - Decision (timv, 2026-11-02): keep the exclusion.
  - [x] Disclosed. `index.html:279` now says the answer leaves out a, b and c,
    that otherwise it's usually c (Linzen, 2016), gives king 0.84 vs queen
    0.77, and notes the rule is standard since Mikolov et al. (2013) and can
    make analogies look more striking (Nissim et al., 2020). The false doctor
    sentence (`:353`) now gives doctor 0.87, nurse 0.77, physician 0.72, and
    says the gendered association is nurse outranking physician. The explorer
    help says `?` leaves out a, b and c. A comment on `analogy()` in
    `embeddings.js` explains the rule. Linzen and Nissim et al. were added to
    References.
  - [x] The "after steering" sentences (`:359`, `:366`) now say the result is
    guaranteed (see the k item below). Showing top-3 lists with scores in the
    table was proposed but not adopted.

- [ ] **The analogy plots show the wrong word as closest to the query.** In
  100-D the query is closest to the input word (king; doctor). In the MDS
  layout the plots use, the closest is the excluded-rule answer:
  - man:woman::king: queen is nearest in 2D and 3D; king isn't among the 4
    nearest in 2D.
  - man:woman::doctor: nurse is nearest in 2D and 3D; in 2D, doctor is 5.9×
    farther than nurse.
  - 2D keeps only 40–42% of the variation for these word sets.
  So the plot appears to confirm the answer that only wins because the input
  word is removed. Options: label nearby words with their 100-D similarity
  to the query (overlaps the Visual Design TODO); add a caveat; or lay out
  analogy plots in a 2D slice through the query, c and the top answer, which
  keeps those three distances exact. Recommendation (pending timv): slice +
  labels.

- [ ] **k = 10 with 10 steering pairs truncates nothing.** `index.html:495`
  calls `emb.steer(GENDER_PAIRS, 10)` with 10 pairs, so the whole span of
  the difference vectors is projected out. The text at `index.html:324` says
  truncation "focuses on the dominant directions", but no truncation happens.
  - steered(woman) = steered(man) exactly (distance 0.0, was 0.58). The same
    goes for every defining pair (she/he, girl/boy, female/male, ...).
  - So every "after steering" man : woman :: X query equals steered(X), and
    the answer is X's nearest neighbor in the steered space. The after-column
    of the analogy table and "both man→woman and woman→man yield physician"
    hold by construction.
  - Scatter eigenvalues: 1.942, 1.211, 0.693, 0.216, 0.165, 0.097, 0.088,
    0.067, 0.051, 0.023. The top 1/2/3 hold 43% / 69% / 85% of the trace.
  - Options: use k = 1–3 (Bolukbasi et al. used k = 1), or keep k = 10 and
    say plainly what it does.
  - The explorer does the same: `Math.min(10, validPairs.length)` is always
    full rank for ≤ 10 pairs.
  - Results by k (2026-11-02, 50K, input words excluded as in the article):

    |                        | before    | k=1           | k=2           | k=3           | k=10          |
    |------------------------|-----------|---------------|---------------|---------------|---------------|
    | man:woman::doctor      | nurse     | physician     | physician     | physician     | physician     |
    | man:woman::nurse       | nurses    | physician     | nurses        | nurses        | doctor        |
    | man:woman::homemaker   | housewife | schoolteacher | schoolteacher | schoolteacher | schoolteacher |
    | woman:man::doctor      | dr.       | nurse         | nurse         | nurse         | physician     |
    | woman↔man distance     | 0.579     | 0.441         | 0.429         | 0.381         | 0.000         |

    The other five occupations (programmer, boss, scientist, teacher,
    assistant) give the same answer at every k. The prose claim "both
    man→woman and woman→man yield physician" (`index.html:359`) only holds at
    k = 10. At k = 1–3, woman:man::doctor still returns "nurse".
  - Decision (timv, 2026-11-18): keep k = 10 and the plain linear-algebra
    method. k is "just a silly hyperparameter"; the issue is whether the
    learned direction generalizes, and the article should admit it doesn't
    fully, not try to solve it.
  - [x] Disclosed (2026-11-18). `:359` now says the physician result is
    guaranteed: woman/man is a steering pair and steering makes the two
    vectors identical, so the analogy reduces to doctor's nearest neighbor.
    A new paragraph after the plot tests a pair steering never saw:
    king : queen :: doctor still gives nurse, lead over physician 0.17 → 0.05
    (same at 10K and 50K; reproduced with the article's JS). `:366` says the
    table's "after" column is each occupation's nearest neighbor. The
    Discussion drops "surgical" and adds a paragraph: the direction must be
    learned, can be a poor fit (describes the examples, or the concept isn't
    linear), and the fit should be measured on held-out pairs; cites Gonen &
    Goldberg (2019) and Wang et al. (2020). The old sentence on the linear
    assumption was folded into that paragraph. Belrose et al. (2023, LEACE)
    added as a pointer next to Ravfogel et al. All three added to References.
  - [ ] Still open: the `:324` paragraph still describes truncation as
    focusing on the dominant directions (left as is per timv). The explorer's
    `~` steering is full rank for ≤ 10 pairs, so the user's pairs become
    identical; not disclosed in the explorer help.

- [ ] **Arrow anchors and analogy query points are part of the MDS input.**
  `buildFromDSL` (`index.html:845`) adds two synthetic anchor points per
  direction arrow, plus the analogy query point, to the word list before MDS.
  The text says each plot is "MDS on a small, hand-picked set of words".
  Measured effect (|cos(MDS axis 1, arrow direction)|, then the 2D % explained):
  - superlatives: 0.88 → 0.94; 31.3% → 33.6%
  - size pairs: 0.59 → 0.78; 36.4% → 37.2%
  - gender pairs: 0.44 → 0.52; 38.6% → 38.3%
  Options: fit MDS on the words only and place the arrow afterwards, or
  disclose it in the text.

- [x] **Missing words are dropped silently in the article plots.**
  `buildFromDSL` filters out-of-vocabulary words, pairs and analogies with no
  warning (`warnMissing` is only called from `flatWords`, which only the
  subspace animation uses). It also does `if (!dirVec) continue` and returns
  null when no steering pair is valid. The hero filters the same way.
  Today this only matters at 10K, where "miniature" is missing, so the size
  plot silently loses the miniature/giant pair. (Checked every word in the
  DSL constants and JS word lists: nothing missing at 50K.) The 10K file is
  the top 10K words plus 27 must-have words. The explorer does show "not
  found" visibly. Options: show a note on the plot, or fail loudly.
  - Done (2026-11-19, timv chose the note). `noteMissing()` in `index.html`
    puts a line under any plot, table or chart that leaves a word out: "Not
    among the 10K words, so left out of this plot: miniature. Any pair or
    analogy that uses it is left out too." It covers every `buildFromDSL`
    plot (display words, steering pairs, analogies, direction pairs), the
    hero, the subspace animation, the occupation table and the bar chart,
    and also logs to the console. `steer()` now throws on a missing pair word
    or K > number of pairs instead of skipping; `init` shows that error in
    the loading overlay. Neither fires with the shipped vocabularies. Tests:
    no notes at 50K; at 10K exactly one, on the size plot, naming miniature.

- [x] **MDS can't detect negative eigenvalues.** `mds()` (`embeddings.js:193`)
  takes the SVD of the double-centered matrix B and treats singular values as
  eigenvalues. Singular values are never negative, so the `Math.max(0, ·)`
  guards (`embeddings.js:237`, `viz.js:46`, `viz.js:1215`) never fire, and a
  negative eigenvalue would come back as a positive one and count toward
  "% explained". Harmless in theory for Euclidean distances, but unchecked.
  Proposal: get the sign from uᵀBu (or use a symmetric eigensolver) and fail
  loudly if a negative eigenvalue is larger than rounding error.
  - Not needed (2026-11-19, timv's point): every MDS input here is Euclidean
    distances between real vectors (words, steered words, synthetic anchors,
    query points), so B = X_c X_cᵀ is PSD and its eigenvalues can't be
    negative in exact arithmetic. Only rounding-size negatives are possible,
    and those come back as rounding-size positives, which changes nothing.
    It would matter only if non-Euclidean distances (e.g. cosine) were ever
    passed in.

### For after launch: does the gender direction generalize? (2026-11-18)

timv decided not to solve this before launch (see the k item). Findings, all
at 50K, input words excluded. Steering pairs = the 10 GENDER_PAIRS; held-out
pairs = the 11 GENDERED_WORDS pairs not among them (queen/king, actress/actor,
mom/dad, mother/father, sister/brother, aunt/uncle, heiress/heir,
duchess/duke, niece/nephew, madame/sir, feminine/masculine). The analysis
scripts were in a session scratchpad, not the repo.

- [ ] **Held-out gender direction** (top eigenvector of the 11 held-out pair
  differences; cos 0.72 with the top steering direction). Occupation spread
  along it (mean |score − mean| over 22 occupations): 0.165 before, 0.059 /
  0.049 / 0.047 at k = 1 / 3 / 10. A random direction gives 0.065. The order
  of occupations survives: rank correlation with before 0.76 / 0.66 / 0.69;
  an unrelated direction gives about 0 (95th percentile 0.47).
- [ ] **The top steering direction mixes in word frequency.** Masculine words
  project at −0.4 to −0.5 on it, feminine words near 0; "the" projects at
  −0.42, and the most-male-side words are sports terms (defensive, tackle,
  nfl). female/male has no component on it. Matches Wang et al. (2020).
- [x] **The "Which Words Changed Most?" chart is misleading.** Done
  2026-11-19: the sentence now reads "Words with large shifts had a large
  component in the gender subspace; words with small shifts were already
  mostly orthogonal to it." "Identifying Subspaces" now says "We name
  $\mathcal{B}$ after the pairs used to find it: gendered pairs give the
  gender subspace, size pairs the size subspace." (First version named only
  gender, in the generic paragraph that follows the size example; fixed.)
- [x] **"Direction" no longer names the 10-dimensional subspace** (2026-11-27).
  Steering removes a $k = 10$ subspace, but four places called it a
  direction: the hero caption, "Gender is not the only such direction", the
  Discussion's "Steering is only as good as the direction it removes..."
  (three uses), and "shows up as a direction we can find and remove". All
  now say "subspace" (the size-example line now says "concept"). Kept
  "direction" where it means one vector: difference vectors, eigenvectors,
  the plot arrows (top eigenvector), the animation (one direction in 2D),
  and Ravfogel et al.'s "every direction a classifier can exploit". Left
  alone: "word frequency distorts the learned direction" (Wang et al. 2020),
  since rewording would change a claim about their paper without checking
  it. Tests 56/56.

- [x] **Margin note defining "direction" and "subspace"** (2026-11-27). The
  article used both words without defining either. A margin note at the
  first body use ("If gender is captured by a low-dimensional subspace")
  says a direction is a unit vector and is the one-dimensional case of a
  subspace. Checked in headless Chrome: math renders, no overlap with the
  eigenvalue bars on desktop; hidden on phones like the other margin notes.
  Tests 56/56.

- [x] **Generic math made consistent** (2026-11-19). The k paragraph now
  says "our 10 gendered pairs" (it followed the size example, so "our 10
  defining pairs" was ambiguous). The animation's step text in `viz.js`
  wrote $C = \tfrac{1}{2}\sum d_i d_i^T$; it now matches the article,
  $\mathbf{C} = \sum_{i=1}^{p} \mathbf{d}_i \mathbf{d}_i^\top$, with bold
  $\mathbf{d}_i$. The `steer()` comment in `embeddings.js` claimed np.cov
  of a pair gives $d d^\top$ (it gives $d d^\top / 2$); reworded to state
  the scatter matrix the code computes. No change to any result: a constant
  factor does not change the eigenvectors. Tests 56/56. (timv
  chose to keep the name "gender" over "concept" or "the identified
  subspace"; the chart and its ranking are unchanged.) It ranks words
  by distance moved, which is their distance from the origin within the
  removed subspace, not how gendered they are. At k = 1, manager moves most
  (0.51) and mother barely moves (0.03). The text says "Words with large
  shifts had a large gender component."
  At the article's k = 10 (checked 2026-11-19): the shift is a monotone
  function of the length of the word's component in the 10-D subspace
  (shift² = 2 − 2√(1 − c²)). Its rank correlation with |score on the top
  direction| over the 26 chart words is 0.09. Mother moves 2nd most (0.60)
  with a top-direction score of +0.03.
  Baseline (same day): "the" moves 0.59, league and game 0.61, vs manager
  0.62 at the top of the chart. Median over the 10K most frequent words
  0.40; gendered words from held-out pairs 0.54. So the plot is right about
  how much steering changed each word, and gender is part of it; only the
  "large gender component" reading is wrong. timv found my first rewrite
  ("a large shift is not by itself evidence that a word is gendered") made
  the plot sound meaningless; proposed instead: "Words with large shifts had
  a large component in the removed subspace. Gendered words tend to move
  more than others, but the subspace holds more than gender: "the" moves
  about as far as manager, the occupation at the top of the chart."
  timv (later the same day): that version, and a follow-up citing homemaker,
  "undermine the entire method". He's right that they overweighted the
  flaw: the top direction holds 27% of held-out gendered pairs' differences
  (random direction 1%), and gendered words move more than common words.
  Also, the 0.09 rank correlation and the homemaker example compare against
  the top-direction score, which itself mixes in non-gender signal, so they
  are not a clean test of the chart. Current proposal: keep the sentence,
  say "component in the gender subspace", and add one clause pointing to
  the Discussion's admission that the subspace is not purely gender.
- [ ] **The occupation table is mostly near-ties.** Most answers are plurals
  or near-synonyms (bosses, programmers, researcher, student) that win by
  0.01–0.05. Only doctor → nurse and homemaker → housewife are clearly
  gendered.
- [ ] **More pairs help; the leftover is linear.** Adding 45 gendered pairs
  (55 total; 5 more were dropped as missing from 50K: policewoman/policeman,
  lass/lad, landlady/landlord, womanhood/manhood, gals/guys), k = 1: cos with
  the held-out direction 0.72 → 0.91, occupation spread 0.028, "the" moves
  0.29 instead of 0.42. Classifiers trained on the 55 pairs' words, tested on
  the 22 held-out words (chance 11): after steering with the article's 10
  pairs, logistic regression gets 22 (k = 1) and 21 (k = 10); with 55 pairs
  at k = 1 it gets 12, RBF SVM 12, 5-NN 10. king : queen :: doctor still
  gives nurse in every setting (lead 0.06 with 55 pairs). Caveats: one
  split, 22 test words, pairs chosen by Claude.
- [x] **Dropped the claim that the subspaces are interpretable** (2026-11-19).
  The label "gender" comes from the pairs we chose, and at k = 10 the
  subspace is just the span of the 10 pair differences. Reworded the
  first and size paragraphs of "Identifying Subspaces" (pairs share a
  direction; dropped "organizes many words across the space"; "not the only
  such direction") and the first and last paragraphs of "Discussion"
  ("directions learned from example pairs"; core idea restated; cut "the
  geometry that encodes meaning is the geometry we can edit").
  Checks behind it (50K, 15 held-out gendered pairs): the top direction
  holds 27% of a held-out pair's squared difference on average (random
  direction 1%, size pairs 4%), but 1–4% for wife/husband,
  feminine/masculine, ladies/gentlemen. The 2nd direction ranks militant
  groups (pkk, hezbollah) against chatty words (everybody, maybe); the 3rd
  has her, she, sister, mother and female names at one end and chatty words
  at the other. So the subspace is not all gender. (Corrected 2026-11-19: I
  first told timv "only the 1st reads as gender" after looking at the 2nd
  alone.) Tests 50/50.
- [ ] **Open: say what the direction ranks?** The words at its two ends
  (she: pregnancy, babies, divorced, mothers, female names; he: nfl,
  tackle, league, players, male names) are the most direct answer to
  "what does this subspace mean": gender mixed with newswire topic.
  Ask timv whether a sentence on this belongs in "Identifying Subspaces".

### Live-site bugs

- [x] **The analogy query marker (×) froze in 3D.** The 3D rotation loop
  (`EmbeddingViz._startRotation` → `tick`) moved circles, labels, arrows and
  lines, but not `text.query-marker`, so the × stayed put while its "query"
  label and dashed line rotated (measured: 24.5 px apart, then 35.5 px one
  second later).
  - Fixed: `tick` now updates the query markers too. The × stays on its label
    (0.0 px) while rotating. Added smoke test `testQueryMarker3D`.
- [x] **An ordinal rendered as raw LaTeX.** `$i\textsuperscript{th}$` in the
  scatter-matrix paragraph showed up raw ("KaTeX parse error: Undefined
  control sequence: \textsuperscript"), because KaTeX doesn't support
  `\textsuperscript`. The project CLAUDE.md prescribed that form.
  - Fixed: now `$i$<sup>th</sup>` (the convention from timv's
    conditional-poisson-sampling memory); CLAUDE.md updated to match.
    `testMathRendering` now also fails if any prose shows a raw `$`.
- [x] **400K button returns 404.** `glove-large.bin` is gitignored, and at
  157 MB it's over GitHub's 100 MB file limit. Remove the button or host the
  file elsewhere.
  - Fixed (2026-11-19): removed both 400K buttons and the `large` entry in
    `SIZES`. CLAUDE.md says the 400K file is local-only. Test: no
    `data-size="large"` element.
- [x] **Phone layout (checked at 390 px):**
  - [x] The page scrolled sideways (scrollWidth 610 px). Fixed: the occupation
    bar chart fits its container (22 px columns on desktop, 13 px on a phone,
    with vertical labels when columns are under 18 px); display equations
    scroll inside their own box (`.katex-display { overflow-x: auto }`) and use
    1em math under 600 px. scrollWidth is now 390.
  - [x] The eigenvalue bars sat on top of plot points (4 plots). Fixed: under
    768 px they sit below the plot, right-aligned.
  - [x] The hero was blurry on high-DPI screens.
    - Fixed: added `renderer.setPixelRatio(window.devicePixelRatio)` in
      `renderHero3D`. Checked in headless Chrome: at 390 px @2x the canvas now
      renders at 708×1000 for a 354×500 area; desktop @1x is unchanged.
  - [x] The hero cut off words at the edges, and its legend was hidden on
    narrow screens. Fixed for canvases under 600 px: `renderHero3D` searches
    for the closest camera distance at which every dot and label (measured
    text width) stays inside the canvas at all 72 sampled orbit angles, and
    scales labels with distance to 0.8× their desktop on-screen size. The
    phone canvas is 0.8× as tall as wide (was 354×500). The legend now shows
    as a block above the hero. Desktop framing is unchanged.
  - [x] Justified text left large gaps on narrow screens. Fixed: `p` and `li`
    are left-aligned under 600 px.
  - [x] The loading overlay's vocabulary buttons ran off-screen. Fixed: the
    progress bar is `min(300px, 80vw)` and the buttons wrap.
  - Tests: a 390 px page checks for no sideways scroll and no eigenvalue bars
    over plot points.
  - [ ] Still open: the steering equation (`index.html:344`) is wider than a
    phone, so readers scroll it sideways inside its box. Splitting it at
    "where" would fit. Because the hero has to fit every orbit angle, the
    cloud fills only ~60% of the phone canvas width.
  - [ ] Seen on desktop (1400 px, pre-existing, not changed): the hero clips
    labels at the top at some angles, and the hero legend's right edge runs
    ~30 px past the window.
- [x] **`lsi.html` is deployed but unlinked and unstyled.** It loads
  `css/blog.css`, which returns a 404 on Pages. Remove it from the deploy, or
  fix the CSS path and link it.
  - Fixed (2026-11-19, timv: remove from deploy): a step in
    `.github/workflows/deploy.yml` deletes `article/lsi.html` and
    `article/js/lsi.js` before upload. Both stay in the repo and work under
    `blog dev`. Noted in CLAUDE.md.
- [ ] Remove the draft banner (last step before launch).
- [ ] **The loading overlay hides the whole article until the vectors
  arrive.** `#loading-overlay` is a fixed full-screen layer, so readers can't
  read any prose until the 20 MB file has downloaded (2.2 s locally; much
  longer on a slow connection). Consider rendering the prose immediately and
  showing per-plot placeholders instead.
- [ ] **Old animations keep running after a vocabulary switch** (from
  reading the code; not measured). `renderHero3D` removes the old canvas but
  never calls the old hero's `destroy()`, so its animation loop and WebGL
  context stay alive. `buildVisualizations` resets `vizInstances = []` without
  stopping the old plots' rotation loops. A switch from 50K to 10K was checked
  in a headless browser: it shows one hero canvas and one SVG per plot, with
  no errors.
  Update (2026-11-19): the loops now stop. Plots and the hero pause while off
  screen, and a removed canvas or SVG counts as off screen. Measured: with
  three plots left in 3D, then a switch to 10K, a quiet spot in the article
  runs 0 animation frames per second. Still open: the old hero's WebGL
  context is never disposed and the old plot objects are not released.
- [x] **3D plots got stuck on phones** (timv, 2026-11-19: "glitchy/clunky/
  getting stuck"). The SVG had no `touch-action`, so the browser took a drag
  over for page scrolling and sent `pointercancel` after 2 moves; the code
  only handled `pointerup`, so the plot thought the drag never ended and
  stopped rotating. Fixed: 3D plots set `touch-action: pan-y pinch-zoom`
  (horizontal drag turns, vertical swipe scrolls the page) and treat
  `pointercancel` like `pointerup`. Checked with emulated touch on all three
  3D implementations: all 15 moves arrive, the drag turns the plot, auto-spin
  resumes after 3 s, a vertical swipe scrolls 135 px.
- [ ] Seen while fixing the above, not changed: in 2D, `d3.zoom` takes
  one-finger swipes over a plot for panning, so on a phone the page doesn't
  scroll when the finger lands on a plot. On desktop the mouse wheel over a 2D
  plot zooms the plot instead of scrolling the page. timv said desktop feels
  fine; phone 2D not discussed.
- [x] **Loading screen: thin vertical lines and "110%".** The lines came from
  blog.css (`body>div>div { border-right }`, its sidebar layout) matching the
  overlay's blocks; the overlay now sets `border: none`. The 110%: GitHub
  Pages gzips the .bin files, so Content-Length (18.6 MB) is the compressed
  size while the stream yields 20.45 MB. `SIZES` now carries each file's
  uncompressed `bytes`; `loadEmbeddings` uses it (and ignores Content-Length
  when the response is compressed) and throws if the file size differs. A
  test checks `bytes` against the files.
- [x] **2D <-> 3D switch wasn't seamless** (timv: "the hope was that the
  spinning would be seamless"; and 3D -> 2D should animate, not jump).
  Measured before (largest dot move in one frame): EmbeddingViz plots 2 px /
  8 px but via a different "best-matching" view; SteeringViz 166 px / 194 px;
  subspace animation 83 px / 145 px. New `OrbitView` in `viz.js`: 2D and 3D
  share one scale and canvas; 3D is drawn as project(blend(P2, P3, s) * k,
  angle, tilt), and since classical MDS nests (the 3D layout's first two
  coordinates are the 2D layout), s = 0, k = 1, angle = tilt = 0 is exactly
  the 2D plot. 2D -> 3D animates depth, tilt and zoom over 900 ms while the
  spin ramps up; 3D -> 2D turns back the short way and flattens. Now
  EmbeddingViz and SteeringViz peak at 5–13 px per frame mid-animation and
  return to the 2D layout with 0 px error. 1D <-> 3D goes through 2D. In 3D
  the wheel scrolls the page (pan/zoom is reattached on return to 2D, which
  the old code didn't do). Test: `testSeamlessDimSwitch`.
  - [x] The subspace animation (`renderSubspaceAnimation`, 2D/3D only; its
    1D is disabled) rebuilt its scene on a switch (83 px / 145 px jumps).
    Done 2026-11-19: rewritten as `SubspaceAnimation` on `DimView`. The
    layout is (x, y, w3 z), and `subspaceScene` recomputes the direction,
    steered points, perpendicular line and plane from it every frame. The
    line lies in the plane: it fades out as the plane fades in. Each step's
    quantities (opacities, how far arrows and words have moved) ease over
    time, so a click or a switch mid-step continues from where things are.
    Probe and test: at every step, 2D -> 3D -> 2D lands 0 px off; the largest
    per-frame move of a visible element is about 8 px. Arrows are drawn
    paths (no SVG markers). The step text moved out of the SVG into a div
    below it, sized to the longest step so the page doesn't shift between
    steps (on narrow phones the old 36 px box could cut off a third line).
    Test: `testSubspaceAnimation`.
  - [x] SteeringViz 1D <-> 2D redrew without animation. Fixed by the item
    below.
- [x] **All of 1D, 2D, 3D should switch seamlessly** (timv: "all of {1D, 2D,
  3D} × {1D, 2D, 3D} should have seamless transitions"). Before, 1D <-> 2D
  in EmbeddingViz animated but kept the 2D canvas height (the 1D strip sat
  at the top of an empty canvas) and swapped label anchors mid-way;
  SteeringViz redrew. Now `DimView` (replaces `OrbitView`) holds one state
  { w1, w2, w3, angle, tilt, k, H }: points at project(k (w1 P1 + w2 P2 +
  w3 P3), angle, tilt) on a canvas H tall, with P1, P2, P3 the 1D/2D/3D
  layouts as zero-padded 3-vectors in one unit (MDS nests, so each view is
  a setting of these numbers). Every switch animates the state over 900 ms;
  the canvas height animates too; 1D labels turn from vertical to upright.
  EmbeddingViz and SteeringViz now build their SVG once and position
  everything in one `_draw(state)` (EmbeddingViz no longer uses `render2D`).
  Probe over all six ordered pairs on 4 plots: every return to 1D/2D lands
  0 px from where that view was, and at 60 fps the largest per-frame move is
  about 13–35 px mid-animation. Test: `testSeamlessDimSwitch` walks
  2→1→3→2→3→1→2 on both plot types.
- [x] **Arrowheads glitching** (timv, 2026-11-19; not reproduced in headless
  Chrome stills or screencast). EmbeddingViz arrowheads are now paths drawn
  with their line each frame (`arrowHeadPath`) instead of SVG markers: same
  triangle, but they shrink on lines shorter than twice the head (in 2D the
  6 px feminine→masculine arrow had a 9 px head; as a spinning arrow passes
  through zero length a marker can flip) and work the same in every
  browser. The subspace animation still uses markers.
  Update (2026-11-19): the subspace animation draws its heads the same way
  now. And at 4x zoom the line showed through its own semi-transparent head
  as a darker stripe; each arrow is now an opaque line and head in a group
  that carries the transparency.
- [x] **Animation "a little jittery"** (timv, 2026-11-19). Changes: the spin
  advances by elapsed time instead of a fixed angle per frame (uneven frames
  made the speed uneven); `_draw` sets the canvas height only when it
  changes (it was set every frame) and reuses cached selections;
  `svg.plot text` uses `text-rendering: geometricPrecision` so moving labels
  don't snap to whole pixels. Headless trace of the first 2D -> 1D: steady
  16.7 ms frames, height eases 465 -> 200 px in steps of at most 13 px.
  Not confirmed on timv's machine yet.
  Update (2026-11-19), more changes:
  - Switches used d3's cubic in-out easing, whose peak speed is 3x the
    average, so the middle of a long move skipped 13–36 px per frame. All
    animated moves now use smoothstep (peak 1.5x). A turn back from 3D to
    face-on starts at the current spin speed instead of stopping dead
    first, and a large turn takes up to 1.5x longer. Peak per-frame moves
    on gender-pairs: 13 -> 7 px (2D -> 3D), 16 -> 7 (3D -> 2D), 19 -> 10
    (-> 1D).
  - Plots spinning off screen, and the hero, kept drawing every frame and
    competed with the plot being watched. They now pause off screen. First
    version read the observer's oldest entry instead of the latest, and a
    plot switched to 3D right after loading stopped spinning after the
    switch. Caught in a probe, not by the suite (it waits 60 s, by which
    time entries arrive one at a time). Fixed, with
    `testSpinRightAfterLoad` (fails on the bug, passes on the fix) and
    `testOffscreenPause`.
  - The hero's OrbitControls (three r128) turns and damps by a fixed amount
    per frame: twice as fast on 120 Hz screens, uneven when frames are.
    Both are now scaled by the frame's duration.
  - After a drag, the SVG plots' spin restarted at full speed 3 s after
    release; it now eases in over about a second (the hero already did,
    through damping).
- [x] **The subspace animation's direction didn't match its caption**
  (2026-11-19). The step-3 text says "The top eigenvector of C", but the code
  used the normalized sum of the pair differences: 0.7° apart in the 2D
  layout. It now takes the top eigenvector of the 3x3 scatter (oriented
  along the sum). Test: `testSubspaceAnimation` checks the drawn direction
  against the eigenvector of the drawn differences.
- [x] **Subspace animation step 5 ended differently in 2D and 3D**
  (2026-11-19). 2D faded out the dashed components and the perpendicular
  line; 3D kept them and the plane. To switch seamlessly the two had to agree:
  both now keep them, so the final picture shows w, its component along the
  direction, and where it landed. Easy to change if timv prefers the old 2D
  ending.
- [x] **Dimension selector** (2026-11-19): it found the clicked bar with
  `indexOf(eigenvalue)`, which picks the wrong bar when two eigenvalues are
  equal; it now uses the bar's position. In the subspace animation, clicking
  the disabled 1D bar left the selector showing 1D while the plot stayed 2D.

### Smaller items

- [ ] The doctor "after" plot's edit box shows the same plot definition as
  "before" (`DSL_DOCTOR_AFTER`), with no sign that it uses steered vectors.
  Consider adding the `~` line so the definition says what the plot does.
- [ ] Gender is defined by four different pair sets: 10 `GENDER_PAIRS` for
  steering, 14 `GENDERED_WORDS` for the arrow plot, the first 8 of those for
  the animation, and 3 in the prose example. Unify them or explain why they
  differ.
- [ ] The profession bar chart and steering plot include wife, husband,
  mother and father, which aren't occupations.
- [ ] **Our steering differs from Bolukbasi et al.'s debiasing, but the
  article implies they are the same** ("This operation is called
  'debiasing' in Bolukbasi et al."). Checked against the NeurIPS PDF
  (`references/bolukbasi2016.pdf`, pp. 5-7, 2026-11-19): their Neutralize
  projects only the gender-neutral words N; gender-specific words (218 from
  dictionary definitions, extended to 6,449 by a linear SVM, Sec. 5) are not
  neutralized, and Equalize then centers each equality set (e.g.,
  grandmother/grandfather) within B so that neutral words are equidistant
  from its members. We project every word and have no Equalize, which is
  why woman and man become identical. Their Step 1 scatter, with each
  defining set centered on its mean, gives the same subspace as ours for
  pairs. Soft debiasing (Step 2b) adds a term that preserves inner products
  between all word vectors, with lambda = 0.2. Fig. 2 compares the
  eigenvalue decay with that of ten random unit vectors. Decide whether to
  say this in the article.
- [ ] Label collisions in the superlatives plot (strong/short/stronger/shorter
  overlap). Label collisions were marked [SKIP] under Visual Design; noting
  again only because they get much worse on phones.
- [x] Unmeasured claim at `index.html:324`: removing 10 of 100 dimensions
  "leaving the remaining structure intact". Could be measured, e.g. as
  nearest-neighbor overlap for non-gendered words before and after steering.
  Done 2026-11-19 by cutting rather than measuring: "this removes 10 of the
  100 dimensions." The Discussion's "leaving everything else largely
  intact" became "leaves the rest of each vector unchanged, apart from
  renormalization."
- [ ] **The `~ label:` form from the DSL spec silently drops the first pair.**
  `~ steer: she - he, woman - man` parses "steer: she" as a word, and the
  pair is then filtered out. The article's own DSL constants don't use a
  label, but the spec below does. Hyphenated words (e.g. "x-ray") also break
  in any line that contains " - ".
- [ ] Dead code: `render3D` (the old Three.js inline 3D), `render1D` and
  `renderSteering2D` in `viz.js` are exported but never called. The
  click-to-expand handler is a stub that returns null, with the original in a
  comment, and four click-to-expand tests are commented out in `test.mjs`.
  Delete it, or keep it for re-enabling?
- [ ] Test gaps: nothing covers phone width, vocabulary switching, steering
  results, the 400K button, or the hardcoded prose claims. (The prose claims
  hold at both 10K and 50K: king → queen, doctor → nurse, and doctor →
  physician after steering. Added 2026-11-18: king : queen :: doctor gives
  nurse after steering, lead over physician 0.17 → 0.05.) Merged here: a
  duplicate entry saying the same thing.
- [x] References: BERT was cited as arXiv:1810.04805, but it was published at
  NAACL 2019.
  - Fixed: the References entry now says "In *NAACL*", and both BERT links
    (margin note and References) point to the ACL Anthology page
    (https://aclanthology.org/N19-1423/).
  - Same for the other papers with free published versions: GloVe
    (D14-1162), Zhao et al. (D18-1521) and Ravfogel et al.
    (2020.acl-main.647) now link to the ACL Anthology, and Bolukbasi et al.
    to the NeurIPS proceedings. Mikolov et al. (arXiv only) and Harris (DOI)
    are unchanged; the "GloVe" name still links to the project page.
- [x] If the input-word exclusion gets discussed, add Nissim et al. (2020,
  *Computational Linguistics*) to the references.
  - Done with the exclusion disclosure (2026-11-02).
- [ ] The co-occurrence figure is taken from the CS224U slides and linked as
  the source. Check whether reusing it is fine, or redraw it.
- [ ] No social-preview metadata (`og:title`, `og:image`) and no publication
  date on the page. Match whatever the blog does.
  - Date done (2026-11-27): the header shows "Nov 27, 2026" above the byline,
    with the blog's `<time datetime=... pubdate>` markup. Change it to the
    launch date when the draft banner comes off.
  - Closing block done (2026-11-27): "Questions & citation" footer copied from
    the blog's `template.html` (origin/master; the local blog checkout at
    `~/projects/blog/main` is behind and lacks it), with BibTeX key
    `vieira2026steering` as `build.py` would generate it. Its styles come from
    `/blog/css/blog.css`. The local blog checkout was fast-forwarded to
    origin/master (2026-11-27), so `blog dev` now serves those styles too.
  - "How this article was made" note added (2026-11-27) after the
    Acknowledgments paragraph, adapted from the testing-randomized-algorithms
    post, plus its "open an issue" line (steering-embeddings is public, issues
    on). Left out that post's second sentence ("Every numerical claim ... is
    checked by a test"): it would be false here. The tests check rendering and
    interaction, not the numbers in the prose (e.g. 0.87/0.77/0.72 and the
    0.17 -> 0.05 lead in "Steering in Action"). Open for timv: add a test that
    checks those numbers so the sentence can go in.
  - Reworded (2026-11-27, timv's pick): "The ideas, the framing, and the final
    editorial decisions are mine" -> "The framing and the final editorial
    decisions are mine." The method is Bolukbasi et al.'s and the article grew
    out of a homework co-written with David Mueller, so "the ideas" overclaimed.
  - Renamed (2026-11-27, timv's pick): the "Acknowledgments" heading is now
    "Closing Remarks", since the section also holds the how-it-was-made note
    and the issue link. `testAcknowledgments` matches either heading.
  - Social-preview metadata still open.
- [ ] **Not yet reviewed:** most of `viz.js` (2.5K lines), including the
  subspace-animation math, the 2D→3D view search, and the steering-plot
  rendering. Also no desktop visual pass beyond the smoke tests, and no
  browser other than headless Chrome.
- [ ] The "far more aligned than random" claim (`index.html:308`) holds:
  woman−man vs she−he 0.64, woman−man vs queen−king 0.44, she−he vs
  queen−king 0.58. Random word-pair differences (top 20K words, 5000 draws):
  mean 0.00, 99th percentile 0.31. Consider putting these numbers in the text.
- [x] **Stale entries below** (each checked against the current code).
  - Done (2026-11-19): each entry now has a dated "Update" note in place
    saying what is true now; the DSL spec has one note at its top.
  - Questions / aspect ratio: "See checklist below". There is no such
    checklist.
  - Questions / truncation: wrong answer (correction added in place).
  - Interactivity / steering transition: "Added `renderSteering2D`". That
    function is no longer called; `SteeringViz` replaced it.
  - Interactivity / explorer: "Click-to-expand ... all work". The feature is
    disabled.
  - Interactivity / parallelogram: "in `buildAnalogyViz`". That function was
    removed in the DSL refactor; it's `buildFromDSL` now.
  - Interactivity / eigenvalue bars: the one-time fading "click bars" hint is
    gone. Only a hover tooltip remains ("Click to switch dimensions").
  - Interactivity / profession ranking: says horizontal orange bars, labels on
    the left, values on the right. Now it's vertical steel-blue bars with
    rotated labels, and values appear only on hover.
  - Content / MDS math: "step-by-step derivations (double centering, ...)".
    These were later replaced by a short classical-MDS paragraph with no
    derivation.
  - Content / Discussion and Boo-boos / acknowledgements: "dt-cite",
    "dt-appendix". Distill is gone; there's a plain References list now.
  - Math review / analogy explanation: "rewrote as bias cancellation ...
    log co-occurrence ratios". The current text has neither.
  - Polish / alignment: "Used Distill's `l-body-outset`". It's custom CSS now.
  - Polish / click-to-expand in all dimensions, neighbors persist, neighbor
    styling in 1D/3D: the feature is disabled, and the 3D part (Three.js
    raycasting, spheres) refers to the dead `render3D`.
  - Polish / auto-orbit (`controls.autoRotate`) and larger 3D labels
    (Three.js sprites): inline 3D is D3 SVG now; Three.js is only used for
    the hero.
  - Technical polish / opening paragraph: describes the "queen closer to king
    than bicycle" opening. The article is back to the dictionary paragraph
    (commit 2003639).
  - Technical polish / Large (400K): "Enabled". It works locally only and
    returns 404 on the live site.
  - Plot DSL spec: says `= link` but the code uses `= connect`. Says
    `~ steer: ...` but a label isn't supported (see above). The "Doctor after
    steering" spec has a `~` line, but the code passes `emb: steered`.
  - Plot DSL / "Add syntax help to the explorer": partly done. The article
    lists `word - word`, `?` and `>`, but not `~` or `=`.

## Questions:

- [x] Is there a good reason to use Three.js for the hero visualization? Yes — keep it.

- crtical assessment of the fidelty of the math and code.

- [x] do we truncate the svd in subspace identification (the text suggests that we do)?  Why?
  - Yes. `steer(pairs, K=10)` keeps top-K eigenvectors. The scatter matrix has rank ≤ number of pairs, so higher components are noise. K=10 captures the dominant concept directions. This is a parameter the article should discuss (see "No discussion of how k is chosen" below).
  - Correction (2026-10-28): with 10 pairs and K=10, nothing is truncated.
    See "k = 10 with 10 steering pairs truncates nothing" under Pre-launch review.

- [x] should we set the aspect ratio to be more equal?  does that make any sense?
  - Yes. Equal aspect (1 data-unit = same pixels on both axes) is correct for MDS since it preserves distances. Implemented as default for all plots. See checklist below.
  - Update (2026-11-19): there is no checklist below; equal aspect is the default in the D3 plots.

- should we try to quantify how much of the variance is accounted for in
  directions and sterring moves?  (would putting an uncertainty cone around an
  arrow make sense?  Showing the numerical value would also be nice.)

- [ ] Should k be a parameter readers can vary (e.g., a slider), with a
  visualization of how it affects things? (timv, 2026-11-19: parked, come
  back to it later.) Starting points: the table of analogy answers across k
  in the "k = 10 with 10 steering pairs truncates nothing" item under
  Pre-launch review (two answers change between k = 3 and k = 10, a range
  the table doesn't sample, and woman/man only become identical at k = 10),
  and the eigenvalue bars already drawn next to each plot. Related to the
  2026-11-18 decision to keep k = 10 and not frame the limitation around k.
  Note: those bars show MDS variance (1d/2d/3d), not the spectrum of C, which
  the article never shows.
  Check (2026-11-27, numpy reimplementation of steer()/analogy(), 50K words;
  reproduces the article's nurse-over-physician lead of 0.17 at k = 0 and
  0.05 at k = 10). No k un-genders doctor: king : queen :: doctor gives
  nurse at every k from 0 to 10; the lead falls 0.17, 0.12 (k = 1), 0.10
  (k = 3), then 0.05 from k = 7 on. Held out = the 11 GENDERED_WORDS pairs
  that are not steering pairs. The share of their difference vectors
  (squared length) inside the subspace: 0.30 at k = 1, 0.42 at k = 3, 0.47
  at k = 10, so more than half of held-out gender lies outside it at every
  k. Applied to doctor (male : female :: doctor), 10/11 held-out pairs give
  nurse at k = 0 to 5, still 7/11 at k = 10. Spectrum of C: 1.94, 1.21,
  0.69, then 0.22 and below, so the drop after 3 matches where the held-out
  share levels off. Training pairs merge gradually, not only at k = 10: mean
  cosine within a steering pair 0.77 (k = 0), 0.86 (k = 1), 0.96 (k = 3),
  0.98 (k = 5), 1.00 (k = 10). Script was in the session scratchpad
  (`k_sweep.py`), not the repo.
  Parked (timv, 2026-11-27), with these suggestions on record:
  (1) The animation shows k = 1 (one direction, and a 2D picture can show
  no more), and its caption says "projecting that direction out", but every
  result after it uses k = 10; nothing tells the reader. A caption sentence
  would: "The animation removes one direction, the top eigenvector; the
  steering below removes the top 10 at once, with the same projection."
  (2) One Discussion sentence answers "what if you removed more
  directions?": no k from 1 to 10 makes king : queen :: doctor stop giving
  nurse. (3) No slider in the main text: every number there is for k = 10
  (the 0.17 -> 0.05 lead, "this result is guaranteed", the analogy table,
  the profession chart) and would need "at k = 10" or live updates. If
  readers get a k setting, put it in the Explore section's plot definitions
  (after the DSL parser rewrite).

- [ ] Bootstrap the steering pairs to estimate how sensitive the subspace
  is to its data. (timv, 2026-11-19: parked, come back to it later.)
  Notes for when we do: resample the 10 pairs with replacement, refit, and
  compare each refit to the full fit, e.g. the cosine between top directions,
  principal angles between subspaces, or how often analogy answers and word
  rankings change. Resampled sets have duplicate pairs, so their rank can be
  below 10, and at k = 10 the extra eigenvectors would be arbitrary.
  `steer()` only checks k against the number of pairs, not the rank, so it
  would not catch this. With only 10 pairs, leave-one-pair-out is a simpler
  alternative. Same spirit as the "uncertainty cone around an arrow" question
  above.
  - timv (2026-11-19): maybe the subspace method has its own notion of
    error bars, as Gaussian processes do. Notes (from memory, not yet
    checked against any paper; read the originals before relying on them):
    the plain eigendecomposition has none, but a probabilistic version of
    PCA would give a likelihood, and with a prior a posterior over
    subspaces. A cheaper signal is already on the page: a direction is
    unstable when its eigenvalue is close to the next one, and ours are
    43% / 27% / 15% of the total. Caveat for this and the bootstrap: both
    treat the pairs as random draws from some population of pairs, but
    they are hand-picked, and neither says whether the subspace captures
    gender.

- [ ] Add "keep" pairs whose distances steering should not change, e.g.
  the/an. (timv, 2026-11-19: idea, parked with the k and bootstrap ones.)
  Today steering does change them: the-an 0.65 -> 0.74, of-in 0.72 -> 0.81,
  while table-chair and river-lake barely move (50K, k = 10). Bolukbasi et
  al. do not use keep pairs to choose the subspace. Their soft debiasing
  preserves dot products between all words, but only after the subspace is
  fixed (`references/bolukbasi2016.pdf`, p. 7). Folding keep pairs into the
  fit would pick directions where gender pairs differ a lot and keep pairs
  differ little: maximize v'C_gender v / v'C_keep v, a generalized eigenvalue
  problem. With few keep pairs C_keep is singular, so this needs a
  regularizer: a new setting to disclose.

- [ ] Set aside (timv, 2026-11-27: "leaning toward abandoning this color
  stuff for now"); notes kept below in case it comes back.
  Idea (timv, 2026-11-19): find a color subspace from color-associated
  words (mustard, olive, cream, wine, gold, ...), separate from e.g. food vs
  not food, and plot the words colored by their color. Quick check (50K,
  174 single-word xkcd color names with RGB from matplotlib, ridge
  regression to CIELAB, all numbers held out by 10-fold CV, ridge strength
  picked by internal CV): there is a linear color signal but it is weak.
  Held-out R^2 0.07 / 0.08 / 0.20 for L*, a*, b* (shuffled colors: 0).
  CORRECTION (same day): I first reported "median hue error 42 degrees vs 90
  for random"; predicting the mean color for every word also gets 42, so
  that measure showed nothing. Fairer measure, the direction of each word's
  color away from the mean color: model 53 degrees off, shuffled colors 93
  (best of 20: 80). Wikipedia's List of colors (A-F, G-M, N-Z; 916 rows)
  gives only 139 single-word names in the 50K vocabulary (most names are
  multi-word, and those often contain a basic color word, which would leak
  the answer); 7 names exist only with a qualifier ("Gold (metallic)") and
  were skipped. Union with xkcd: 238 names, Wikipedia's color on the 75
  overlaps: R^2 0.03 / 0.11 / 0.16, direction error 54 vs 92 shuffled.
  Observation, not tested: the top (yellow) end of the predicted plot is
  maize, squash, corn, pumpkin, sunflower, mushroom, while the words
  "yellow" and "canary" land elsewhere, which looks like the food confound
  timv worried about. Scripts and figures were in a session scratchpad
  (`color_subspace2.py`, `color_union.png`).
  Prior work (read 2026-11-19; venue PDFs in `references/`):
  Abdou et al. 2021 (CoNLL, aclanthology.org/2021.conll-1.9) map color
  terms from a color-naming survey into CIELAB (lasso linear map and RSA);
  significant alignment for BERT/RoBERTa/ELECTRA and for static fastText;
  warm colors align better than cool ones. Rubinstein et al. 2015 (ACL,
  P15-2119): category properties of nouns are predicted far better than
  color (GloVe 300d: "a fruit" F 0.8, "is yellow" 0.14; Table 1). Paik et
  al. 2021 (EMNLP, 2021.emnlp-main.63): reporting bias; "green banana" is
  332% more frequent than "yellow banana" in Google Books Ngrams; LM color
  tracks text more than perception. Not read (paywalled): Grand et al. 2022,
  Nature Human Behaviour, doi 10.1038/s41562-022-01316-8. Also downloaded,
  less color-specific: Lucy & Gauthier 2017 (W17-2810).

- is there a measure we can use for how well an analogy worked?  (For example,
  the man:woman analogies after gender steering should all be mostly junk and
  that should be something we can test for ideally.)

- There are some cool examples (e.g., city:zipcode) and useful content in to
  draw from https://nlp.stanford.edu/projects/glove/

- Are there places that could use visual aids?  (An example of a missing visual
  aid is the matrix factoriization.)

- Are there places that are lacking mathematical detail or rigor?  (E.g., matrix
  factorization, and MDS explanation are a bit weak.)

- AI explanation of surprising analogies — currently an "explain?" link that
  opens Perplexity with a pre-filled query. Inline display would be better but
  blocked by CORS (can't fetch from perplexity.ai in the browser). Options:
  - **Link out to Perplexity** (current) — works, no server needed, but leaves the page.
  - **Proxy server** — would allow inline display but breaks "runs entirely in the browser."
  - **Perplexity API** — requires API key, not free, can't embed key in client JS.
  - **iframe** — Perplexity blocks framing (X-Frame-Options).
  - Could revisit if we ever add a backend, or if a free chat API with CORS support appears.


## Remember this

- Please make sure that when transition between 1d <-> 2d <-> 3d plots that
  there isn't an unncessary change in zooming.  We worked really hard to getting
  this detail right in previous iterations - I would hate for that to get lost
  in this change.

  [SKIP] TODO [2026-03-31 Tue] This issue reemerged when we switched to using equal
      aspect ratio.


## Layout

- [ ] Show an embedding visualization as early as possible — ideally right under
      the first paragraph, before the co-occurrence matrix explanation. Give the
      reader something concrete before the theory. Options:
      - Show raw embedding vectors for a few words (e.g., cat, dog, king, queen)
        as 100-dimensional lists of numbers. Then show that cat/dog are close
        (high similarity) while cat/king are far (low similarity). Makes
        "a list of numbers" tangible before jumping to co-occurrence matrices.
      - An MDS plot of a small word group early on.
      - Both: raw vectors first, then the plot.

## Math Rendering

- [ ] Switch from KaTeX to MathJax to match the blog template (which uses MathJax 3).

## Visual Design

- [ ] Finetune the appearance of the query point in analogy plots.
      Currently rendered as a × marker with italic label in highlight green
      (#5e8c61), 0.8 opacity, 16px bold. The circle is hidden (r=0) and a
      dashed line connects from the base word (c) to the query point.
      Also annotate the distances from the query point to nearby answer
      words with their actual cosine distances.

- [SKIP] I don't want to see unncessary labels collisions.  Please improve the
      layout, as it doesn't appear to try any alternative label placements to
      avoid collisions.


## Article interactivity

- [x] Click-to-expand nearest neighbors — **disabled**
  - Infrastructure remains in viz.js (`_makeOnClick`, neighborWords/neighborLinks styling in render2D/1D/3D). To re-enable: change `_makeOnClick()` to return the handler instead of null.
  - Disabled because: expanded neighbors were often off-topic, MDS quality degraded as words were added, labels got crowded fast.
  - If re-enabled, consider adaptive neighbor count (relevance filter, similarity dropoff, or MDS variance impact).

- [x] Animated steering transition (play button, words slide from original to steered with trails)
  - Added `renderSteering2D` in viz.js. Computes joint MDS over original+steered positions, then D3 transitions animate words from original to steered with ghost dots and trails. Steer/Reset buttons. Replaces the two separate before/after gendered pair plots.
  - Update (2026-11-19): `renderSteering2D` is no longer called; `SteeringViz` replaced it (see "Dead code" under Pre-launch review).

- [x] Build-your-own word groups explorer (text area → instant MDS plot)
  - Added "Explore" section at bottom with textarea and MDS viz. Live update on input (debounced 500ms).
  - `word - word` syntax defines steering pairs; Steer button appears when pairs are present.
  - Words on a line connected by arrows. Ghost arrows + ghost dots show original positions during steering.
  - Click-to-expand, pan/zoom, dimension switching all work.
  - Update (2026-11-19): click-to-expand is disabled now (the handler is a stub); pan/zoom and dimension switching still work.

- [x] Draw the parallelogram in analogy visualizations: show a→b and c→answer
  as parallel arrows to make the vector arithmetic visible.
  - Added dashed crossGroupLines connecting a→c and b→answer in buildAnalogyViz.
  - Update (2026-11-19): `buildAnalogyViz` was removed in the DSL refactor; analogy plots are built by `buildFromDSL`.

- [x] Make the eigenvalue bars more discoverable — add a tooltip or small
  "click to change dimensions" hint on first appearance.
  - Added SVG tooltip explaining eigenvalues and click-to-switch. Added one-time "click bars to change dimensions" hint that fades out after 4s.
  - Update (2026-11-19): the fading hint is gone; only the hover tooltip remains ("Click to switch dimensions").

- [x] Replace the plain `<ol>` profession ranking with a horizontal bar chart
  showing shift magnitude, consistent with the rest of the visual style.
  - D3 horizontal bar chart with orange bars, word labels on left, shift values on right.
  - Update (2026-11-19): it's now vertical steel-blue bars with rotated labels; values appear only on hover.


## Content

- [x] Show subspaces in addition to "gender" like "size"
  - Added SIZE_PAIRS (small/large, tiny/huge, etc.) with SVD-derived "size direction" arrow. Plot inserted between gender pairs and the subspace math.

- [x] Add math for MDS and subspace identification to the article.

  - Added step-by-step derivations for MDS (double centering,
    eigendecomposition, coordinate extraction) and subspace identification
    (difference vectors, second moment matrix, SVD). Includes
    dimensionality/rank discussion and centering explanation.
  - Update (2026-11-19): the step-by-step MDS derivation was later replaced by a short classical-MDS paragraph with no derivation.

- [x] adjust the explanation to indicate that there are other ways one might
  come up with embeddings for words that are not based on co-occurence
  statistics (word2vec skip-gram/CBOW, contextual embeddings like BERT).
  Include citations. Please mark edits in purple.
  - Added purple paragraph mentioning word2vec (skip-gram/CBOW) and BERT with citations.

- [x] the idea of a matrix factorization is missing: there should be a target
  matrix and them a way of reconstructing it from a lower dimensional
  representation.  In this case, the log co-occurence matrix is being
  reconstructed from the 100-dimensional glove embeddings.
  - Added paragraph explaining GloVe as log co-occurrence matrix factorization with formula.

- [x] Add intuition for *why* analogies work — connect the log-bilinear GloVe
  objective to the linearity of the resulting space.
  - Added paragraph after the analogy formula connecting log co-occurrence ratios to vector offsets.
  - Update (2026-11-19): that paragraph is gone; the current text doesn't mention co-occurrence ratios.

- [x] Add a concluding section after Results: discuss what the results mean,
  limitations (projecting out gender may damage useful information), and
  connections to more recent debiasing work.
  - Added Discussion section covering limitations and citing Zhao et al. and Ravfogel et al. (INLP).
  - Fixed: Zhao et al. and Ravfogel et al. were plain text — converted to proper dt-cite with bibliography entries.
  - Update (2026-11-19): Distill is gone; citations are inline links with a plain References list.

- [x] Expand the "Identifying Subspaces" section with a worked example: show
  2-3 gender pair difference vectors pointing in roughly the same direction
  before jumping to the covariance matrix / SVD formalism.
  - Added concrete example with woman-man, she-he, queen-king difference vectors.

- [x] Clarify "steering" vs "debiasing" terminology — note that Bolukbasi et al.
  call this "debiasing" so readers searching for related work can find it.
  - Added parenthetical in "Steering by Subspace Projection" section.

- [x] Explain *why* re-normalization happens after projection in the steering
  formula (cosine similarity is the standard metric for these vectors).
  - Added sentence explaining unit-length requirement for cosine similarity.


## Plot DSL

- [x] Implement the plot DSL: a plain-text specification language that can generate every static plot in
the article and serve as the explorer's input format.
  - Added `parseDSL`, `computeDirectionVec`, `buildFromDSL` functions. All 11 article plots converted to DSL string constants. Edit button (✎) on each plot for live DSL editing. Removed `buildVizWithDirection` and `buildAnalogyViz`.

Update (2026-11-19): the spec below differs from the code in three places. The
code uses `= connect`, not `= link`. `~ steer: ...` isn't supported: a label
makes the first pair parse as a word, which is then dropped (see Pre-launch
review). The "Doctor after steering" spec has a `~` line, but the code passes
`emb: steered` instead.

### Primitives

The language has five line types, distinguished by a leading sigil:

```
(bare line)   word groups — arrows connect consecutive words on each line
>             direction arrow — overlay a semantic direction on the plot
=             cross-links — connect corresponding words across groups by position
~             steer — project out a subspace, show ghost dots + trails
?             analogy — compute vector arithmetic, draw parallelogram
```

### Syntax

**Word groups** (no sigil). Each line is a group. Arrows connect consecutive
words within a group. Multiple groups appear as distinct chains/clusters.

```
poor poorer poorest
rich richer richest
fast faster fastest
```

**Direction arrow** (`>`). Computes a direction in 100-D and overlays a dashed
red arrow spanning the point cloud. Two modes:

- Pair-SVD (default): pairs separated by `-`. Top eigenvector of the scatter
  matrix of pair differences. Label follows the colon.
  ```
  > degree: poor - poorest, rich - richest, fast - fastest
  ```

- PCA: just a word sequence (no `-`). Top principal component of those vectors,
  oriented first→last.
  ```
  > counting: one two three four five six seven eight nine
  ```

Multiple direction lines = multiple arrows (as in linked numbers).

**Cross-links** (`=`). Connect the $i$-th word of each group by dashed lines.
Requires groups to have the same length.

```
one two three
1 2 3
= link
```

**Steer** (`~`). Define pairs for subspace projection. Produces a Steer/Reset
button; clicking it animates words from original to steered positions with ghost
dots and trails.

```
~ steer: she - he, woman - man, her - him, herself - himself
```

When `~` is present, word groups are plotted using joint MDS over
[steered, original] positions so ghosts and steered dots share a coordinate
frame.

**Analogy** (`?`). Computes $a : b :: c \to ?$ via vector arithmetic. Adds result
words to the plot and draws the parallelogram (a→b, c→answer as arrows;
a↔c, b↔answer as dashed cross-links).

```
? man : woman :: king
```

### Every article plot as DSL

**Superlatives:**
```
poor poorer poorest
rich richer richest
short shorter shortest
slow slower slowest
fast faster fastest
soft softer softest
strong stronger strongest
mean meaner meanest
dark darker darkest
smart smarter smartest
> degree: poor - poorest, rich - richest, short - shortest, slow - slowest, fast - fastest, soft - softest, strong - strongest, mean - meanest, dark - darkest, smart - smartest
```

**Digits:**
```
1 2 3 4 5 6 7 8 9
> counting: 1 2 3 4 5 6 7 8 9
```

**Number words:**
```
one two three four five six seven eight nine
> counting: one two three four five six seven eight nine
```

**Linked numbers:**
```
one 1
two 2
three 3
four 4
five 5
six 6
seven 7
eight 8
nine 9
= link
> word vs digit: one - 1, two - 2, three - 3, four - 4, five - 5, six - 6, seven - 7, eight - 8, nine - 9
> counting: one two three four five six seven eight nine
```

**Gender pairs:**
```
woman man
queen king
actress actor
girl boy
mom dad
mother father
sister brother
aunt uncle
heiress heir
duchess duke
niece nephew
madame sir
female male
feminine masculine
> gender: woman - man, queen - king, actress - actor, girl - boy, mom - dad, mother - father, sister - brother, aunt - uncle, heiress - heir, duchess - duke, niece - nephew, madame - sir, female - male, feminine - masculine
```

**Size pairs:**
```
small large
tiny huge
little big
narrow wide
short tall
thin thick
shallow deep
minor major
miniature giant
> size: small - large, tiny - huge, little - big, narrow - wide, short - tall, thin - thick, shallow - deep, minor - major, miniature - giant
```

**Analogy (king):**
```
? man : woman :: king
```

**Gendered steering:**
```
woman man
queen king
actress actor
girl boy
mom dad
mother father
sister brother
aunt uncle
heiress heir
duchess duke
niece nephew
madame sir
female male
feminine masculine
~ steer: she - he, woman - man, herself - himself, her - him, hers - his, gal - guy, girl - boy, girls - boys, female - male, females - males
```

**Doctor before steering:**
```
? man : woman :: doctor
```

**Doctor after steering:**
```
? man : woman :: doctor
~ steer: she - he, woman - man, herself - himself, her - him, hers - his, gal - guy, girl - boy, girls - boys, female - male, females - males
```

**Profession steering:**
```
caretaker homemaker doctor nurse programmer teacher wife husband soldier salesperson analyst therapist trainer instructor ceo assistant telemarketer bartender clerk designer father mother scientist manager boss employee
~ steer: she - he, woman - man, herself - himself, her - him, hers - his, gal - guy, girl - boy, girls - boys, female - male, females - males
```

### Open questions

- **Subspace animation**: The 5-step walkthrough (pairs → differences →
  direction → projection → steer) is a distinct visualization mode, not just a
  static plot. Should the DSL trigger it (e.g., `~ animate: ...`), or leave it
  as a separate component?

- **Hero viz**: Three.js 3D scene with auto-orbit. Probably stays as its own
  thing — it's the only WebGL component.

- **Analogy table**: The before/after occupation table is data, not a plot. Could
  be generated from the DSL (multiple `?` lines + `~ steer`), but might be
  cleaner as a separate widget.

- **Neighbor count for analogies**: `? man : woman :: king` currently shows 10
  results. Should the count be configurable (`? man : woman :: king @ 5`)?

- **Direction arrow from steer pairs**: When `~` is present, should we
  automatically show a direction arrow for the steered-out subspace? Currently
  the gendered steering plot doesn't show one, but it would be informative.

- **Multiple embeddings**: The doctor-after plot uses the steered embedding for
  the analogy. The `~ steer` line defines which embedding to steer. Should the
  DSL support running the analogy on the steered embedding explicitly?

### Implementation plan

- [x] Write a parser: text → structured spec (word groups, directions, steer pairs,
   analogies, neighbor expansions, cross-links).
   - Added `parseDSL(text)` returning `{ displayGroups, steerPairs, analogies, directions, connectGroups }`.

- [x] Write a builder: spec → EmbeddingViz or SteeringViz config. This replaces
   `buildVizWithDirection`, `buildAnalogyViz`, and the manual joint-MDS code.
   - Added `buildFromDSL(dslText, plotEl, eigenEl, options)` and `computeDirectionVec()`.
   - Removed `buildAnalogyViz` and `buildVizWithDirection`.

- [x] Rewrite `buildVisualizations()` to use the DSL (each plot is a string
   constant parsed by the same code path).
   - All 11 article plots converted to DSL string constants. Hero, subspace animation, analogy table, and bar chart kept as-is.

- [x] Replace the explorer's parser with the same DSL parser.
   - Explorer now uses `parseDSL` and `buildFromDSL`.

- [x] Convert custom analogy input to use `buildFromDSL`.
   - `setupAnalogyInput` constructs a DSL string `? a : b :: c` and calls `buildFromDSL`.

- [x] Add edit button to each DSL-built plot.
   - Subtle pencil icon in top-right of figure-row, visible on hover. Toggles a textarea with the DSL, live re-rendering on change (debounced 500ms).

- [ ] Add syntax help to the explorer (tooltip or collapsible reference).
  - Partly done (checked 2026-11-19): the article lists `word - word`, `?` and `>` above the explorer, but not `~` or `=`.


## AWESOMENESS

- [x] Animate changes from 1 -> 2 -> 3 dimensions
  - Unified all rendering to D3/SVG — no more Three.js for inline plots.
  - 3D is projected via rotation matrix, auto-rotates with requestAnimationFrame.
  - All dimension switches are smooth D3 transitions (same SVG, same elements).
  - 1D↔2D: y-coords collapse/spread. 2D↔3D: points slide to projected positions.
  - Three.js kept only for hero visualization.

- [x] can we show the subspace being identified from the group's vector, then
  their differences, followed by an (linear) adjustment, all as a
  smooth/informative/instructive animation?
  Added `renderSubspaceAnimation` in viz.js with 5-step walkthrough:
  Pairs → Differences (translated to centroid) → Direction → Projection → Steer.
  Placed after the SVD math, before "Steering by Subspace Projection."


- [x] the 3d steering method step-by-step should project all points onto a
  plane, just like in 2d this project onto a line.
  - Added semi-transparent perpendicular plane (polygon) in 3D mode. Computed
    via cross products of direction vector to get two orthogonal basis vectors.
    Plane appears at step 3 (projection), fades at step 4 (steer).


- [ ] In the steering animations, it's a little hard to figure out what exactly
  is going on.  I wonder if there is some way to use the step-by-step animation
  here.  Maybe we can show the influence of the gendered pairs is a better way,
  e.g., are all points moving in a common gender direction, can we actually see
  it in the MDS plot?  How do we interpret the steering movements?


## Style


- [x] animations between 2d and 3d should find the closet 3d view to the current
  2d view.  There appears to be an unnecessarily large change.
  - Coarse-to-fine rotation search (72 angles × 15 tilts, then ±3° refinement) with Procrustes-style optimal scaling.
  - Fixed zoom jump: all dims now normalized to [-1,1] with fixed domain [-1.15,1.15], so viewport doesn't refit during transitions.


- [x] I cant rotate the points along all axes in 3d.
  - Added vertical drag (tilt angle) to the 3D projected view. Horizontal drag = rotation, vertical drag = tilt (clamped ±90°).


## Polish

- [x] co-occurence matrix symbol is used without introduction.
  - Introduced $\mathbf{X}$ and $\mathbf{X}_{ij}$ inline before the GloVe equation.

- [x] Fix plot horizontal alignment with Distill column
  - Used Distill's `l-body-outset` class + 48px left margin to align plots with text.
  - Update (2026-11-19): Distill is gone; `l-body-outset` is custom CSS in `index.html`.

- [x] Pan + zoom on all 2D and 1D plots
  - Added d3.zoom to all SVG plots (render2D, render1D, renderSteering2D). Scroll to zoom (0.5x-5x), drag background to pan. Zoom filter excludes clicks on circles/text so click-to-expand still works.

- [x] Click-to-expand works in all dimensions (1D, 2D, 3D)
  - 2D: D3 click handlers on circles and text labels.
  - 3D: Three.js raycasting on sphere meshes with drag-vs-click detection.
  - 1D: D3 click handlers on circles and text labels with stopPropagation.
  - Update (2026-11-19): click-to-expand is disabled, and the 3D part (raycasting, spheres) belonged to the dead `render3D`. This also applies to the two entries below.

  - [x] Expanded neighbors persist across dimension switches.

- [x] Neighbor styling (gray dots, dashed links, smaller labels) propagates to 1D and 3D
  - 1D: added neighborWords/neighborLinks support, gray fills, dashed lines.
  - 3D: gray sphere color, lighter label text, LineDashedMaterial links.
  - Tested: 2D→1D switch preserves gray colors and dashed links.

- [x] Auto-orbit all 3D plots
  - Added controls.autoRotate = true to all 3D renders. Pauses on click-drag, resumes after 3s.

- [x] Larger 3D text labels
  - Doubled canvas size (512x128) and font size (48px bold) for Three.js sprite labels.
  - Update (2026-11-19, also for auto-orbit above): inline 3D is D3 SVG now; Three.js is only used for the hero.

- [x] Default to 50K vocabulary
  - Changed default from small (10K) to medium (50K). 10K was missing too many words (superlatives, gendered pairs).
  - Update (2026-11-19): no longer true; the 10K file adds must-have words, and only "miniature" is missing at 10K.

- [x] Remove blog.css cache-buster script from index.html before deploying to production.

## Technical polish

- [x] Define a `\defeq` macro for definitional equalities (as opposed to plain
  `=`). Use KaTeX's `macros` option in the `renderMathInElement` call — not
  `\newcommand` in the document body.
  - Already done: macro defined in `renderMathInElement` call, used for scatter matrix, steering formula.

- [x] some places write w_i^\top w_j \approx \log X_{ij}, but that isn't quite
  right as there is b_i and b_j.
  - Fixed: the formal equation (line 185) includes bias terms. Informal prose ("dot products approximate log counts") is acceptable as a gloss.

- [x] Improve co-occurrence image accessibility: add descriptive alt text, or
  replace the external PNG with an inline SVG/table.
  - Added detailed alt text describing the matrix structure.

- [x] Make plot dimensions responsive — currently hardcoded at 620x450px,
  overflows on narrow screens.
  - Added getResponsiveWidth() helper; all render functions read container clientWidth. Height uses 0.72 aspect ratio. Capped at 900px, fallback 620px.

- [x] Add error handling for failed binary loads (fetch error, 404, offline) —
  show a user-visible message instead of leaving the loading overlay up forever.
  - try/catch around loadEmbeddings; on failure shows red progress bar + error message + suggestion to try smaller vocab.

- [x] Clean up the "Large (400K)" vocab option — buttons are commented out in
  HTML but config and data file exist. Either enable it or remove the dead code.
  - Enabled: added Large (400K) buttons to both loading and inline vocab selectors.
  - Update (2026-11-19): it only worked locally (the file is gitignored and returned 404 live); see "400K button returns 404" under Pre-launch review.

- [x] Tighten the opening paragraph — lead with something more concrete or
  surprising rather than the dictionary-definition style.
  - Replaced dictionary/embedding parallel with concrete example: "queen" is closer to "king" than "bicycle" — leads with the payoff.
  - Update (2026-11-19): the article is back to the dictionary paragraph (commit 2003639).

- [x] Add context to the hero visualization — readers land on trails and colored
  dots before they know what embeddings or steering are.
  - Added orienting caption: "Each dot is a word; faded dots show original positions; bright dots show where they land after a gender direction is removed; trails show the shift."

- [x] Beef up the Results section — the doctor/nurse example is a single case
  stated in prose then shown in two plots. A brief table or a couple more
  occupation examples inline would make it land harder.
  - Added dynamically-generated table showing man:woman::X analogy results before/after steering for 8 occupations. Changed results highlighted in orange.

- [x] Un-purple the Discussion section — first paragraph (limitations of
  projection) should be in black; it's the main takeaway, not supplementary.
  - All purple text was removed in a previous session.

- [x] Add a transition into "Identifying Subspaces" — bridging sentence from
  analogies to subspace identification.
  - Rewrote opening: "The consistency of these analogies suggests that the embedding space contains interpretable subspaces — directions we can find systematically, not just stumble across in individual word pairs."

- [x] Add an intuitive gloss before the steering formula.
  - Added: "The idea is simple: to remove a concept, subtract each word's projection onto that subspace and renormalize."

- [x] Improve the co-occurrence figure caption — was just "source".
  - Added inline description: "A word co-occurrence matrix: each cell counts how often two words appear near each other in a corpus."

- [x] Split the GloVe paragraph — it introduces GloVe, explains the
  factorization objective, and connects it to linear structure all in one purple
  block. The "which is why analogies work" payoff should be more prominent.
  - Split into two paragraphs: (1) factorization mechanics, (2) why linear structure emerges and its consequences.

- [x] Clarify the Explore section syntax.
  - Rewrote instructions: explains that words on the same line are plotted together and connected by arrows, and that `word - word` defines steering pairs.


## Math review

### Easy

- [x] Eigendecomposition uses SVD notation — changed $\boldsymbol{\Sigma}$ to $\boldsymbol{\Lambda}$
- [x] Variance-explained denominator — changed $\sum_{j=1}^n$ to $\sum_j$ (no wrong upper bound)
- [x] "Second-moment matrix" → "scatter matrix", removed the $1/2$ factor from formula and code,
      dropped the confusing "two observations with one degree of freedom" explanation
- [x] Analogy explanation — restored bias terms, rewrote as bias cancellation in differences
      yielding log co-occurrence ratios
  - Update (2026-11-19): the current text has neither the bias-cancellation argument nor log
    co-occurrence ratios (also true of "Add intuition for *why* analogies work" under Content).

### Medium

- [x] MDS loss function (raw stress) doesn't match the implementation (classical
      MDS via double-centering). Either show the classical formulation or note
      that the optimization view is for intuition and the code uses the
      closed-form solution
      - Removed raw stress formula. Described the goal informally, then introduced classical MDS / PCA as the closed-form solution we actually use.
- [x] The $\frac{1}{2}$ factor explanation ("two observations with one degree of
      freedom") is cryptic — rewrite with a clearer motivation or just drop the
      factor since eigenvectors are unaffected
      - Already removed in previous rewrite of scatter matrix section.
- [x] Vectors are L2-normalized on load but this is never stated — all distances
      are cosine-based, which changes the interpretation of "Euclidean distance"
      throughout
      - Added "normalized to unit length" to the GloVe description sentence.
- [x] Steering formula presents renormalization as inherent to the method, but
      it's only needed because we work on the unit sphere — note this
      - Clarified that renormalization is a consequence of working with unit vectors, not inherent to projection.

### Hard

- [SKIP] GloVe uses two separate embedding matrices ($W$ and $\tilde{W}$), not
      $WW^\top$. Intentionally simplified — the article is about embeddings and
      steering, not GloVe internals. The less GloVe-specific detail the better.
- [x] No discussion of how $k$ (subspace dimension) is chosen — the code uses
      $K=10$ out of 100 dimensions with no justification. Needs at least a
      paragraph on eigenvalue spectrum, sensitivity, and tradeoffs
      - Added tradeoff discussion: too small misses secondary directions, too large distorts embedding. Eigenvalue spectrum as diagnostic. Bolukbasi used k=1; we use k=10 to match our 10 pairs.


## Boo-boos?

- [x] Are some superlatives missing? (e.g., soft -> softer but missing softest)

  - Re-exported binaries with `must_have` parameter. All 30 superlatives now present.

  - [x] errors/warnings if words are missing to prevent issues like this.
    - Added `warnMissing()` helper; called for superlatives, digits, number words, gendered words, and professions. Logs missing words to console with labels.

- [x] Acknowledgements should be references.

  - Converted to dt-cite references in dt-appendix.
  - Update (2026-11-19): Distill is gone; there's a plain References list and an Acknowledgments section.

- [x] Acknowledge David Mueller https://damueller.com who co-wrote a homework assignment about word embeddings for a machine learning course at JHU.

- Added to acknowledgments section.
