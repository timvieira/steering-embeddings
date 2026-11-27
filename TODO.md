## Pre-launch review (2026-10-28)

Numbers below were computed on the 50K vocabulary with a one-off Python
script that mirrors `embeddings.js` (unit-normalized vectors,
query = normalize(b − a + c), cosine top-n). The script is not in the repo
yet. Smoke tests: 35/35 passed then (39/39 as of 2026-11-18).

### Needs a decision from timv (undisclosed choices that change results)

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
  - [x] Labels done (2026-11-27, timv: "sure"; b97933f): each analogy plot
    labels the three plotted words most similar to the query with their
    100-D cosine (king 0.84, queen 0.77, monarch 0.68; doctor 0.87, nurse
    0.77, physician 0.72). The slice layout was not done.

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
    - Explorer part (2026-11-27): the new explorer help says it ("Steering
      with $p$ pairs projects out $k = \min(p, 10)$ dimensions. With 10 pairs
      or fewer that is every direction the pairs span, so the two words of
      each pair end up as the same vector."). The `:324` paragraph is
      unchanged.

- [x] **Arrow anchors and analogy query points are part of the MDS input.**
  `buildFromDSL` (`index.html:845`) adds two synthetic anchor points per
  direction arrow, plus the analogy query point, to the word list before MDS.
  The text says each plot is "MDS on a small, hand-picked set of words".
  Measured effect (|cos(MDS axis 1, arrow direction)|, then the 2D % explained):
  - superlatives: 0.88 → 0.94; 31.3% → 33.6%
  - size pairs: 0.59 → 0.78; 36.4% → 37.2%
  - gender pairs: 0.44 → 0.52; 38.6% → 38.3%
  Options: fit MDS on the words only and place the arrow afterwards, or
  disclose it in the text.
  - Done (2026-11-27, timv: "ok switch", after a side-by-side of all 10
    affected plots): MDS is fit on the words only (`computeAllMDS(emb,
    words, fitCount)`); arrow ends and query points are projected onto the
    same axes, which is exact since classical MDS on Euclidean distances is
    PCA. Plots look nearly the same; the king analogy comes out mirrored.
    2D % now: superlatives 31.3, digits 80.7 (was 86.5), number words 85.1,
    linked 87.4, gender 38.6, size 36.4, king 40.5, doctor 42.0 / 48.2.
    If the fitted words have no spread along an axis (fewer than 4 words in
    3D, e.g. a tiny explorer plot), projected points are put at 0 on that
    axis, with a console warning; never on the article's plots.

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
- [ ] **Open: say what the direction ranks?** The words at its two ends
  (she: pregnancy, babies, divorced, mothers, female names; he: nfl,
  tackle, league, players, male names) are the most direct answer to
  "what does this subspace mean": gender mixed with newswire topic.
  Ask timv whether a sentence on this belongs in "Identifying Subspaces".

### Smaller items

- [ ] Gender is defined by four different pair sets: 10 `GENDER_PAIRS` for
  steering, 14 `GENDERED_WORDS` for the arrow plot, the first 8 of those for
  the animation, and 3 in the prose example. Unify them or explain why they
  differ.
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
- [ ] **The subspace animation doesn't renormalize, but the text implies it
  would be exact in 2D.** Found in the viz.js review (2026-11-27). The
  caveat says "If the embeddings really were two-dimensional, the animation
  would be exact" and that "the direction, the projection, and the
  renormalization" happen out of view. The animation projects onto the line
  through the centroid and never renormalizes. With real 2D unit vectors the
  article's equation sends every word to one of two antipodal points; the
  animation spreads them along a line (pairwise distances differ by up to
  1.79; they match projection without renormalization to 4e-8). Step 5's
  caption, $\overrightarrow{w}_{\text{steered}} = \overrightarrow{w} -
  \overrightarrow{w}_{\mathcal{B}}$, also redefines $w_{\text{steered}}$
  without the normalization. The caveat says "the 2D space you see on
  screen", but the animation also runs in 3D. Possible fix (needs timv):
  say the animation shows the projection only, and caption step 5
  $\overrightarrow{w} - \overrightarrow{w}_{\mathcal{B}}$.
- [ ] **Disclosure: eigenvalue bars have a 4 px minimum height**
  (`createEigenSelector`, `minBarH = 4`; from the review). It fires: in the
  digits plot $\lambda_2$ and $\lambda_3$ (2.8 and 1.7 px) both draw at 4 px
  and look equal; also $\lambda_3$ in number words (1.1 px) and linked
  (1.9 px). Said only in a code comment.
- [ ] **NaN coordinates hidden for 1-2 word plots** (from the review). With
  2 words MDS's 3D z is NaN, and `spinFitZoom`'s `|| 1` turns it into a
  zoom of 1 (3D isn't reachable then). With 1 word (edit box), `_layouts`'
  and `_geometry`'s `|| 1` hide a NaN y and the dot is drawn at cy = NaN,
  i.e. invisibly. Not reachable from the article's own plots. Proposal:
  require at least 3 words per plot and say so, or fail with an error.
  Also `along === 0` in `subspaceScene` is an exact comparison; a value
  near 0 would orient the arrow arbitrarily (doesn't happen on the
  article's words).
- [ ] The "far more aligned than random" claim (`index.html:308`) holds:
  woman−man vs she−he 0.64, woman−man vs queen−king 0.44, she−he vs
  queen−king 0.58. Random word-pair differences (top 20K words, 5000 draws):
  mean 0.00, 99th percentile 0.31. Consider putting these numbers in the text.

## Questions:

- crtical assessment of the fidelty of the math and code.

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

## Plot DSL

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

## AWESOMENESS

- [ ] In the steering animations, it's a little hard to figure out what exactly
  is going on.  I wonder if there is some way to use the step-by-step animation
  here.  Maybe we can show the influence of the gendered pairs is a better way,
  e.g., are all points moving in a common gender direction, can we actually see
  it in the MDS plot?  How do we interpret the steering movements?

## Math review

### Hard

- [SKIP] GloVe uses two separate embedding matrices ($W$ and $\tilde{W}$), not
      $WW^\top$. Intentionally simplified — the article is about embeddings and
      steering, not GloVe internals. The less GloVe-specific detail the better.

## Boo-boos?

- Added to acknowledgments section.
