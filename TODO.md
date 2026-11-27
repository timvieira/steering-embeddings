## Pre-launch review (2026-10-28)

Numbers below were computed on the 50K vocabulary with a one-off Python
script that mirrors `embeddings.js` (unit-normalized vectors,
query = normalize(b − a + c), cosine top-n). The script is not in the repo
yet. Smoke tests: 35/35 passed then (39/39 as of 2026-11-18).

### For after launch: does the gender direction generalize? (2026-11-18)

timv decided (2026-11-18) not to solve this before launch: keep k = 10 and
the plain linear-algebra method, and have the article admit the direction
doesn't fully generalize (Discussion now does). Findings, all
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

- should we try to quantify how much of the variance is accounted for in
  directions and sterring moves?  (would putting an uncertainty cone around an
  arrow make sense?  Showing the numerical value would also be nice.)

- [ ] Should k be a parameter readers can vary (e.g., a slider), with a
  visualization of how it affects things? (timv, 2026-11-19: parked, come
  back to it later.) Starting points: the eigenvalue bars already drawn
  next to each plot, and this table of analogy answers across k (2026-11-02,
  50K, input words excluded as in the article; the other five occupations,
  programmer, boss, scientist, teacher, assistant, give the same answer at
  every k):

    |                        | before    | k=1           | k=2           | k=3           | k=10          |
    |------------------------|-----------|---------------|---------------|---------------|---------------|
    | man:woman::doctor      | nurse     | physician     | physician     | physician     | physician     |
    | man:woman::nurse       | nurses    | physician     | nurses        | nurses        | doctor        |
    | man:woman::homemaker   | housewife | schoolteacher | schoolteacher | schoolteacher | schoolteacher |
    | woman:man::doctor      | dr.       | nurse         | nurse         | nurse         | physician     |
    | woman↔man distance     | 0.579     | 0.441         | 0.429         | 0.381         | 0.000         |

  Two answers change between k = 3 and k = 10, a range the table doesn't
  sample, and woman/man only become identical at k = 10. Related to the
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

  Addressed 2026-11-19 (f34d55d, 2027316): 1D, 2D and 3D share one scale
  and every switch animates it. The smoke tests check that switching back
  lands on the same layout and that no dot jumps more than 50px a frame.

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
      (The other half, labeling nearby words with their similarity to the
      query, was done 2026-11-27 in b97933f.)

## Plot DSL

The spec that was here is superseded: `parseDSL()` in index.html defines the
language, and the Explore section's help list documents it.

### Open questions

- **Subspace animation**: The 5-step walkthrough (pairs → differences →
  direction → projection → steer) is a distinct visualization mode, not just a
  static plot. Should the DSL trigger it (e.g., `~ animate: ...`), or leave it
  as a separate component?

- **Analogy table**: The before/after occupation table is data, not a plot. Could
  be generated from the DSL (multiple `?` lines + `~ steer`), but might be
  cleaner as a separate widget.

- **Neighbor count for analogies**: `? man : woman :: king` currently shows 10
  results. Should the count be configurable (`? man : woman :: king @ 5`)?

- **Direction arrow from steer pairs**: When `~` is present, should we
  automatically show a direction arrow for the steered-out subspace? Currently
  the gendered steering plot doesn't show one, but it would be informative.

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

