# Steering Word Embeddings

Interactive article exploring word vectors, analogies, and subspace projection.
Uses GloVe embeddings, runs entirely in the browser.

## Project structure

- `article/index.html` — main article (standalone HTML with blog-style CSS, prose, inline JS for visualization setup)
- `article/js/embeddings.js` — embedding operations: loading, nearest neighbors, analogies, MDS, steering
- `article/js/viz.js` — all visualization code: D3 plots (1D/2D/projected-3D), Three.js hero, steering animation
- `article/css/style.css` — styles (mostly overridden by inline styles in index.html)
- `blog.toml` — config for the `blog` dev server (no build step, serves article/ on port 8768)
- `article/data/glove-{small,medium,large}.bin` — binary GloVe vectors (10K/50K/400K words). The article offers only 10K and 50K; the 400K file is local-only.
- `article/export_vectors.py` — script to produce the binary files from raw GloVe
- `article/test.mjs` — Puppeteer smoke tests
- `TODO.md` — task tracking

## Running tests

Always run tests before presenting work:

```bash
# Start server (leave running) — serves article/ and proxies /blog/ to the blog repo
blog dev &

# Run smoke tests
node article/test.mjs http://localhost:8768/index.html
```

Tests require puppeteer installed at `/tmp/node_modules/puppeteer`.
The test suite loads the full 50K vocabulary (and, for the prose-number checks, both vector files again) and takes a few minutes.

## Key conventions

- Direction arrows on plots use two methods depending on the data:
  - **Pair-difference SVD**: for paired concepts (gender, degree) — SVD on covariance of pair differences
  - **PCA**: for ordered sequences (numbers) — top principal component of the word vectors
  - SVD eigenvectors have arbitrary sign; always orient by dotting with a known reference direction
- `buildFromDSL()` in index.html draws every plot from a short text definition (the DSL, also shown in each plot's edit box and used by the explorer). `> label: a - b, c - d` gives a pair-difference arrow, `> label: w1 w2 w3` a PCA arrow.
- `parseDSL()` reports every line it can't read: the article's own plots throw, and the explorer and edit boxes show the error and keep the previous plot. A pair is `word - word` with spaces around the hyphen, so hyphenated words stay one word.
- Steering pairs (`~` lines) with an analogy line solve the analogy in the steered space; without one, the plot shows original and steered positions. Plots that steer share `STEER_LINE`, built from `GENDER_PAIRS`.
- Anchor points for direction arrows are synthetic 100-D vectors included in the MDS distance matrix
- `hiddenPoints` in viz.js suppresses circles (r=0) for anchor points but keeps labels
- The hero visualization uses Three.js; all inline plots use D3 SVG with projected 3D rotation
- Multiple agents may edit this repo concurrently — prefer editing different files to avoid conflicts
- `EmbeddingViz` takes one embedding, `emb`, used for MDS (it may be an extended embedding with anchor and query points). Click-to-expand was removed (2026-11-27; the code is in git history at f5e217a).
- Every plot is registered in `vizByEl` (index.html); rebuilding a plot calls the old one's `destroy()`, and the hero's `destroy()` frees its WebGL context.
- The page shows its prose at once: `#loading-overlay` is a small bar at the bottom of the window, and `body.vectors-loading` puts placeholders in empty plot containers until the vectors arrive.

## Deploying

GitHub Actions deploys `article/` to GitHub Pages on every push to `main`. No manual steps needed.

- Site URL: `https://timvieira.github.io/steering-embeddings/`
- `glove-small.bin` and `glove-medium.bin` are committed; `glove-large.bin` is gitignored (157M), so the article has no 400K option.
- `lsi.html` and `js/lsi.js` are removed from the deploy by a step in `.github/workflows/deploy.yml`; they still work under `blog dev`.
- If `export_vectors.py` regenerates the bin files, commit the updated small/medium files and update `bytes` in `SIZES` (`index.html`); a test checks them.
- CSS is loaded from `/blog/css/blog.css` (root-relative), which resolves on GitHub Pages since the blog is on the same domain. The `blog dev` server proxies `/blog/` to the blog repo locally.

## Workflow rules

- **Always run tests** (`node article/test.mjs`) before committing. If tests fail, fix before committing.
- **Update TODO.md** after completing each task — mark `[x]` with a brief explanation of what was done.
- **Re-read files before editing** if another agent may have modified them. Check `git status` and `git log` frequently.
- **Cache-busting**: on localhost only, JS module imports in index.html add a `Date.now()` query string so the dev server (no Cache-Control header) never serves stale code. The live site has no buster and relies on GitHub Pages' 10-minute cache (timv, 2026-11-27).
- **Styling**: Uses EB Garamond font matching the blog (timvieira.github.io/blog). Blog base CSS loaded from `/blog/css/blog.css`; article-specific overrides are inline.
- **Math**: MathJax 3 with SVG output (`tex-svg-full.js` from cdnjs, `svg: { fontCache: 'local' }`), `$...$` (inline) and `$$...$$` (display) delimiters; macros (`\defeq`) in the `window.MathJax` config in the head. Math added to the page after load (e.g. the animation's step text) must be typeset with `typesetMath(el)`. Break a display equation over lines (`aligned`) when it is too wide for a phone; a test checks that none scrolls. When referring to word vectors by name, use arrow notation: `$\overrightarrow{\text{king}} - \overrightarrow{\text{queen}}$`, not plain text like "king − queen".
- **Words mentioned as words** are italic: `<em>nurse</em>`, `<em>she</em>/<em>he</em>` (the slash stays roman) (timv, 2026-11-28), not quoted or plain. Analogies written as `man : woman :: doctor` stay plain.
- **Ordinals**: Write `$i$<sup>th</sup>` (HTML superscript; not `$i$-th` or `$i$th`). Same pattern for other ordinals like `$k$<sup>th</sup>`. Don't use `\textsuperscript` — MathJax's TeX input doesn't support it, so the math fails to typeset.
- **Citations**: Inline parenthetical links (e.g., "(Pennington et al., 2014)") with a References section at the end.
- **Layout classes**: `l-body-outset` (negative margins for wider plots) and `l-page` (full viewport for hero) are custom CSS, not from any template.
- **D3 zoom vs orbit**: In 3D projected mode, D3 zoom is NOT attached (would conflict with orbit drag). When reusing an SVG from 2D, stale zoom listeners must be removed: `svg.on('.zoom', null)`.
- **The user values**: understated writing (no dorky capitalization, no cliché quotes), smoke-tested code, and thorough TODO tracking. Don't present work as done without verifying it works.
