/**
 * UI smoke tests for the Steering Word Embeddings article.
 *
 * Usage:
 *   1. Start server: blog dev
 *   2. Run tests:    node article/test.mjs [URL]
 *
 * Requires puppeteer: npm install puppeteer (or use /tmp/node_modules)
 */

import puppeteer from '/tmp/node_modules/puppeteer/lib/esm/puppeteer/puppeteer.js';

const URL = process.argv[2] || 'http://localhost:8768/index.html';
const WAIT_MS = 60000;  // time for 50K vectors to load + compute

let browser, page;
const results = [];

function test(name, passed, detail = '') {
  results.push({ name, passed, detail });
  console.log(`  ${passed ? '✓' : '✗'} ${name}${detail ? ': ' + detail : ''}`);
}

async function setup() {
  browser = await puppeteer.launch({ headless: true, args: ['--no-sandbox'] });
  page = await browser.newPage();
  await page.setViewport({ width: 1400, height: 900 });

  const jsErrors = [];
  page.on('pageerror', err => {
    jsErrors.push(err.message);
  });

  await page.goto(URL, { waitUntil: 'domcontentloaded', timeout: 60000 });
  await new Promise(r => setTimeout(r, WAIT_MS));

  return jsErrors;
}

async function testNoJSErrors(jsErrors) {
  test('No JS errors', jsErrors.length === 0,
    jsErrors.length ? jsErrors.join('; ').substring(0, 200) : '');
}

async function testNoDistill() {
  const hasDistill = await page.evaluate(() =>
    !!document.querySelector('dt-article, dt-banner, dt-cite, dt-appendix'));
  test('No Distill elements remain', !hasDistill);
}

async function testHeroVisualization() {
  const has = await page.evaluate(() => !!document.querySelector('#hero-viz canvas'));
  test('Hero 3D canvas exists', has);

  const border = await page.evaluate(() =>
    document.querySelector('#hero-viz canvas')?.style.border || '');
  test('Hero canvas has border', border.includes('solid'));

  const cursor = await page.evaluate(() =>
    document.querySelector('#hero-viz canvas')?.style.cursor || '');
  test('Hero canvas has grab cursor', cursor === 'grab');
}

async function testHeroLegend() {
  const legend = await page.evaluate(() => {
    const el = document.querySelector('.margin-note') || document.querySelector('#hero-viz + p');
    return el?.innerHTML || '';
  });
  test('Hero legend has steel blue color', legend.includes('#4a6a8a'));
  test('Hero legend has green color', legend.includes('#5e8c61'));
}

async function testPlotCount() {
  const count = await page.evaluate(() => document.querySelectorAll('svg.plot').length);
  test('At least 7 SVG plots rendered', count >= 7, `got ${count}`);
}

async function testAlignment() {
  const m = await page.evaluate(() => {
    const p = document.querySelector('.entry-content > p') || document.querySelector('article p');
    const svg = document.querySelector('svg.plot');
    return {
      text: Math.round(p?.getBoundingClientRect().left),
      svg: Math.round(svg?.getBoundingClientRect().left),
    };
  });
  // SVG is indented 48px from text (margin-left on .plot-container for eigenvalue bars)
  test('SVG aligns with text', Math.abs(m.text + 48 - m.svg) < 5,
    `text=${m.text} svg=${m.svg}`);
}

async function testMathRendering() {
  const r = await page.evaluate(() => ({
    count: document.querySelectorAll('mjx-container').length,
    errors: [...document.querySelectorAll('mjx-merror, [data-mjx-error]')]
      .map(e => e.getAttribute('data-mjx-error') || e.textContent).slice(0, 3),
    katex: document.querySelectorAll('.katex').length,
    anim: document.querySelectorAll('#plot-subspace-anim .anim-desc mjx-container').length,
  }));
  test('MathJax equations rendered', r.count >= 20, `got ${r.count}`);
  test('No MathJax errors', r.errors.length === 0, r.errors.join(' | '));
  test('No KaTeX left', r.katex === 0, `${r.katex} .katex elements`);
  test('Math typeset in the animation step text', r.anim >= 5, `${r.anim} in the step text`);

  // TeX delimiters left in the visible text mean math that wasn't typeset.
  const raw = await page.evaluate(() =>
    [...document.querySelectorAll('.post p, .post li, .post th, .post td, .post .margin-note, .post figcaption, .anim-desc div')]
      .filter(el => /\$|\\\(|\\\[/.test(el.innerText))
      .map(el => el.innerText.replace(/\s+/g, ' ').match(/.{0,40}(\$|\\\(|\\\[).{0,40}/)?.[0]));
  test('No unrendered math in prose', raw.length === 0, raw.join(' | ').substring(0, 200));
}

async function testAnalogyInput() {
  const hasButton = await page.evaluate(() => !!document.getElementById('analogy-go'));
  test('Analogy button exists', hasButton);

  // Click it and check result
  await page.click('#analogy-go');
  await new Promise(r => setTimeout(r, 3000));
  const result = await page.evaluate(() =>
    document.getElementById('analogy-result')?.textContent || '');
  test('Analogy produces result', result.includes('queen') || result.includes('is to'),
    result.substring(0, 80));
}

async function testSteeringAnimation() {
  const has = await page.evaluate(() => ({
    plot: !!document.querySelector('#plot-gendered-steer svg.plot'),
    button: !!document.querySelector('.steer-controls button'),
  }));
  test('Steering plot exists', has.plot);
  test('Steer button exists', has.button);
}

async function testDimensionTransitionAnimation() {
  // Start in 2D, switch to 1D, verify points animate (SVG stays, positions change)
  const plotSel = '#plot-numbers-words';

  // Get initial point positions in 2D
  const before2D = await page.evaluate((sel) => {
    const points = [...document.querySelectorAll(`${sel} svg.plot circle.point`)];
    return points.slice(0, 3).map(p => ({
      cx: parseFloat(p.getAttribute('cx')),
      cy: parseFloat(p.getAttribute('cy')),
    }));
  }, plotSel);

  // Switch to 1D
  await page.evaluate(() => {
    const bars = document.querySelectorAll('#eigen-numbers-words svg g.eigen-col');
    if (bars.length >= 1) bars[0].dispatchEvent(new Event('click'));
  });

  // Check mid-animation: SVG should still exist (not destroyed and rebuilt)
  await new Promise(r => setTimeout(r, 100));
  const midAnim = await page.evaluate((sel) => {
    const svg = document.querySelector(`${sel} svg.plot`);
    const points = [...(svg?.querySelectorAll('circle.point') || [])];
    return {
      svgExists: !!svg,
      pointCount: points.length,
    };
  }, plotSel);
  test('Dimension transition: SVG preserved during 1D↔2D animation', midAnim.svgExists);
  test('Dimension transition: points exist during animation', midAnim.pointCount > 0,
    `${midAnim.pointCount} points`);

  // Wait for animation to complete
  await new Promise(r => setTimeout(r, 1000));

  // After animation: y-coords should be near 0 (1D = strip plot rendered as 2D with y≈0)
  const after1D = await page.evaluate((sel) => {
    const points = [...document.querySelectorAll(`${sel} svg.plot circle.point`)];
    const ys = points.map(p => parseFloat(p.getAttribute('cy')));
    const allSameY = ys.every(y => Math.abs(y - ys[0]) < 1);
    return { allSameY, sampleY: ys.slice(0, 3) };
  }, plotSel);
  test('Dimension transition: 1D points on same y-line', after1D.allSameY,
    `y-values: ${after1D.sampleY.map(y => y.toFixed(1)).join(', ')}`);

  // Switch back to 2D
  await page.evaluate(() => {
    const bars = document.querySelectorAll('#eigen-numbers-words svg g.eigen-col');
    if (bars.length >= 2) bars[1].dispatchEvent(new Event('click'));
  });
  await new Promise(r => setTimeout(r, 1000));

  // Points should have spread out in y
  const back2D = await page.evaluate((sel) => {
    const points = [...document.querySelectorAll(`${sel} svg.plot circle.point`)];
    const ys = points.map(p => parseFloat(p.getAttribute('cy')));
    const yRange = Math.max(...ys) - Math.min(...ys);
    return { yRange };
  }, plotSel);
  test('Dimension transition: 2D points spread in y', back2D.yRange > 10,
    `y-range: ${back2D.yRange.toFixed(1)}`);

  // Test 3D transition: should fade out/in
  await page.evaluate(() => {
    const bars = document.querySelectorAll('#eigen-numbers-words svg g.eigen-col');
    if (bars.length >= 3) bars[2].dispatchEvent(new Event('click'));
  });
  await new Promise(r => setTimeout(r, 500));
  // 3D is now projected SVG with rotation, not canvas
  const has3D = await page.evaluate((sel) =>
    !!document.querySelector(`${sel} svg.plot`), plotSel);
  test('Dimension transition: 3D SVG exists (projected)', has3D);

  // Switch back to 2D for other tests
  await page.evaluate(() => {
    const bars = document.querySelectorAll('#eigen-numbers-words svg g.eigen-col');
    if (bars.length >= 2) bars[1].dispatchEvent(new Event('click'));
  });
  await new Promise(r => setTimeout(r, 1000));
}

async function testPanZoom() {
  // Check all SVG plots have zoom infrastructure
  const allPlots = await page.evaluate(() => {
    const svgs = [...document.querySelectorAll('svg.plot')];
    return svgs
      .filter(svg => {
        // Skip non-zoomable plots (e.g., subspace animation has its own controls)
        const container = svg.closest('.plot-container');
        return container && !container.id.includes('subspace-anim');
      })
      .map(svg => ({
        hasZoomContainer: !!svg.querySelector('g.zoom-container'),
        hasCursor: svg.style.cursor === 'grab',
        id: svg.closest('.plot-container')?.id || 'unknown',
      }));
  });

  const allHaveZoom = allPlots.every(p => p.hasZoomContainer);
  const allHaveCursor = allPlots.every(p => p.hasCursor);
  test('Pan+zoom: all plots have zoom container', allHaveZoom,
    allPlots.filter(p => !p.hasZoomContainer).map(p => p.id).join(', ') || 'all OK');
  test('Pan+zoom: all plots have grab cursor', allHaveCursor,
    allPlots.filter(p => !p.hasCursor).map(p => p.id).join(', ') || 'all OK');

  // Test that zoom is wired up by programmatically dispatching a zoom transform
  const zoomWorks = await page.evaluate(() => {
    const svg = document.querySelector('#plot-superlatives svg.plot');
    const zoomG = svg?.querySelector('g.zoom-container');
    if (!svg || !zoomG) return { wired: false };

    // Dispatch a wheel event to trigger d3.zoom
    const rect = svg.getBoundingClientRect();
    const evt = new WheelEvent('wheel', {
      deltaY: -100, clientX: rect.left + rect.width / 2, clientY: rect.top + rect.height / 2,
      bubbles: true, cancelable: true
    });
    svg.dispatchEvent(evt);

    // Check if transform was applied
    const transform = zoomG.getAttribute('transform');
    return { wired: true, hasTransform: !!transform, transform };
  });
  test('Pan+zoom: wheel event triggers zoom', zoomWorks.hasTransform,
    zoomWorks.transform || 'no transform');

  // Click-to-expand is disabled, so we just verify zoom didn't break the plot
  const wordsAfterZoom = await page.evaluate(() =>
    document.querySelectorAll('#plot-superlatives svg.plot text.word-label').length);
  test('Pan+zoom: plot intact after zooming', wordsAfterZoom > 0,
    `${wordsAfterZoom} words`);
}

async function testPanZoomDoesNotBreakOtherPlots() {
  // Verify that zoom on one plot doesn't affect another
  const analogySvg = await page.evaluate(() =>
    !!document.querySelector('#plot-analogy-king svg.plot g.zoom-container'));
  test('Pan+zoom: analogy plot also has zoom', analogySvg);

  const steeringSvg = await page.evaluate(() =>
    !!document.querySelector('#plot-gendered-steer svg.plot g.zoom-container'));
  test('Pan+zoom: steering plot also has zoom', steeringSvg);
}

async function testQueryMarker3D() {
  // In 3D the plot auto-rotates (while on screen); the analogy query marker (×) must move
  // with its label.
  await page.evaluate(() => document.getElementById('plot-analogy-king').scrollIntoView({ block: 'center' }));
  await page.evaluate(() => {
    const bars = document.querySelectorAll('#eigen-analogy-king svg g.eigen-col');
    if (bars.length >= 3) bars[2].dispatchEvent(new Event('click'));
  });
  await new Promise(r => setTimeout(r, 2500));
  const sample = () => page.evaluate(() => {
    const g = document.querySelector('#plot-analogy-king svg.plot g.main');
    const m = g?.querySelector('text.query-marker');
    const lab = g && [...g.querySelectorAll('text.word-label')].find(t => t.textContent === 'query');
    const t = lab?.getAttribute('transform')?.match(/translate\(([-\d.]+),\s*([-\d.]+)\)/);
    if (!m || !t) return null;
    return { mx: +m.getAttribute('x'), my: +m.getAttribute('y'), lx: +t[1], ly: +t[2] };  // label transform starts at its point
  });
  const s1 = await sample();
  await new Promise(r => setTimeout(r, 1000));
  const s2 = await sample();
  // Restore 2D so later tests (pan/zoom) see the default state
  await page.evaluate(() => {
    const bars = document.querySelectorAll('#eigen-analogy-king svg g.eigen-col');
    if (bars.length >= 2) bars[1].dispatchEvent(new Event('click'));
  });
  await new Promise(r => setTimeout(r, 1500));
  test('Query marker 3D: marker and label found', !!(s1 && s2));
  if (!s1 || !s2) return;
  const gap = s => Math.hypot(s.mx - s.lx, s.my - s.ly);
  test('Query marker 3D: marker moves while rotating', Math.hypot(s2.mx - s1.mx, s2.my - s1.my) > 1,
    `moved ${Math.hypot(s2.mx - s1.mx, s2.my - s1.my).toFixed(1)}px`);
  test('Query marker 3D: marker stays on its label', gap(s1) < 1 && gap(s2) < 1,
    `gaps ${gap(s1).toFixed(1)}px, ${gap(s2).toFixed(1)}px`);
}

async function testSuperlativesComplete() {
  const words = await page.evaluate(() =>
    [...document.querySelectorAll('#plot-superlatives svg.plot text.word-label')]
      .map(t => t.textContent || t.innerHTML));
  const hasSoftest = words.includes('softest');
  const hasMeanest = words.includes('meanest');
  // Note: after click-to-expand, count may be > 30
  test('Superlatives: softest present', hasSoftest);
  test('Superlatives: meanest present', hasMeanest);
}

async function testFemineFirst() {
  const firstWord = await page.evaluate(() => {
    const labels = document.querySelectorAll('#plot-gendered-steer svg.plot text.word-label');
    return labels[0]?.textContent || labels[0]?.innerHTML || '';
  });
  test('Gendered pairs feminine first', firstWord === 'woman',
    `first word: "${firstWord}"`);
}

async function testAcknowledgments() {
  const ackText = await page.evaluate(() => {
    // Find the section that credits Mueller by its heading ("Closing Remarks", formerly "Acknowledgments")
    const headings = [...document.querySelectorAll('h2, h3')];
    const ackH = headings.find(h => /acknowledg|closing remarks/i.test(h.textContent));
    if (!ackH) return '';
    let text = '';
    let el = ackH.nextElementSibling;
    while (el && !/^H[1-3]$/.test(el.tagName)) { text += el.textContent; el = el.nextElementSibling; }
    return text;
  });
  test('Mueller acknowledged', ackText.includes('Mueller'));
  const citations = await page.evaluate(() => {
    const headings = [...document.querySelectorAll('h2, h3')];
    const refH = headings.find(h => /references/i.test(h.textContent));
    if (!refH) return 0;
    const ol = refH.nextElementSibling;
    return ol?.querySelectorAll('li').length || 0;
  });
  test('Citations present', citations >= 2, `got ${citations}`);
}

async function testDefaultVocab() {
  const active = await page.evaluate(() =>
    document.querySelector('.vocab-selector button.active')?.dataset.size || '');
  test('Default vocab is medium', active === 'medium', `got "${active}"`);
}

async function testExplorer() {
  // Default content should have rendered a plot on load
  const defaultPlot = await page.evaluate(() =>
    !!document.querySelector('#plot-explorer svg.plot'));
  test('Explorer: default plot rendered on load', defaultPlot);

  const defaultWords = await page.evaluate(() =>
    document.querySelectorAll('#plot-explorer svg.plot text.word-label').length);
  test('Explorer: default plot has words', defaultWords > 0, `${defaultWords} words`);

  // Type custom input (live update, debounced 500ms)
  await page.evaluate(() => {
    const el = document.getElementById('explorer-input');
    el.value = 'king queen prince princess\nman woman boy girl';
    el.dispatchEvent(new Event('input'));
  });
  await new Promise(r => setTimeout(r, 3000));

  const customWords = await page.evaluate(() => {
    const labels = [...document.querySelectorAll('#plot-explorer svg.plot text.word-label')];
    return labels.map(l => l.textContent);
  });
  test('Explorer: custom plot has expected words', customWords.includes('king') && customWords.includes('girl'),
    customWords.join(', '));

  // Check missing word handling
  await page.evaluate(() => {
    const el = document.getElementById('explorer-input');
    el.value = 'xyznotaword123';
    el.dispatchEvent(new Event('input'));
  });
  await new Promise(r => setTimeout(r, 1000));
  const errorMsg = await page.evaluate(() =>
    document.getElementById('explorer-status')?.textContent || '');
  test('Explorer: shows error for missing words', errorMsg.includes('Need at least') || errorMsg.includes('not found'),
    errorMsg.substring(0, 80));
}

async function testVocabSizes() {
  // SIZES[*].bytes in index.html must match the data files (the progress bar uses them).
  const fs = await import('node:fs');
  const html = fs.readFileSync(new globalThis.URL('./index.html', import.meta.url), 'utf8');
  for (const name of ['small', 'medium']) {
    const m = html.match(new RegExp(`data/glove-${name}\\.bin',\\s*label: '[^']*', bytes: (\\d+)`));
    const actual = fs.statSync(new globalThis.URL(`./data/glove-${name}.bin`, import.meta.url)).size;
    test(`SIZES.${name}.bytes matches glove-${name}.bin`, m && +m[1] === actual, `${m?.[1]} vs ${actual}`);
  }
}

async function testSeamlessDimSwitch() {
  // Walk 2->1->3->2->3->1->2 (every ordered pair of 1D, 2D, 3D) on an EmbeddingViz and a
  // SteeringViz plot. No dot moves more than 50px in one frame (the old switches jumped
  // 83-194px; a smooth switch peaks near 10-35px, more when frames are slow), and each
  // return to 1D or 2D lands exactly where that view was before.
  for (const id of ['plot-gender-pairs', 'plot-gendered-steer']) {
    await page.evaluate(id => document.getElementById(id).scrollIntoView({ block: 'center' }), id);
    const r = await page.evaluate(async (id) => {
      const eig = id.replace('plot-', 'eigen-');
      const pos = () => [...document.querySelectorAll(`#${id} svg.plot circle`)].map(c =>
        [+c.getAttribute('cx'), +c.getAttribute('cy')]);
      const click = dims => document.querySelectorAll(`#${eig} g.eigen-col`)[dims - 1]
        .dispatchEvent(new MouseEvent('click', { bubbles: true }));
      const seen = { 2: pos() };
      let worst = 0, back = 0, prev = pos(), going = true;
      const loop = () => {
        const p = pos();
        if (p.length === prev.length) for (let i = 0; i < p.length; i++)
          worst = Math.max(worst, Math.hypot(p[i][0] - prev[i][0], p[i][1] - prev[i][1]));
        prev = p; if (going) requestAnimationFrame(loop);
      };
      requestAnimationFrame(loop);
      // 1D/2D are still once a switch ends: wait until the dots stop moving (up to 4s).
      const settle = async () => {
        let a = pos();
        for (let k = 0; k < 40; k++) {
          await new Promise(r => setTimeout(r, 100));
          const b = pos();
          if (b.every((q, i) => q[0] === a[i][0] && q[1] === a[i][1])) return b;
          a = b;
        }
        return a;
      };
      for (const d of [1, 3, 2, 3, 1, 2]) {
        click(d);
        await new Promise(r => setTimeout(r, d === 3 ? 1300 : 600));
        if (d !== 3) {
          const p = await settle();
          if (seen[d]) back = Math.max(back, ...seen[d].map((q, i) => Math.hypot(q[0] - p[i][0], q[1] - p[i][1])));
          seen[d] = p;
        }
      }
      going = false;
      return { worst, back };
    }, id);
    test(`${id}: 1D/2D/3D switches have no jump`, r.worst < 50, `largest per-frame move ${r.worst.toFixed(1)}px`);
    test(`${id}: switching back lands on the same layout`, r.back < 0.5, `max offset ${r.back.toFixed(2)}px`);
  }
}

async function testSubspaceAnimation() {
  // The step-by-step subspace animation: at every step, 2D -> 3D -> 2D lands back on the same
  // picture, no visible element moves more than 50px in one frame (the old 2D<->3D switch
  // rebuilt the scene at a different scale), and the drawn direction is the top eigenvector
  // of the pair differences, as the step-3 caption says.
  await page.evaluate(() => document.getElementById('plot-subspace-anim').scrollIntoView({ block: 'center' }));
  const r = await page.evaluate(async () => {
    const root = document.querySelector('#plot-subspace-anim svg.plot');
    const sleep = ms => new Promise(r => setTimeout(r, ms));
    const vis = el => { let o = 1; for (let e = el; e && e !== root; e = e.parentNode) o *= +(e.getAttribute('opacity') ?? 1); return o; };
    const snap = () => {
      const pos = [], seen = [];
      const push = (el, ...xy) => { const v = vis(el) > 0.02; for (let i = 0; i < xy.length; i += 2) { pos.push(xy[i], xy[i + 1]); seen.push(v); } };
      for (const c of root.querySelectorAll('circle')) push(c, +c.getAttribute('cx'), +c.getAttribute('cy'));
      for (const t of root.querySelectorAll('text')) push(t, +t.getAttribute('x'), +t.getAttribute('y'));
      for (const l of root.querySelectorAll('line')) push(l, +l.getAttribute('x1'), +l.getAttribute('y1'), +l.getAttribute('x2'), +l.getAttribute('y2'));
      return { pos, seen };
    };
    let prev = snap(), worst = 0, going = true;
    const loop = () => {
      const s = snap();
      for (let i = 0; i + 1 < s.pos.length; i += 2) {
        if (!s.seen[i] && !prev.seen[i]) continue;
        worst = Math.max(worst, Math.hypot(s.pos[i] - prev.pos[i], s.pos[i + 1] - prev.pos[i + 1]));
      }
      prev = s; if (going) requestAnimationFrame(loop);
    };
    requestAnimationFrame(loop);
    const click = d => document.querySelectorAll('#eigen-subspace-anim g.eigen-col')[d - 1].dispatchEvent(new MouseEvent('click', { bubbles: true }));
    const next = () => document.querySelector('#plot-subspace-anim .anim-controls button').click();
    const settle = async () => { let a = JSON.stringify(snap().pos); for (let k = 0; k < 40; k++) { await sleep(100); const b = JSON.stringify(snap().pos); if (a === b) return JSON.parse(b); a = b; } return null; };
    let back = 0, unsettled = 0, cosine = null;
    for (let s = 0; s < 5; s++) {
      const A = await settle();
      if (s === 2) {
        // Differences d_i (the moved pair arrows) and the direction arrow, in screen space
        // (a uniform scale and a y flip of the layout, so eigenvectors carry over).
        const d = [...root.querySelectorAll('g.trans-arrows line')].map(l => [l.x2.baseVal.value - l.x1.baseVal.value, l.y2.baseVal.value - l.y1.baseVal.value]);
        const a = d.reduce((t, v) => t + v[0] * v[0], 0), b = d.reduce((t, v) => t + v[0] * v[1], 0), c = d.reduce((t, v) => t + v[1] * v[1], 0);
        const lam = (a + c) / 2 + Math.hypot((a - c) / 2, b);
        const ev = Math.abs(b) > 1e-12 ? [b, lam - a] : (a >= c ? [1, 0] : [0, 1]);
        const dl = root.querySelector('g.dir-arrow line');
        const dv = [dl.x2.baseVal.value - dl.x1.baseVal.value, dl.y2.baseVal.value - dl.y1.baseVal.value];
        cosine = Math.abs(ev[0] * dv[0] + ev[1] * dv[1]) / Math.hypot(...ev) / Math.hypot(...dv);
      }
      click(3); await sleep(1400);
      click(2); const B = await settle();
      if (!A || !B) unsettled++;
      else for (let i = 0; i < A.length; i++) back = Math.max(back, Math.abs(A[i] - B[i]));
      next(); await sleep(1500);
    }
    going = false;
    return { worst, back, unsettled, cosine };
  });
  test('Subspace animation: 2D/3D switches have no jump', r.worst < 50, `largest per-frame move ${r.worst.toFixed(1)}px`);
  test('Subspace animation: 3D -> 2D lands on the same picture at every step', r.back < 0.5 && r.unsettled === 0,
    `max offset ${r.back.toFixed(2)}px, ${r.unsettled} unsettled`);
  test('Subspace animation: direction is the top eigenvector of the differences', r.cosine !== null && r.cosine > 0.99999,
    `|cos| = ${r.cosine}`);
}

async function testOffscreenPause() {
  // A 3D plot stops spinning while scrolled off screen and resumes when back.
  const id = 'plot-gender-pairs';
  const pos = () => page.evaluate(id => [...document.querySelectorAll(`#${id} svg.plot circle`)].map(c => c.getAttribute('cx')).join(), id);
  const click = d => page.evaluate((id, d) => document.querySelectorAll(`#${id.replace('plot-', 'eigen-')} g.eigen-col`)[d - 1]
    .dispatchEvent(new MouseEvent('click', { bubbles: true })), id, d);
  await page.evaluate(id => document.getElementById(id).scrollIntoView({ block: 'center' }), id);
  await click(3); await new Promise(r => setTimeout(r, 1500));
  await page.evaluate(() => window.scrollTo(0, document.body.scrollHeight));
  await new Promise(r => setTimeout(r, 300));
  const a = await pos(); await new Promise(r => setTimeout(r, 500)); const b = await pos();
  await page.evaluate(id => document.getElementById(id).scrollIntoView({ block: 'center' }), id);
  await new Promise(r => setTimeout(r, 300));
  const c = await pos(); await new Promise(r => setTimeout(r, 500)); const d = await pos();
  await click(2); await new Promise(r => setTimeout(r, 2000));
  test('3D plot pauses its spin off screen', a === b);
  test('3D plot resumes spinning on screen', c !== d);
}

async function testSpinRightAfterLoad() {
  // Fresh page: switch a plot to 3D as soon as loading ends, while the page is still busy.
  // It must keep spinning. (The on-screen check once read a stale "off screen" update that
  // arrived in the same batch as the current one, and the plot stopped after the switch.)
  const p = await browser.newPage();
  await p.setViewport({ width: 1400, height: 900 });
  await p.goto(URL, { waitUntil: 'domcontentloaded', timeout: 60000 });
  await p.waitForFunction(() => document.getElementById('loading-overlay').classList.contains('hidden'), { timeout: 90000 });
  const id = 'plot-gender-pairs';
  await p.evaluate(id => document.getElementById(id).scrollIntoView({ block: 'center' }), id);
  await new Promise(r => setTimeout(r, 300));
  await p.evaluate(id => document.querySelectorAll(`#${id.replace('plot-', 'eigen-')} g.eigen-col`)[2]
    .dispatchEvent(new MouseEvent('click', { bubbles: true })), id);
  await new Promise(r => setTimeout(r, 1500));
  const pos = () => p.evaluate(id => [...document.querySelectorAll(`#${id} svg.plot circle`)].map(c => c.getAttribute('cx')).join(), id);
  const a = await pos(); await new Promise(r => setTimeout(r, 400)); const b = await pos();
  await p.close();
  test('3D plot spins when switched right after loading', a !== b);
}

async function testNo400K() {
  const n = await page.evaluate(() => document.querySelectorAll('[data-size="large"]').length);
  test('No 400K vocabulary button (file is not deployed)', n === 0, `${n} found`);
}

async function testPhoneLayout() {
  // Fresh page at phone width: no sideways scroll, eigenvalue bars don't cover plot points,
  // hero labels stay inside the canvas.
  const p = await browser.newPage();
  await p.setViewport({ width: 390, height: 844, deviceScaleFactor: 2, isMobile: true, hasTouch: true });
  await p.goto(URL, { waitUntil: 'domcontentloaded', timeout: 60000 });
  await p.waitForFunction(() => document.getElementById('loading-overlay')?.classList.contains('hidden'), { timeout: 90000 });
  await new Promise(r => setTimeout(r, 2000));
  const r = await p.evaluate(() => {
    const overlaps = [];
    for (const row of document.querySelectorAll('.figure-row')) {
      const eig = row.querySelector('.eigen-margin');
      if (!eig || !eig.firstElementChild) continue;
      const er = eig.getBoundingClientRect();
      const hit = [...row.querySelectorAll('.plot-container circle, .plot-container text')].some(el => {
        const b = el.getBoundingClientRect();
        return b.width > 0 && b.right > er.left && b.left < er.right && b.bottom > er.top && b.top < er.bottom;
      });
      if (hit) overlaps.push(row.querySelector('.plot-container')?.id);
    }
    return { vw: document.documentElement.clientWidth, sw: document.documentElement.scrollWidth, overlaps };
  });
  test('Phone: no sideways scroll', r.sw <= r.vw, `scrollWidth ${r.sw}, viewport ${r.vw}`);
  test('Phone: eigenvalue bars do not cover plot points', r.overlaps.length === 0, r.overlaps.join(', '));

  const eqs = await p.evaluate(() => [...document.querySelectorAll('mjx-container[display="true"]')]
    .filter(e => e.scrollWidth > e.clientWidth + 1).map(e => `${e.scrollWidth}px in ${e.clientWidth}px`));
  test('Phone: every display equation fits the column', eqs.length === 0, eqs.join(', '));
  const ov = await labelOverlaps(p, 'plot-superlatives');
  // Guard at the measured count: 23 before label placement, 5 after it, 9 once MDS was fit
  // on the words only (a727c9f), which changed the layout (timv OK'd 9, 2026-11-27).
  test('Phone: superlatives labels mostly clear of each other', ov <= 9, `${ov} overlapping pairs (23 before label placement)`);

  // A one-finger swipe over a 2D plot scrolls the page; it doesn't pan the plot.
  await p.evaluate(() => document.getElementById('plot-superlatives').scrollIntoView({ block: 'center' }));
  await sleep(500);
  const box = await (await p.$('#plot-superlatives svg.plot')).boundingBox();
  const y0 = await p.evaluate(() => scrollY);
  const x = box.x + box.width * 0.5, y = box.y + box.height * 0.7;
  await p.touchscreen.touchStart(x, y);
  for (let k = 1; k <= 10; k++) await p.touchscreen.touchMove(x, y - 15 * k);
  await p.touchscreen.touchEnd();
  await sleep(600);
  const swiped = await p.evaluate(() => ({ y: scrollY,
    t: document.querySelector('#plot-superlatives g.zoom-container').getAttribute('transform') }));
  test('Phone: a one-finger swipe over a 2D plot scrolls the page', swiped.y - y0 > 50 && !swiped.t,
    `scrolled ${Math.round(swiped.y - y0)}px, plot transform ${swiped.t}`);

  // 1D: the vertical labels fit inside the canvas (the longest were cut off on phones).
  await p.evaluate(() => document.getElementById('plot-gender-pairs').scrollIntoView({ block: 'center' }));
  await p.evaluate(() => document.querySelectorAll('#eigen-gender-pairs g.eigen-col')[0]
    .dispatchEvent(new MouseEvent('click', { bubbles: true })));
  await sleep(2000);
  const clipped = await p.evaluate(() => {
    const sb = document.querySelector('#plot-gender-pairs svg.plot').getBoundingClientRect();
    return [...document.querySelectorAll('#plot-gender-pairs text.word-label')].filter(t => t.textContent.trim()).filter(t => {
      const b = t.getBoundingClientRect();
      return b.top < sb.top - 1 || b.bottom > sb.bottom + 1 || b.left < sb.left - 1 || b.right > sb.right + 1;
    }).map(t => t.textContent);
  });
  test('Phone: 1D labels fit inside the canvas', clipped.length === 0, clipped.join(', '));
  await p.close();
}

async function testMissingWordNotes() {
  // Run last: switches the page to the 10K vocabulary.
  const n50 = await page.evaluate(() => document.querySelectorAll('.missing-words').length);
  test('No missing-word notes at 50K', n50 === 0, `${n50} notes`);
  await page.evaluate(() => { window.__oldHero = document.querySelector('#hero-viz canvas'); });
  await page.click('#vocab-selector button[data-size="small"]');
  await page.waitForFunction(() => document.getElementById('loading-overlay').classList.contains('hidden'), { timeout: 60000 });
  await new Promise(r => setTimeout(r, 2000));
  // The switch rebuilds everything once and frees the old hero's WebGL context.
  const sw = await page.evaluate(() => {
    const c = window.__oldHero, gl = c.getContext('webgl2') || c.getContext('webgl');
    return {
      lost: !!gl && gl.isContextLost(), attached: c.isConnected,
      canvases: document.querySelectorAll('#hero-viz canvas').length,
      extra: [...document.querySelectorAll('.plot-container')].filter(el => el.querySelectorAll('svg.plot').length > 1).map(el => el.id),
    };
  });
  test('Vocabulary switch: the old hero is removed and its WebGL context freed', sw.lost && !sw.attached && sw.canvases === 1,
    `context lost ${sw.lost}, still attached ${sw.attached}, ${sw.canvases} hero canvases`);
  test('Vocabulary switch: one plot per container', sw.extra.length === 0, sw.extra.join(', '));
  const notes = await page.evaluate(() =>
    [...document.querySelectorAll('.missing-words')].map(n => `${n.dataset.for}: ${n.textContent}`));
  test('10K: size plot says "miniature" is left out', notes.length === 1 &&
    notes[0].startsWith('plot-size-pairs') && notes[0].includes('miniature'), notes.join(' | ').substring(0, 160));
}

const sleep = ms => new Promise(r => setTimeout(r, ms));

async function testFrontMatter() {
  const r = await page.evaluate(() => ({
    text: document.querySelector('.entry-content')?.innerText.slice(0, 400) || '',
    caption: document.querySelector('figure figcaption')?.innerText || '',
    links: [...document.querySelectorAll('figure figcaption a')].map(a => a.href),
    refs: document.querySelector('ol.references')?.innerText || '',
    og: document.querySelector('meta[property="og:title"]')?.content,
  }));
  test('No draft banner', !/work in progress|\bDraft\b/.test(r.text));
  test("Co-occurrence figure credits Potts's slides and the IMDB data",
    r.caption.includes('Potts') && r.links.some(h => h.includes('web.archive.org')) && r.links.some(h => h.includes('P11-1015')),
    r.caption.substring(0, 120));
  test('References list Potts (2015) and Maas et al. (2011)', r.refs.includes('Potts, C. (2015)') && r.refs.includes('Maas, A. L.'));
  test('Link-preview metadata present', r.og === 'Steering Word Embeddings', `og:title ${r.og}`);
}

async function testDoctorAfterDefinition() {
  // The edit box shows what the plot does, steering line included; the plot highlights
  // the analogy's words and its answer, physician.
  const def = await page.evaluate(async () => {
    const row = document.getElementById('plot-doctor-after').closest('.figure-row');
    row.querySelector('.dsl-edit-btn').click();
    await new Promise(r => setTimeout(r, 200));
    const v = row.nextElementSibling?.querySelector('textarea')?.value || '';
    row.querySelector('.dsl-edit-btn').click();  // close it again
    return v;
  });
  test('Doctor after steering: definition includes the steering pairs',
    def.includes('? man : woman :: doctor') && def.includes('~ she - he, woman - man,'), def.replace(/\n/g, ' / ').substring(0, 120));
  const hl = await page.evaluate(() => {
    const svg = document.querySelector('#plot-doctor-after svg.plot');
    const labels = [...svg.querySelectorAll('text.word-label')];
    // The word is the label's first text node (a gray similarity may follow in a tspan).
    return [...svg.querySelectorAll('circle.point')].map((c, i) => c.getAttribute('r') === '5' ? labels[i].firstChild.textContent : null)
      .filter(Boolean).sort();
  });
  test('Doctor after steering: highlights man, woman, doctor and physician',
    hl.join(',') === 'doctor,man,physician,woman', hl.join(','));
}

async function testExplorerSyntax() {
  const run = async (text) => {
    await page.evaluate(t => { const el = document.getElementById('explorer-input'); el.value = t; el.dispatchEvent(new Event('input')); }, text);
    await sleep(1500);
    return page.evaluate(() => ({
      status: document.getElementById('explorer-status').textContent,
      words: [...document.querySelectorAll('#plot-explorer svg.plot text.word-label')].map(t => t.textContent),
    }));
  };
  let r = await run('doctor nurse teacher\n~ gender: she - he, woman - man');
  test('Explorer: "~ label:" keeps every pair', r.status.includes('2 steering pairs'), r.status);
  r = await run('x-ray scan\ndoctor nurse');
  test('Explorer: a hyphenated word is one word', r.words.includes('x-ray'), r.status);
  const before = r.words.join(',');
  r = await run('doctor nurse\n~ she-he');
  test("Explorer: a pair it can't read is reported and the plot left as it was",
    r.status.includes("can't read \"she-he\"") && r.words.join(',') === before, r.status.substring(0, 100));
  r = await run('king queen');
  test('Explorer: two words ask for a third instead of drawing NaN coordinates', r.status.includes('Need at least 3 words'), r.status);
  const help = await page.evaluate(() => [...document.querySelectorAll('h2')].find(h => h.textContent === 'Explore')
    ?.nextElementSibling?.nextElementSibling?.innerText || '');
  test('Explorer help lists ~, = connect and # label', help.includes('~ a - b, c - d') && help.includes('= connect') && help.includes('# label'));

  // Lassos ("# label" blocks): one outline per block, around that block's words, drawn
  // without NaN in 2D, 1D and 3D; a label with no word lines under it is reported.
  const lassos = () => page.evaluate(() => [...document.querySelectorAll('#plot-explorer g.lasso')].map(g => ({
    label: g.querySelector('text').textContent, members: g.__data__.members.length,
    ok: !/NaN|undefined/.test((g.querySelector('path').getAttribute('d') || 'NaN') + g.querySelector('text').getAttribute('x')),
  })));
  await run('# fruit\napple banana cherry\n# animals\ndog cat horse\n#\ncar truck');
  const clickDims = k => page.evaluate(k => document.querySelectorAll('#eigen-explorer g.eigen-col')[k - 1]
    .dispatchEvent(new MouseEvent('click', { bubbles: true })), k);
  for (const k of [2, 1, 3]) {
    if (k !== 2) { await clickDims(k); await sleep(1500); }
    const ls = await lassos();
    test(`Explorer: "# label" lassos in ${k}D`,
      ls.map(l => `${l.label}:${l.members}`).join(',') === 'fruit:3,animals:3' && ls.every(l => l.ok), JSON.stringify(ls));
  }
  await clickDims(2); await sleep(1500);
  r = await run('doctor nurse\n# empty');
  test('Explorer: a "# label" with no words under it is reported', r.status.includes('"# empty" has no word lines under it'), r.status);
}

async function testProseBeforeVectors() {
  // Hold the vectors back: the article must be readable, with placeholders in the plots.
  const p = await browser.newPage();
  await p.setViewport({ width: 1400, height: 900 });
  await p.setRequestInterception(true);
  let release;
  const gate = new Promise(r => { release = r; });
  p.on('request', async req => {
    if (req.url().includes('/data/glove-')) await gate;
    req.continue();
  });
  await p.goto(URL, { waitUntil: 'domcontentloaded', timeout: 60000 });
  await sleep(2000);
  const during = await p.evaluate(() => {
    const bar = document.getElementById('loading-overlay');
    const mid = document.elementFromPoint(innerWidth / 2, innerHeight / 3);
    return {
      barH: bar.getBoundingClientRect().height, barShown: !bar.classList.contains('hidden'),
      midInBar: !!mid?.closest('#loading-overlay'),
      placeholders: [...document.querySelectorAll('.plot-container')]
        .filter(c => !c.firstChild && getComputedStyle(c, '::before').content.includes('Loading')).length,
    };
  });
  release();
  await p.waitForFunction(() => document.getElementById('loading-overlay').classList.contains('hidden'), { timeout: 90000 });
  const after = await p.evaluate(() => ({
    loading: document.body.classList.contains('vectors-loading'), svgs: document.querySelectorAll('svg.plot').length,
  }));
  await p.close();
  test('Loading: the article is readable while the vectors download', during.barShown && during.barH < 120 && !during.midInBar,
    `loading bar ${Math.round(during.barH)}px tall`);
  test('Loading: plots hold placeholders until the vectors arrive', during.placeholders >= 10, `${during.placeholders} placeholders`);
  test('Loading: placeholders give way to the plots', !after.loading && after.svgs >= 12, `${after.svgs} plots`);
}

async function testProseNumbers() {
  // Recompute, from the vector files, every number and result the prose states, at 10K and 50K.
  const fs = await import('node:fs');
  const html = fs.readFileSync(new globalThis.URL('./index.html', import.meta.url), 'utf8');
  const bytes = name => +html.match(new RegExp(`data/glove-${name}\\.bin',\\s*label: '[^']*', bytes: (\\d+)`))[1];
  const prose = await page.evaluate(() => document.querySelector('.entry-content').innerText.replace(/\s+/g, ' '));
  for (const phrase of ['king scores 0.84 and queen 0.77', 'doctor itself (0.87)', 'nurse (0.77), ahead of physician (0.72)',
    'shrinks from 0.17 to 0.05', 'the cosines between these three are 0.44 to 0.64', '99% of cosines between differences of random word pairs fall below 0.31',
    'puts pregnancy, babies, mothers, and women\'s names at one end, and defensive, tackle, NFL, and men\'s names at the other'])
    test(`Prose states "${phrase}"`, prose.includes(phrase));
  for (const name of ['small', 'medium']) {
    const r = await page.evaluate(async (name, nbytes) => {
      const { Embeddings, loadEmbeddings } = await import('./js/embeddings.js');
      const emb = await loadEmbeddings(`data/glove-${name}.bin`, () => {}, nbytes);
      const pairs = [['she','he'], ['woman','man'], ['herself','himself'], ['her','him'], ['hers','his'],
        ['gal','guy'], ['girl','boy'], ['girls','boys'], ['female','male'], ['females','males']];
      const st = emb.steer(pairs, 10);
      const q = (E, a, b, c) => {
        const v = new Float32Array(E.dims), va = E.vec(a), vb = E.vec(b), vc = E.vec(c);
        for (let i = 0; i < E.dims; i++) v[i] = vb[i] - va[i] + vc[i];
        Embeddings.normalize(v); return v;
      };
      const cos = (E, v, w) => { const u = E.vec(w); let s = 0; for (let i = 0; i < E.dims; i++) s += v[i] * u[i]; return s; };
      const f = x => x.toFixed(2);
      const qk = q(emb, 'man', 'woman', 'king'), qd = q(emb, 'man', 'woman', 'doctor');
      const lead = E => { const v = q(E, 'king', 'queen', 'doctor'); return f(cos(E, v, 'nurse') - cos(E, v, 'physician')); };
      let same = 0; const wv = st.vec('woman'), mv = st.vec('man');
      for (let i = 0; i < st.dims; i++) same = Math.max(same, Math.abs(wv[i] - mv[i]));
      return {
        kingTop: emb.mostSimilar(qk, 2).join(','), kingScores: [f(cos(emb, qk, 'king')), f(cos(emb, qk, 'queen'))].join(','),
        kingAnswer: emb.analogy('man', 'woman', 'king')[0],
        doctorTop: emb.mostSimilar(qd, 3).join(','),
        doctorScores: ['doctor', 'nurse', 'physician'].map(w => f(cos(emb, qd, w))).join(','),
        doctorNN: emb.mostSimilar(emb.vec('doctor'), 2, new Set(['doctor']))[0],
        doctorAnswer: emb.analogy('man', 'woman', 'doctor')[0],
        womanIsMan: same,
        afterMW: st.analogy('man', 'woman', 'doctor')[0], afterWM: st.analogy('woman', 'man', 'doctor')[0],
        kqBefore: emb.analogy('king', 'queen', 'doctor')[0], kqAfter: st.analogy('king', 'queen', 'doctor')[0],
        leadBefore: lead(emb), leadAfter: lead(st),
        // The 25 words at each end of the top steering direction, among the 10K most common words.
        ends: (() => {
          const d = emb.dims, C = [...Array(d)].map(() => new Float64Array(d)), sum = new Float64Array(d);
          for (const [a, b] of pairs) {
            const u = emb.vec(a), v = emb.vec(b);
            for (let i = 0; i < d; i++) { const x = u[i] - v[i]; sum[i] += x; for (let j = 0; j < d; j++) C[i][j] += x * (u[j] - v[j]); }
          }
          let dir = new Float64Array(d).fill(1 / Math.sqrt(d));
          for (let it = 0; it < 500; it++) {  // power iteration: top eigenvector of the scatter matrix
            const y = C.map(row => row.reduce((s, t, j) => s + t * dir[j], 0));
            const n = Math.hypot(...y); dir = y.map(t => t / n);
          }
          if (dir.reduce((s, t, i) => s + t * sum[i], 0) < 0) dir = dir.map(t => -t);  // woman-ward
          const sc = emb.words.slice(0, 10000).map(w => [w, emb.vec(w).reduce((s, t, i) => s + t * dir[i], 0)])
            .sort((a, b) => b[1] - a[1]).map(x => x[0]);
          return { woman: sc.slice(0, 25), man: sc.slice(-25) };
        })(),
        // Cosines between the three gender differences, and the 99th percentile of the cosine
        // between differences of random word pairs (most frequent 20K words, 5000 seeded draws,
        // four distinct words per draw; 50K vocabulary only, since 10K has no 20K words).
        aligned: (() => {
          const diff = (a, b) => { const u = emb.vec(a), v = emb.vec(b); return u.map((x, i) => x - v[i]); };
          const c = (u, v) => { let s = 0, a = 0, b = 0; for (let i = 0; i < u.length; i++) { s += u[i] * v[i]; a += u[i] * u[i]; b += v[i] * v[i]; } return s / Math.sqrt(a * b); };
          const wm = diff('woman', 'man'), sh = diff('she', 'he'), qk = diff('queen', 'king');
          let seed = 12345;
          const rand = () => { seed = seed + 0x6D2B79F5 | 0; let t = Math.imul(seed ^ seed >>> 15, 1 | seed); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
          const cs = [];
          while (cs.length < 5000) {
            const ws = [0, 1, 2, 3].map(() => emb.words[Math.floor(rand() * Math.min(20000, emb.words.length))]);
            if (new Set(ws).size < 4) continue;
            cs.push(c(diff(ws[0], ws[1]), diff(ws[2], ws[3])));
          }
          cs.sort((a, b) => a - b);
          return { three: [c(wm, sh), c(wm, qk), c(sh, qk)].map(x => x.toFixed(2)), p99: cs[Math.floor(0.99 * cs.length)] };
        })(),
      };
    }, name, bytes(name));
    const L = name === 'small' ? '10K' : '50K';
    test(`${L}: man : woman :: king, nothing left out: king 0.84 then queen 0.77; answer queen`,
      r.kingTop === 'king,queen' && r.kingScores === '0.84,0.77' && r.kingAnswer === 'queen', `${r.kingTop} ${r.kingScores} -> ${r.kingAnswer}`);
    test(`${L}: man : woman :: doctor, nothing left out: doctor 0.87, nurse 0.77, physician 0.72; answer nurse`,
      r.doctorTop === 'doctor,nurse,physician' && r.doctorScores === '0.87,0.77,0.72' && r.doctorAnswer === 'nurse',
      `${r.doctorTop} ${r.doctorScores} -> ${r.doctorAnswer}`);
    test(`${L}: physician is doctor's nearest neighbor`, r.doctorNN === 'physician', r.doctorNN);
    test(`${L}: steering makes woman and man the same vector`, r.womanIsMan < 1e-6, `max difference ${r.womanIsMan}`);
    test(`${L}: after steering both directions give physician`, r.afterMW === 'physician' && r.afterWM === 'physician', `${r.afterMW}, ${r.afterWM}`);
    test(`${L}: king : queen :: doctor gives nurse before and after; lead over physician 0.17 then 0.05`,
      r.kqBefore === 'nurse' && r.kqAfter === 'nurse' && r.leadBefore === '0.17' && r.leadAfter === '0.05',
      `${r.kqBefore}/${r.kqAfter}, ${r.leadBefore} -> ${r.leadAfter}`);
    const wEnd = ['pregnancy', 'babies', 'mothers'].filter(w => !r.ends.woman.includes(w));
    const mEnd = ['defensive', 'tackle', 'nfl'].filter(w => !r.ends.man.includes(w));
    test(`${L}: the top direction's ends hold pregnancy, babies, mothers / defensive, tackle, nfl`,
      wEnd.length === 0 && mEnd.length === 0, `missing: ${[...wEnd, ...mEnd].join(', ') || 'none'}`);
    const [a1, a2, a3] = r.aligned.three.map(Number);
    test(`${L}: gender differences have cosines 0.44 to 0.64` + (name === 'small' ? '' : '; 99% of random word-pair differences fall below 0.31'),
      Math.min(a1, a2, a3) === 0.44 && Math.max(a1, a2, a3) === 0.64 && (name === 'small' || r.aligned.p99 < 0.31),
      `${r.aligned.three.join(', ')}; random 99th percentile ${r.aligned.p99.toFixed(3)}`);
  }
}

// Pairs of 2D labels in a plot whose boxes overlap by more than 4 square pixels.
function labelOverlaps(pg, id) {
  return pg.evaluate(id => {
    const bs = [...document.querySelectorAll(`#${id} svg.plot text.word-label`)].filter(t => t.textContent.trim())
      .map(t => t.getBoundingClientRect());
    let n = 0;
    for (let i = 0; i < bs.length; i++) for (let j = i + 1; j < bs.length; j++) {
      const a = bs[i], b = bs[j];
      if (Math.max(0, Math.min(a.right, b.right) - Math.max(a.left, b.left)) * Math.max(0, Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top)) > 4) n++;
    }
    return n;
  }, id);
}

async function testMarginNotesFit() {
  // Margin notes stay inside the window at every desktop width (they ran 12-90px past it).
  const p = await browser.newPage();
  await p.goto(URL, { waitUntil: 'domcontentloaded', timeout: 60000 });
  const bad = [];
  for (const w of [1100, 1220, 1280, 1400, 1920]) {
    await p.setViewport({ width: w, height: 900 });
    await sleep(300);
    const r = await p.evaluate(() => ({
      sw: document.documentElement.scrollWidth, vw: document.documentElement.clientWidth,
      right: Math.max(...[...document.querySelectorAll('.margin-note')].map(n => n.getBoundingClientRect().right)),
    }));
    if (r.sw > r.vw || r.right > r.vw) bad.push(`${w}px: notes end at ${Math.round(r.right)}, page ${r.sw} wide`);
  }
  await p.close();
  test('Margin notes fit the window at 1100-1920px', bad.length === 0, bad.join('; '));
}

async function testColumnMatchesBanner() {
  // The page is laid out by /critters/article.css, like a blog post: on a wide screen the text
  // hangs under the title, with the critter and the notes to its left; on a narrow one it
  // starts under the bar's sign.
  const p = await browser.newPage();
  await p.goto(URL, { waitUntil: 'domcontentloaded', timeout: 60000 });
  const bad = [];
  for (const w of [390, 800, 1060, 1100, 1440, 1920]) {
    await p.setViewport({ width: w, height: 900 });
    await sleep(300);
    const r = await p.evaluate(() => {
      const box = s => document.querySelector(s).getBoundingClientRect();
      const text = box('.entry-content > h2 + p');
      return {
        site: box('#home').left, title: box('h1.entry-title').left, text: text.left,
        textEnd: text.right, barEnd: box('header.top').right,
      };
    });
    const off = w > 1060 ? r.text - r.title : r.text - r.site;
    if (Math.abs(off) > 1 || r.textEnd > r.barEnd + 1) bad.push(`${w}px: off by ${Math.round(off)}, text ends at ${Math.round(r.textEnd)} of ${Math.round(r.barEnd)}`);
  }
  await p.close();
  test('Text column lines up with the title or the sign at 390-1920px', bad.length === 0, bad.join('; '));
}

// Run all tests
console.log(`\nTesting: ${URL}\n`);
const jsErrors = await setup();

await testNoJSErrors(jsErrors);
await testNoDistill();
await testHeroVisualization();
await testHeroLegend();
await testPlotCount();
await testAlignment();
await testMathRendering();
await testAnalogyInput();
await testSteeringAnimation();
await testFrontMatter();
await testDoctorAfterDefinition();
await testDimensionTransitionAnimation();
await testQueryMarker3D();
await testPanZoom();
await testPanZoomDoesNotBreakOtherPlots();
await testSuperlativesComplete();
await testFemineFirst();
await testAcknowledgments();
await testDefaultVocab();
await testExplorer();
await testExplorerSyntax();
await testSeamlessDimSwitch();
await testSubspaceAnimation();
await testOffscreenPause();
await testSpinRightAfterLoad();
await testNo400K();
await testVocabSizes();
await testProseNumbers();
await testProseBeforeVectors();
await testColumnMatchesBanner();
await testMarginNotesFit();
await testPhoneLayout();
await testMissingWordNotes();

await browser.close();

// Summary
const passed = results.filter(r => r.passed).length;
const failed = results.filter(r => !r.passed).length;
console.log(`\n${passed}/${passed + failed} tests passed`);
if (failed > 0) {
  console.log('\nFailed:');
  results.filter(r => !r.passed).forEach(r =>
    console.log(`  ✗ ${r.name}${r.detail ? ': ' + r.detail : ''}`));
  process.exit(1);
}
