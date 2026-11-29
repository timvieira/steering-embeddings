/**
 * Embedding visualizations using D3 for all rendering (1D, 2D, projected 3D).
 * Three.js is only used for the hero visualization.
 */
import { mds, sortedSVD } from './embeddings.js';

const COLORS = {
  point: '#4a6a8a',
  arrow: 'rgba(74, 106, 138, 0.45)',
  highlight: '#5e8c61',
  crossGroup: 'rgba(94, 140, 97, 0.25)',
  eigenActive: '#4a6a8a',
  eigenInactive: '#e0e0e0',
  direction: '#9e4a4a',
};

/**
 * Project 3D coordinates to 2D via rotation matrix.
 * angle: rotation around Y axis (radians)
 * tilt: rotation around X axis (radians)
 */
function project3Dto2D(coords3D, angle = 0, tilt = 0.4) {
  const cosA = Math.cos(angle), sinA = Math.sin(angle);
  const cosT = Math.cos(tilt), sinT = Math.sin(tilt);
  return coords3D.map(([x, y, z]) => {
    // Rotate around Y axis
    const x1 = x * cosA + z * sinA;
    const z1 = -x * sinA + z * cosA;
    // Rotate around X axis (tilt)
    const y1 = y * cosT - z1 * sinT;
    return [x1, y1];
  });
}

// ── One view for 1D, 2D and 3D ─────────────────────────────────────────
// A plot's state is { w1, w2, w3, angle, tilt, k, H }: points are drawn at
// project(k * (w1*P1 + w2*P2 + w3*P3), angle, tilt) on a canvas H pixels tall, where P1, P2, P3
// are the 1D, 2D and 3D layouts as 3-vectors (zero-padded) in one unit. Classical MDS nests:
// the 1D layout is the 2D layout's x, and the 2D layout is the 3D layout's first two
// coordinates. So every view is a setting of these numbers, and switching dimension animates
// them: 1D -> 2D lets y in and turns the labels upright, 2D -> 3D adds depth, tilts, zooms out
// to fit the spinning cloud and ramps up the spin, and the reverse turns back the short way
// and flattens. Every switch ends exactly on the target layout.
const SPIN_TILT = 0.4;     // tilt while spinning (radians)
const SPIN_SPEED = 0.005;  // radians per 1/60 s
const SWITCH_MS = 900;     // duration of a dimension switch (up to 1.5x for a big turn back)
// Easing for every animated move: smoothstep, whose peak speed is 1.5x the average (d3's
// cubic in-out peaks at 3x, which makes long moves skip visibly from frame to frame).
const smooth = u => u * u * (3 - 2 * u);

// ── Animating an edit ──────────────────────────────────────────────────
// A plot rebuilt from an edit (the edit box under a plot, the explorer) gets the replaced
// plot's snapshot() as config.prev: the words' drawn positions, its view, and its MDS axes.
// It opens in the same dimension (and 3D turn), and each word slides from where it was drawn
// to its new place over MORPH_MS; words new to the plot fade in, removed ones go at once.
const MORPH_MS = 600;

// Each MDS axis is an eigenvector, whose sign is arbitrary. Flip the axes whose sign
// disagrees with the replaced plot's (summed over the words both plots show), so an edit
// doesn't mirror the plot. keys[i] names row i of mdsData's coordinates (rows past keys,
// e.g. SteeringViz's original positions, are flipped along). The decision is made on the 3D
// layout and applied to all three, which keeps them nested (see DimView).
function alignAxes(mdsData, keys, prev) {
  if (!prev || !prev.raw) return;
  const C3 = mdsData.coords[3];
  for (let k = 0; k < 3; k++) {
    let s = 0;
    keys.forEach((key, i) => {
      const o = prev.raw.get(key);
      if (o && C3[i]) s += (o[k] ?? 0) * (C3[i][k] ?? 0);
    });
    if (s < 0) for (const dim of [1, 2, 3]) if (k < dim) for (const c of mdsData.coords[dim]) c[k] = -c[k];
  }
}

// Run viz's move from viz._prev to its own layout: viz._morph.e goes 0 -> 1 (eased) while
// viz._draw blends positions by it. Called from render(), so a second render restarts it.
function startMorph(viz) {
  if (viz._morphTimer) viz._morphTimer.stop();
  viz._morph = null;
  if (!viz._prev) return;
  if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) { viz._prev = null; return; }
  const M = viz._morph = { from: viz._prev, e: 0 };
  viz._view.redraw();
  viz._morphTimer = d3.timer((elapsed) => {
    const u = Math.min(1, elapsed / MORPH_MS);
    M.e = smooth(u);
    if (u >= 1) {
      viz._morphTimer.stop();
      viz._morph = null; viz._prev = null;
      viz._clearMorphStyles();
    }
    if (!viz._view.running) viz._view.redraw();  // a spinning plot redraws on its own
  });
}

// ── Lassos ─────────────────────────────────────────────────────────────
// A lasso ("# label" block in a plot's definition) is a rounded outline around a group of
// words: the convex hull of the words as drawn, grown by LASSO_PAD px. It is recomputed every
// frame from where the words are drawn, so it follows every view and animation: in 1D the
// hull of points on a line is a rounded band, in 3D it turns with the cloud. Being convex, it
// also takes in any word that sits inside the group's outline.
const LASSO_PAD = 12;
const LASSO_COLORS = ['#5e8c61', '#8a6d94', '#4a6a8a', '#b05c5c', '#6a9e9e', '#8b7355'];

// Room (px) a plot leaves on each side of its points when it has lassos: the outline's
// padding plus a line for the label above it.
const lassoMargin = lassos => lassos.length ? LASSO_PAD + 18 : 0;

// Path of the convex hull of pts grown by R: each hull edge moved out by R, with arcs of
// radius R around the corners (one point: a circle; two: a capsule).
function lassoPath(pts, R) {
  const uniq = [];
  for (const p of pts) if (!uniq.some(q => Math.abs(q[0] - p[0]) < 0.5 && Math.abs(q[1] - p[1]) < 0.5)) uniq.push(p);
  let h = uniq.length >= 3 ? (d3.polygonHull(uniq) || uniq) : uniq;
  if (h.length === 1) {
    const [x, y] = h[0];
    return `M${x - R},${y}a${R},${R} 0 1,0 ${2 * R},0a${R},${R} 0 1,0 ${-2 * R},0Z`;
  }
  // Orientation on screen (y down): area > 0 is clockwise, outward normal (dy, -dx).
  let area = 0;
  for (let i = 0; i < h.length; i++) { const a = h[i], b = h[(i + 1) % h.length]; area += a[0] * b[1] - b[0] * a[1]; }
  const s = area >= 0 ? 1 : -1, sweep = area >= 0 ? 1 : 0;
  let d = '', first = null;
  for (let i = 0; i < h.length; i++) {
    const a = h[i], b = h[(i + 1) % h.length];
    const dx = b[0] - a[0], dy = b[1] - a[1], L = Math.hypot(dx, dy);
    const nx = s * dy / L * R, ny = -s * dx / L * R;
    const p0 = `${a[0] + nx},${a[1] + ny}`;
    d += (first === null ? `M${p0}` : `A${R},${R} 0 0,${sweep} ${p0}`) + `L${b[0] + nx},${b[1] + ny}`;
    if (first === null) first = p0;
  }
  return d + `A${R},${R} 0 0,${sweep} ${first}Z`;
}

// Lassos go in their own layer under everything else in the plot: a faint fill, a thin edge,
// and the label in the lasso's color. Returns the selection of lasso groups.
function buildLassos(g, lassos) {
  const sel = g.append('g').attr('class', 'lassos').style('pointer-events', 'none')
    .selectAll('g.lasso').data(lassos).enter().append('g').attr('class', 'lasso');
  const color = (d, k) => LASSO_COLORS[k % LASSO_COLORS.length];
  sel.append('path')
    .attr('fill', color).attr('fill-opacity', 0.1)
    .attr('stroke', color).attr('stroke-opacity', 0.4).attr('stroke-width', 1);
  sel.append('text')
    .attr('text-anchor', 'middle').attr('font-size', '12px').attr('font-style', 'italic')
    .attr('fill', color).text(d => d.label);
  return sel;
}

// Draw the lassos around the drawn points (x[i], y[i]). The label sits above the lasso in
// 2D and 3D and moves to the left end of the band in 1D (blended by w1), kept on the canvas;
// in 1D, where bands overlap, a label that would cover an earlier one moves down a line.
// M: an edit in progress (see MORPH_MS); lassos new to the plot fade in.
function drawLassos(sel, x, y, w1, M) {
  if (!sel) return;
  const rows = [];  // 1D label spans placed so far: { row, x0, x1 }
  sel.each(function(d) {
    const pts = d.members.map(i => [x[i], y[i]]);
    const g = d3.select(this);
    g.select('path').attr('d', lassoPath(pts, LASSO_PAD));
    const xs = pts.map(p => p[0]), ys = pts.map(p => p[1]);
    const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
    const t = g.select('text'), half = (t.node().getComputedTextLength() || 0) / 2;
    const top = [(x0 + x1) / 2, y0 - LASSO_PAD - 5];
    const left = [Math.max(half - 8, x0 - LASSO_PAD - 4 - half), (y0 + y1) / 2 + 4];
    let row = 0;
    while (rows.some(r => r.row === row && r.x0 < left[0] + half + 4 && left[0] - half - 4 < r.x1)) row++;
    rows.push({ row, x0: left[0] - half, x1: left[0] + half });
    left[1] += 14 * row;
    t.attr('x', top[0] + (left[0] - top[0]) * w1).attr('y', top[1] + (left[1] - top[1]) * w1);
    g.style('opacity', M && !(M.from.lassos && M.from.lassos.has(d.label)) ? M.e : null);
  });
}

// The replaced plot's height, blended toward the new one's while morphing.
function morphHeight(M, H) {
  return M && M.from.H ? Math.round(M.from.H + (H - M.from.H) * M.e) : H;
}

function viewProject(L, st) {
  const { w1, w2, w3, k } = st;
  return project3Dto2D(L.P3.map((p3, i) => {
    const p1 = L.P1[i], p2 = L.P2[i];
    return [0, 1, 2].map(j => k * (w1 * p1[j] + w2 * p2[j] + w3 * p3[j]));
  }), st.angle, st.tilt);
}

// The state that shows `dims`, for canvas geometry g = { H1, H2, k3 }.
function viewTarget(dims, g) {
  if (dims === 1) return { w1: 1, w2: 0, w3: 0, tilt: 0, k: 1, H: g.H1 };
  if (dims === 2) return { w1: 0, w2: 1, w3: 0, tilt: 0, k: 1, H: g.H2 };
  return { w1: 0, w2: 0, w3: 1, tilt: SPIN_TILT, k: g.k3, H: g.H2 };
}

// Zoom factor (at most 1) that keeps a cloud spinning about the vertical axis at SPIN_TILT
// within half-widths hx, hy of the origin, with 8% room for labels.
function spinFitZoom(P3, hx, hy) {
  let rh = 0, rv = 0;
  for (const [x, y, z] of P3) {
    const r = Math.hypot(x, z);
    rh = Math.max(rh, r);
    rv = Math.max(rv, Math.abs(y) * Math.cos(SPIN_TILT) + r * Math.sin(SPIN_TILT));
  }
  return Math.min(1, hx / (1.08 * rh || 1), hy / (1.08 * rv || 1));
}

// Arrowhead for a line from (x1, y1) to (x2, y2) with stroke width sw: the triangle the SVG
// marker used to draw (6*sw long and wide, tip 1.2*sw past the end), drawn as a path so it
// moves with its line in every browser. It shrinks on lines shorter than twice its length
// (so a short arrow isn't all head, and the head can't flip around as a spinning arrow
// passes through zero length) and is omitted under 1px.
function arrowHeadPath(x1, y1, x2, y2, sw) {
  const dx = x2 - x1, dy = y2 - y1, len = Math.hypot(dx, dy);
  if (len < 1) return '';
  const ux = dx / len, uy = dy / len;
  const f = Math.min(1, len / (12 * sw));
  const hl = 6 * sw * f, hw = 3 * sw * f;
  const tx = x2 + ux * 1.2 * sw * f, ty = y2 + uy * 1.2 * sw * f;
  const bx = tx - ux * hl, by = ty - uy * hl;
  return `M${tx},${ty}L${bx - uy * hw},${by + ux * hw}L${bx + uy * hw},${by - ux * hw}Z`;
}

// Pan + zoom for 1D/2D plots (3D uses drag-to-orbit instead). On a touch screen one finger
// scrolls the page as it would anywhere else; two fingers pan and pinch the plot.
function attachPanZoom(svg) {
  const zoomG = svg.select('g.zoom-container');
  const zoom = d3.zoom()
    .scaleExtent([0.5, 5])
    .filter((event) => {
      if (event.type === 'wheel') return true;
      if (event.type.startsWith('touch')) return event.touches.length >= 2;
      if (event.type === 'mousedown' || event.type === 'pointerdown') {
        const tag = event.target.tagName;
        return tag !== 'circle' && tag !== 'text';
      }
      return true;
    })
    .on('zoom', (event) => { zoomG.attr('transform', event.transform); });
  svg.call(zoom);
  // The browser scrolls the page for one finger; it doesn't pinch-zoom the page over the
  // plot, so a two-finger pinch reaches d3.zoom.
  svg.style('touch-action', 'pan-x pan-y');
}

// In 3D, drag orbits and the wheel scrolls the page: remove pan/zoom and ease out any pan.
function detachPanZoom(svg) {
  svg.on('.zoom', null);
  svg.style('touch-action', null);
  const zoomG = svg.select('g.zoom-container');
  if (zoomG.attr('transform')) {
    zoomG.transition().duration(SWITCH_MS).ease(smooth).attr('transform', 'translate(0,0) scale(1)');
  }
  if (svg.node()) svg.node().__zoom = d3.zoomIdentity;
}

// Animation state for one plot: dimension switches, the 3D spin, and drag-to-orbit.
// draw(state) redraws the plot for a state.
class DimView {
  constructor(draw) {
    this.draw = draw;
    this.state = null;
    this.spinning = false;    // showing 3D, or on the way there
    this._anim = null;
    this._raf = null;
    this._dragging = false;
    this._autoRotate = true;
    this._resume = null;
    this._visible = true;
    this._gain = 1;           // spin speed, as a fraction of SPIN_SPEED
    this.svgNode = null;
  }

  // Drag-to-orbit on this svg (in 3D): horizontal drag turns, vertical drag tilts. The spin
  // pauses while the plot is off screen (switches still finish), so plots left spinning
  // don't take frames from the one being watched.
  attach(svgNode) {
    if (!svgNode || this.svgNode === svgNode) return;
    this.svgNode = svgNode;
    if (this._io) this._io.disconnect();  // the plot was rebuilt: stop watching the old svg
    // Entries arrive oldest first, several at once when the page is busy: the last is current.
    this._io = new IntersectionObserver((es) => {
      this._visible = es[es.length - 1].isIntersecting;
      if (this._visible && this.spinning) this._run();
    }, { rootMargin: '100px' });
    this._io.observe(svgNode);
    let x0 = 0, y0 = 0, a0 = 0, t0 = 0;
    svgNode.addEventListener('pointerdown', (e) => {
      if (!this.spinning || this._anim) return;
      if (e.target.tagName === 'circle' || e.target.tagName === 'text') return;
      this._dragging = true; this._autoRotate = false; clearTimeout(this._resume);
      x0 = e.clientX; y0 = e.clientY; a0 = this.state.angle; t0 = this.state.tilt;
      svgNode.style.cursor = 'grabbing';
      svgNode.setPointerCapture(e.pointerId);
    });
    svgNode.addEventListener('pointermove', (e) => {
      if (!this._dragging) return;
      this.state.angle = a0 + (e.clientX - x0) * 0.01;
      this.state.tilt = Math.max(-Math.PI / 2, Math.min(Math.PI / 2, t0 + (e.clientY - y0) * 0.01));
    });
    // pointercancel: the browser took the gesture over (e.g. to scroll the page). Without
    // it the plot would think the drag never ended and stop turning.
    const end = () => {
      if (!this._dragging) return;
      this._dragging = false; svgNode.style.cursor = 'grab';
      this._resume = setTimeout(() => { this._autoRotate = true; }, 3000);
    };
    svgNode.addEventListener('pointerup', end);
    svgNode.addEventListener('pointercancel', end);
    this._touch3D(this.spinning);
  }

  // Touch in 3D: a horizontal drag turns the plot; a vertical swipe still scrolls the page.
  _touch3D(on) { if (this.svgNode) this.svgNode.style.touchAction = on ? 'pan-y pinch-zoom' : ''; }

  // Show `dims` now, without animating.
  set(dims, g) {
    this.stop();
    this.state = { angle: 0, ...viewTarget(dims, g) };
    this.spinning = dims === 3; this._autoRotate = true; this._gain = 1; this._touch3D(this.spinning);
    this.draw(this.state);
    if (this.spinning) this._run();
  }

  // Animate to `dims`; onDone runs once the plot is exactly there (not if interrupted).
  go(dims, g, onDone) {
    const to = viewTarget(dims, g);
    let dur = SWITCH_MS, v0 = 0;
    if (dims !== 3) {
      // Turn back to a whole turn, so 1D/2D are seen face-on: the one nearest to where the
      // plot's current turning carries it, starting at that turning speed (so a spinning plot
      // doesn't stop dead first). A bigger turn takes longer, up to 1.5x, so it doesn't whip
      // around. The starting speed is capped at 4 rad/s: a faster drag-flick would overshoot.
      const a = this.state.angle;
      v0 = Math.max(-0.004, Math.min(0.004, this._omega || 0));  // rad/ms
      to.angle = 2 * Math.PI * Math.round((a + v0 * SWITCH_MS / 3) / (2 * Math.PI));
      dur = SWITCH_MS * (1 + 0.5 * Math.min(1, Math.abs(to.angle - a) / Math.PI));
    }
    this.spinning = dims === 3; this._dragging = false; this._autoRotate = true;
    clearTimeout(this._resume); this._touch3D(this.spinning);
    this._anim = { from: { ...this.state }, to, dur, v0, t0: null, onDone: () => {
      if (dims !== 3) this.state.angle = 0;
      if (onDone) onDone();
    } };
    this._run();
  }

  // Redraw the current state (e.g. after label widths change).
  redraw() { if (this.state) this.draw(this.state); }

  // Stop for good (the plot was rebuilt or removed): no more frames, timers or observers.
  destroy() {
    this.stop();
    clearTimeout(this._resume);
    if (this._io) this._io.disconnect();
    this._io = null;
  }

  // Whether a frame is scheduled (spinning or switching): it will redraw on its own.
  get running() { return this._raf !== null; }

  stop() {
    if (this._raf) cancelAnimationFrame(this._raf);
    this._raf = null; this._anim = null; this._tPrev = undefined; this._aPrev = undefined; this._omega = 0;
  }

  _run() {
    if (this._raf) return;
    const step = (now) => {
      this._raf = null;
      // Spin by elapsed time, not per frame, so uneven frames don't change its speed
      // (capped, so a stalled or background tab doesn't jump).
      const dt = this._tPrev === undefined ? 0 : now - this._tPrev;
      const frames = dt === 0 ? 1 : Math.min(3, dt / (1000 / 60));
      this._tPrev = now;
      const st = this.state, an = this._anim, a0 = this._aPrev;
      let finished = false;
      if (an) {
        // Smoothstep, plus the starting turn speed v0 fading out (cubic Hermite, end speed 0).
        if (an.t0 === null) an.t0 = now;
        const u = Math.min(1, (now - an.t0) / an.dur), e = smooth(u);
        for (const key of Object.keys(an.to)) st[key] = an.from[key] + (an.to[key] - an.from[key]) * e;
        if (an.v0) st.angle += an.v0 * an.dur * u * (1 - u) * (1 - u);
        finished = u >= 1;
      }
      // After a drag the spin eases back in over about a second instead of starting at full speed.
      const turning = this._autoRotate && !this._dragging;
      this._gain = !turning ? 0 : this._gain + (1 - this._gain) * (1 - Math.exp(-dt / 400));
      if (this.spinning && turning) st.angle += SPIN_SPEED * st.w3 * frames * this._gain;
      // How fast the plot is turning (rad/ms), drags included, for the next switch to start from.
      this._omega = dt > 0 && a0 !== undefined ? (st.angle - a0) / dt : 0;
      this._aPrev = st.angle;
      this.draw(st);
      if (finished && this._anim === an) {
        this._anim = null;
        an.onDone();
      }
      if (!this._raf && ((this.spinning && this._visible) || this._anim)) this._raf = requestAnimationFrame(step);
      else if (!this._raf) { this._tPrev = undefined; this._aPrev = undefined; this._omega = 0; }
    };
    this._raf = requestAnimationFrame(step);
  }
}

/**
 * Compute MDS for a set of words at dimensions 1, 2, and 3.
 * Returns { coords1, coords2, coords3, eigenvalues, varianceExplained }
 */
function computeAllMDS(emb, words, fitCount = words.length) {
  const fit = words.slice(0, fitCount);
  const { matrix, n } = emb.distanceMatrix(fit);
  const r1 = mds(matrix, n, 1);
  const r2 = mds(matrix, n, 2);
  const r3 = mds(matrix, n, 3);
  if (fitCount < words.length) {
    // Fit on the first fitCount points only, then place the rest on the same axes. Classical
    // MDS on Euclidean distances is PCA of the centered vectors, so point y sits at
    // (y - mean) . v_k with v_k = sum_i (x_i - mean) X_ik / lambda_k (lambda_k = sum_i X_ik^2).
    const d = emb.dims, X = fit.map(w => emb.vec(w));
    const mean = new Float64Array(d);
    for (const x of X) for (let j = 0; j < d; j++) mean[j] += x[j] / n;
    const dots = y => X.map(x => { let s = 0; for (let j = 0; j < d; j++) s += (y[j] - mean[j]) * (x[j] - mean[j]); return s; });
    for (const r of [r1, r2, r3]) {
      const K = r.coords[0].length;
      const lam = [...Array(K).keys()].map(k => r.coords.reduce((s, c) => s + c[k] * c[k], 0));
      const flat = lam.map((l, k) => k + 1).filter(k => !(lam[k - 1] > 1e-12 * lam[0]));
      if (flat.length && words.length > fitCount)
        console.warn(`computeAllMDS: the ${n} fitted points have no spread along axis ${flat.join(', ')}; ` +
          `the other ${words.length - fitCount} points are put at 0 there`);
      for (const w of words.slice(fitCount)) {
        const g = dots(emb.vec(w));
        // An axis with no spread among the fitted points (lambda ~ 0) has no direction: put the point at 0 there.
        r.coords.push(lam.map((l, k) => l > 1e-12 * lam[0] ? r.coords.slice(0, n).reduce((s, c, i) => s + c[k] * g[i], 0) / l : 0));
      }
    }
  }
  // All eigenvalues from the full SVD (r3 has all of them)
  const allEig = r3.eigenvalues;
  const eigSum = allEig.reduce((a, b) => a + Math.max(0, b), 0);
  // Variance explained: sum of top-k eigenvalues / sum of all eigenvalues
  // This matches the Python: S[:dimensions].sum() / S.sum()
  function varianceForDims(k) {
    if (eigSum <= 0) return 100;
    let topK = 0;
    for (let i = 0; i < k && i < allEig.length; i++) topK += Math.max(0, allEig[i]);
    return topK / eigSum * 100;
  }
  return {
    coords: { 1: r1.coords, 2: r2.coords, 3: r3.coords },
    eigenvalues: allEig,
    variance: { 1: varianceForDims(1), 2: varianceForDims(2), 3: varianceForDims(3) },
  };
}


/** Get responsive width from a container element, with fallback. */
function getResponsiveWidth(container, fallback = 620) {
  const el = typeof container === 'string' ? document.getElementById(container) : container;
  if (!el) return fallback;
  const w = el.clientWidth || el.getBoundingClientRect().width;
  return w > 100 ? Math.min(w, 900) : fallback;
}

/**
 * MDS Eigenvalue selector widget (SVG in the margin).
 */
function createEigenSelector(container, eigenvalues, activeDims, onChange) {
  const topEig = eigenvalues.slice(0, 3);
  const maxVal = Math.max(...topEig.map(v => Math.max(0, v)));
  const barH = 30, barW = 14, gap = 4, labelH = 16;
  const svgW = topEig.length * (barW + gap) - gap;
  const svgH = barH + labelH;

  const row = d3.select(container).append('div')
    .style('display', 'inline-flex')
    .style('align-items', 'flex-end')
    .style('gap', '4px')
    .style('user-select', 'none')
    .style('padding', '3px 6px')
    .style('border-radius', '3px');

  const svg = row.append('svg')
    .attr('width', svgW).attr('height', svgH)
    .style('cursor', 'pointer');

  svg.append('title').text('Click to switch dimensions');

  // Each column is a clickable group containing the bar, a hit area, and a label
  const groups = svg.selectAll('g.eigen-col')
    .data(topEig)
    .enter().append('g')
    .attr('class', 'eigen-col')
    .attr('transform', (d, i) => `translate(${i * (barW + gap)}, 0)`)
    .style('cursor', 'pointer');

  // Invisible hit area covering the full column height
  groups.append('rect')
    .attr('class', 'hit-area')
    .attr('x', 0).attr('y', 0)
    .attr('width', barW).attr('height', svgH)
    .attr('fill', 'transparent');

  // Visible bar at its true height, proportional to the eigenvalue (the hit area above keeps
  // even a very short bar clickable)
  const barHeight = d => maxVal > 0 ? Math.max(0, d) / maxVal * barH : 0;
  const bars = groups.append('rect')
    .attr('class', 'bar')
    .attr('x', 0)
    .attr('y', d => barH - barHeight(d))
    .attr('width', barW)
    .attr('height', barHeight)
    .attr('fill', (d, i) => i < activeDims ? '#aac4de' : '#e8e8e8')
    .attr('rx', 2);

  // Dimension label below bar
  groups.append('text')
    .attr('class', 'label')
    .attr('x', barW / 2)
    .attr('y', barH + 12)
    .attr('text-anchor', 'middle')
    .attr('font-size', '11px')
    .attr('fill', '#aaa')
    .text((d, i) => `${i + 1}d`);

  // Click handler on the whole group
  groups.on('click', function() {
    const newDims = groups.nodes().indexOf(this) + 1;  // by position: two eigenvalues can be equal
    bars.attr('fill', (d, i) => i < newDims ? '#aac4de' : '#e8e8e8');
    onChange(newDims);
  });

  const varianceText = row.append('span')
    .style('font-size', '11px')
    .style('color', '#aaa')
    .style('margin-left', '3px');

  return {
    update(dims, variance) {
      bars.attr('fill', (d, i) => i < dims ? '#aac4de' : '#e8e8e8');
      if (variance !== undefined) {
        varianceText.text(`${variance.toFixed(1)}%`);
      }
    }
  };
}


/**
 * Main visualization wrapper with MDS dimension switching.
 */
class EmbeddingViz {
  constructor(config) {
    this.emb = config.emb;
    this.words = config.words;
    this.groups = config.groups || [config.words];
    this.plotEl = config.plotEl;
    this.eigenEl = config.eigenEl;
    this.arrows = config.arrows || [];
    this.highlights = config.highlights || [];
    this.crossGroupLines = config.crossGroupLines || [];
    this.hiddenPoints = config.hiddenPoints || new Set();
    this.queryPoints = config.queryPoints || new Set();
    this.labelNotes = config.labelNotes || new Map();  // index -> text shown after the word, in gray
    this.connectGroups = config.connectGroups || false;
    this.lassos = config.lassos || [];  // [{ label, members }]: "# label" blocks (see LASSO_PAD)
    this._prev = config.prev || null;  // the plot this one replaces, after an edit (see MORPH_MS)
    this.dims = this._prev?.dims || config.initialDims || 2;

    // Compute MDS at all dimensions
    this.mdsData = computeAllMDS(this.emb, this.words, config.fitCount ?? this.words.length);
    alignAxes(this.mdsData, this.words.map((w, i) => this._key(i)), this._prev);

    // Build cross-group connections if requested
    if (this.connectGroups && this.groups.length > 1) {
      const wordIdx = new Map(this.words.map((w, i) => [w, i]));
      const n = Math.min(...this.groups.map(g => g.length));
      for (let i = 0; i < n; i++) {
        for (let g = 0; g < this.groups.length - 1; g++) {
          const a = wordIdx.get(this.groups[g][i]);
          const b = wordIdx.get(this.groups[g + 1][i]);
          if (a !== undefined && b !== undefined) {
            this.crossGroupLines.push([a, b]);
          }
        }
      }
    }

    // Build arrows from groups (consecutive words in each group)
    if (this.arrows.length === 0) {
      const wordIdx = new Map(this.words.map((w, i) => [w, i]));
      for (const group of this.groups) {
        for (let i = 0; i < group.length - 1; i++) {
          const a = wordIdx.get(group[i]);
          const b = wordIdx.get(group[i + 1]);
          if (a !== undefined && b !== undefined) {
            this.arrows.push({ from: a, to: b });
          }
        }
      }
    }

    this._view = new DimView(st => this._draw(st));
    this._switchToken = 0;

    // Create eigen selector (clear any previous one)
    if (this.eigenEl) {
      this.eigenEl.innerHTML = '';
      this.eigenSelector = createEigenSelector(
        this.eigenEl,
        this.mdsData.eigenvalues,
        this.dims,
        (newDims) => this._switchDims(newDims)
      );
    }

    this.render();
  }

  _el() {
    return typeof this.plotEl === 'string' ? document.getElementById(this.plotEl) : this.plotEl;
  }

  // Point i's name across an edit: its word, with arrow ends (hidden points) kept apart from
  // a word of the same name.
  _key(i) { return (this.hiddenPoints.has(i) ? '\u0000' : '') + this.words[i]; }

  // What a plot rebuilt from an edit starts from (see MORPH_MS): each point's drawn position
  // and label offset, the view, and the MDS layout.
  snapshot() {
    const D = this._drawn, S = this._sel, st = this._view.state;
    if (!D || !S || !st) return null;
    const pts = new Map(), raw = new Map();
    this.words.forEach((w, i) => {
      pts.set(this._key(i), { x: D.x[i], y: D.y[i], ox: D.ox[i], oy: D.oy[i] });
      raw.set(this._key(i), this.mdsData.coords[3][i]);
    });
    return { dims: this.dims, H: S.H, angle: st.angle, tilt: st.tilt, pts, raw, lassos: new Set(this.lassos.map(l => l.label)) };
  }

  _clearMorphStyles() {
    const S = this._sel;
    if (!S) return;
    for (const s of [S.circles, S.labels, S.qmarks, S.heads]) s.style('fill-opacity', null);
    for (const s of [S.arrows, S.cross]) s.style('stroke-opacity', null);
    S.lassos.style('opacity', null);
  }

  // The 1D, 2D and 3D layouts as 3-vectors in one unit, the 2D layout's radius (see DimView).
  _layouts() {
    const raw2 = this.mdsData.coords[2];
    const c = Math.max(...raw2.map(([x, y]) => Math.hypot(x, y))) || 1;
    return {
      P1: this.mdsData.coords[1].map(([x]) => [x / c, 0, 0]),
      P2: raw2.map(([x, y]) => [x / c, y / c, 0]),
      P3: this.mdsData.coords[3].map(([x, y, z]) => [x / c, y / c, z / c]),
    };
  }

  // Canvas geometry shared by all views: one scale (px pixels per unit on both axes),
  // canvas heights for 1D (H1) and 2D/3D (H2), and the 3D zoom-out k3.
  _geometry(el) {
    const L = this._L;
    const plotW = getResponsiveWidth(el);
    const innerW = plotW - 20;  // 10px side margins
    const pad = 0.08;
    let ax = 0, ay = 0;
    for (const [x, y] of L.P2) { ax = Math.max(ax, Math.abs(x)); ay = Math.max(ay, Math.abs(y)); }
    for (const [x] of L.P1) ax = Math.max(ax, Math.abs(x));
    const ex = (ax || 1) * (1 + pad), ey = (ay || 1) * (1 + pad);
    // 2D canvas fits the data's aspect ratio, within 0.3-0.65 of the width
    const H2 = Math.max(Math.round(plotW * 0.3), Math.min(Math.round(plotW * 0.65), Math.round(innerW * ey / ex)));
    // 1D canvas height; _measureLabels raises it to fit the longest vertical label.
    const H1 = Math.min(160, Math.round(plotW * 0.25));
    const m = lassoMargin(this.lassos);
    const px = Math.min((innerW - 2 * m) / (2 * ex), (H2 - 2 * m) / (2 * ey));
    const k3 = spinFitZoom(L.P3, (innerW - 2 * m) / (2 * px), (H2 - 2 * m) / (2 * px));
    return { plotW, innerW, H1, H1base: H1, H2, px, k3 };
  }

  // Build the SVG once; _draw positions everything for a view state.
  _build() {
    const el = this._el();
    const G = this._geom;
    const n = this.words.length;
    const highlightSet = new Set(this.highlights);
    const hidden = this.hiddenPoints, query = this.queryPoints;
    d3.select(el).selectAll('svg.plot').remove();
    const svg = d3.select(el).append('svg')
      .attr('class', 'plot').attr('width', G.plotW).attr('height', G.H2)
      .style('cursor', 'grab');
    svg.on('mousedown.cursor', () => svg.style('cursor', 'grabbing'));
    svg.on('mouseup.cursor', () => svg.style('cursor', 'grab'));
    const g = svg.append('g').attr('class', 'zoom-container')
      .append('g').attr('class', 'main').attr('transform', 'translate(10,0)');
    const lassoSel = buildLassos(g, this.lassos);

    g.selectAll('line.cross-group')
      .data(this.crossGroupLines.filter(([i, j]) => i < n && j < n)).enter().append('line')
      .attr('class', 'cross-group')
      .attr('stroke', COLORS.crossGroup).attr('stroke-width', 1).attr('stroke-dasharray', '4,3');

    // Each arrow is an opaque line and head in a group that carries the transparency, so the
    // line doesn't show darker where it runs under its head. Plain arrows are COLORS.arrow
    // (COLORS.point at 0.45); thick ones are fainter still.
    const arrowData = this.arrows.filter(a => a.from < n && a.to < n);
    const arrowColor = d => d.color === 'red' ? COLORS.highlight : COLORS.point;
    const arrowG = g.selectAll('g.arrow').data(arrowData).enter().append('g')
      .attr('class', 'arrow')
      .attr('opacity', d => (d.color === 'red' ? 1 : 0.45) * (d.thick ? 0.45 : 1));
    arrowG.append('line').attr('class', 'arrow')
      .attr('stroke-width', d => d.thick ? 2 : 1.5)
      .attr('stroke', arrowColor);
    arrowG.append('path').attr('class', 'arrow-head')
      .attr('fill', arrowColor);

    const pointData = this.words.map((word, i) => ({ i, word }));
    g.selectAll('circle.point').data(pointData).enter().append('circle')
      .attr('class', 'point')
      .attr('r', d => (hidden.has(d.i) || query.has(d.i)) ? 0 : highlightSet.has(d.i) ? 5 : 3.5)
      .attr('fill', d => highlightSet.has(d.i) ? COLORS.highlight : COLORS.point)
      .style('cursor', 'pointer');

    g.selectAll('text.query-marker').data(pointData.filter(d => query.has(d.i))).enter().append('text')
      .attr('class', 'query-marker')
      .attr('text-anchor', 'middle').attr('dominant-baseline', 'central')
      .attr('font-size', '16px').attr('font-weight', 'bold')
      .attr('fill', COLORS.highlight).attr('opacity', 0.8)
      .style('cursor', 'pointer')
      .text('×');

    const special = d => hidden.has(d.i) || query.has(d.i);
    g.selectAll('text.word-label').data(pointData).enter().append('text')
      .attr('class', 'word-label')
      .attr('text-anchor', 'middle')
      .attr('font-size', d => special(d) ? '13px' : '11px')
      .attr('font-style', d => special(d) ? 'italic' : 'normal')
      .attr('fill', d => special(d) ? COLORS.highlight : '#333')
      .attr('opacity', d => special(d) ? 0.7 : 1)
      .text(d => query.has(d.i) ? d.word.replace(/^​/, '') : d.word)
      .filter(d => this.labelNotes.has(d.i)).append('tspan')
      .attr('fill', '#999').attr('font-size', '10px').text(d => ` ${this.labelNotes.get(d.i)}`);

    // 1D labels stand vertically, alternating above and below the line along x.
    this._sel = {
      svg, circles: g.selectAll('circle.point'), qmarks: g.selectAll('text.query-marker'),
      labels: g.selectAll('text.word-label'), arrows: g.selectAll('line.arrow'),
      heads: g.selectAll('path.arrow-head'),
      cross: g.selectAll('line.cross-group'), lassos: lassoSel, H: null,
    };
    // Where _draw last put each point and its 2D label offset (what snapshot() hands on).
    this._drawn = { x: new Array(n), y: new Array(n), ox: new Array(n), oy: new Array(n) };
    this._labelSide = new Array(n);
    pointData.slice().sort((a, b) => this._L.P1[a.i][0] - this._L.P1[b.i][0])
      .forEach((d, k) => { this._labelSide[d.i] = k % 2 === 0 ? -1 : 1; });
    this._measureLabels();
    return svg;
  }

  // Label widths, for placing the vertical 1D labels and the 2D labels (re-measured once
  // web fonts load).
  _measureLabels() {
    const lens = new Array(this.words.length).fill(0);
    d3.select(this._el()).selectAll('svg.plot text.word-label')
      .each(function(d) { lens[d.i] = this.getComputedTextLength(); });
    this._labelLen = lens;
    // In 1D the labels stand vertically, 6px above or below the line: make the canvas tall
    // enough for the longest one, so none is cut off at the edge.
    const G = this._geom;
    const maxLen = Math.max(0, ...lens.filter((l, i) => this.words[i].trim() !== ''));
    G.H1 = Math.max(G.H1base, Math.ceil(2 * (maxLen + 8)));
    // Already resting in 1D (fonts just loaded): take the new height now. A switch to 1D
    // animates to it instead (DimView reads G.H1 when the switch starts).
    const st = this._view.state;
    if (st && st.w1 === 1 && !this._view.running) st.H = G.H1;
    this._placeLabels();
  }

  // Where each label sits in the 2D view, as an offset (dx, dy) of its baseline center from
  // its point. Labels start 8px above their point; a label that would overlap another label,
  // a point, or the canvas edge moves to whichever nearby spot (below, right, left, or a
  // diagonal) overlaps least, a few rounds over all labels. Overlaps that no spot avoids
  // are left as they are. 3D keeps every label above its point (they move as it turns), and
  // switching between 2D and 3D slides the labels between the two.
  _placeLabels() {
    const G = this._geom, P2 = this._L.P2, n = this.words.length, len = this._labelLen;
    const special = i => this.hiddenPoints.has(i) || this.queryPoints.has(i);
    const highlightSet = new Set(this.highlights);
    const px = i => G.innerW / 2 + P2[i][0] * G.px, py = i => G.H2 / 2 - P2[i][1] * G.px;
    const fs = i => special(i) ? 13 : 11;
    // A label's box for offset (dx, dy) from its point: text-anchor middle, baseline at dy.
    const box = (i, [dx, dy]) => ({ x0: px(i) + dx - len[i] / 2, x1: px(i) + dx + len[i] / 2,
      y0: py(i) + dy - 0.72 * fs(i), y1: py(i) + dy + 0.22 * fs(i) });
    const candidates = i => {
      const a = 0.72 * fs(i), h = len[i] / 2;
      return [[0, -8], [0, 8 + a], [h + 7, a / 2 - 1], [-h - 7, a / 2 - 1],
              [h + 4, -5], [-h - 4, -5], [h + 4, 5 + a], [-h - 4, 5 + a]];
    };
    const overlap = (p, q) => Math.max(0, Math.min(p.x1, q.x1) - Math.max(p.x0, q.x0)) *
                              Math.max(0, Math.min(p.y1, q.y1) - Math.max(p.y0, q.y0));
    // Points (and the analogy's x marker) that labels should not cover.
    const marks = [];
    for (let i = 0; i < n; i++) {
      const r = this.queryPoints.has(i) ? 6 : this.hiddenPoints.has(i) ? 0 : highlightSet.has(i) ? 5 : 3.5;
      if (r > 0) marks.push({ x0: px(i) - r, x1: px(i) + r, y0: py(i) - r, y1: py(i) + r });
    }
    const bounds = { x0: -10, x1: G.innerW + 10, y0: 0, y1: G.H2 };  // the svg, margins included
    const placed = this.words.map(() => [0, -8]);
    const live = [...Array(n).keys()].filter(i => this.words[i].trim() !== '' && len[i] > 0);
    const cost = (i, off, k) => {
      const b = box(i, off);
      let c = 4 * k;  // a small preference for the earlier spots, above first
      for (const j of live) if (j !== i) c += overlap(b, box(j, placed[j]));
      for (const m of marks) c += overlap(b, m);
      const inside = overlap(b, bounds);
      c += 2 * ((b.x1 - b.x0) * (b.y1 - b.y0) - inside);
      return c;
    };
    for (let round = 0; round < 5; round++) {
      let moved = false;
      for (const i of live) {
        const cs = candidates(i);
        let best = 0, bestCost = Infinity;
        cs.forEach((off, k) => { const c = cost(i, off, k); if (c < bestCost) { bestCost = c; best = k; } });
        if (cs[best][0] !== placed[i][0] || cs[best][1] !== placed[i][1]) { placed[i] = cs[best]; moved = true; }
      }
      if (!moved) break;
    }
    this._labelOff = placed;
  }

  // Draw the plot for a view state (any blend of 1D, 2D and 3D).
  _draw(st) {
    const S = this._sel;
    if (!S) return;
    const G = this._geom, M = this._morph, D = this._drawn, off = this._labelOff;
    // Only touch the height when it changes: setting it relayouts the page below.
    const H = morphHeight(M, st.H);
    if (S.H !== H) { S.svg.attr('height', H); S.H = H; }
    const p = viewProject(this._L, st);
    // Each point and its 2D label offset; after an edit, blended from where the replaced plot
    // drew them (see MORPH_MS).
    for (let i = 0; i < this.words.length; i++) {
      let x = G.innerW / 2 + p[i][0] * G.px, y = st.H / 2 - p[i][1] * G.px, [ox, oy] = off[i];
      const f = M && M.from.pts.get(this._key(i));
      if (f) {
        x = f.x + (x - f.x) * M.e; y = f.y + (y - f.y) * M.e;
        ox = f.ox + (ox - f.ox) * M.e; oy = f.oy + (oy - f.oy) * M.e;
      }
      D.x[i] = x; D.y[i] = y; D.ox[i] = ox; D.oy[i] = oy;
    }
    const X = i => D.x[i], Y = i => D.y[i];
    drawLassos(S.lassos, D.x, D.y, st.w1, M);

    S.circles.attr('cx', d => X(d.i)).attr('cy', d => Y(d.i));
    S.qmarks.attr('x', d => X(d.i)).attr('y', d => Y(d.i));
    // Labels: upright in 2D at their placed spot (see _placeLabels) and 8px above the point
    // in 3D; in 1D turned vertical, starting 6px above or below the line. Blends in between
    // move and turn them smoothly.
    const up = 1 - st.w1, side = this._labelSide, len = this._labelLen;
    S.labels.attr('transform', d =>
      `translate(${X(d.i)},${Y(d.i)}) rotate(${(1 - up) * 90 * side[d.i]}) ` +
      `translate(${(1 - up) * (6 + len[d.i] / 2) + st.w2 * D.ox[d.i]},${-8 * (up - st.w2) + st.w2 * D.oy[d.i]})`);
    S.arrows
      .attr('x1', d => X(d.from)).attr('y1', d => Y(d.from))
      .attr('x2', d => X(d.to)).attr('y2', d => Y(d.to));
    S.heads
      .attr('d', d => arrowHeadPath(X(d.from), Y(d.from), X(d.to), Y(d.to), d.thick ? 2 : 1.5));
    S.cross
      .attr('x1', d => X(d[0])).attr('y1', d => Y(d[0]))
      .attr('x2', d => X(d[1])).attr('y2', d => Y(d[1]));
    if (M) {
      // Points new to the plot, and lines that touch one, fade in.
      const fresh = i => !M.from.pts.has(this._key(i));
      const a = d => fresh(d.i) ? M.e : null, la = (i, j) => fresh(i) || fresh(j) ? M.e : null;
      for (const s of [S.circles, S.labels, S.qmarks]) s.style('fill-opacity', a);
      S.heads.style('fill-opacity', d => la(d.from, d.to));
      S.arrows.style('stroke-opacity', d => la(d.from, d.to));
      S.cross.style('stroke-opacity', d => la(d[0], d[1]));
    }
  }

  // Switch dimension; every pair of 1D, 2D, 3D animates (see DimView).
  _switchDims(newDims) {
    if (newDims === this.dims) return;
    const token = ++this._switchToken;
    const svg = d3.select(this._el()).select('svg.plot');
    if (newDims === 3) detachPanZoom(svg);
    this.dims = newDims;
    if (this.eigenSelector) this.eigenSelector.update(newDims, this.mdsData.variance[newDims]);
    this._measureLabels();
    this._view.go(newDims, this._geom, () => {
      if (token === this._switchToken && newDims !== 3) attachPanZoom(svg);
    });
  }

  _stopRotation() {
    this._view.stop();
  }

  // Stop the animation loop and observers (the plot is being rebuilt or removed).
  destroy() {
    this._view.destroy();
    if (this._morphTimer) this._morphTimer.stop();
    this._sel = null;
  }

  // Build and draw the plot in its current dimension; after an edit, move from the replaced
  // plot (see MORPH_MS).
  render() {
    this._view.stop();
    const el = this._el();
    this._L = this._layouts();
    this._geom = this._geometry(el);
    const svg = this._build();
    this._view.attach(svg.node());
    this._view.set(this.dims, this._geom);
    const prev = this._prev;
    if (prev && prev.dims === 3 && this.dims === 3) Object.assign(this._view.state, { angle: prev.angle, tilt: prev.tilt });
    startMorph(this);
    if (this.dims !== 3) attachPanZoom(svg);
    if (this.eigenSelector) this.eigenSelector.update(this.dims, this.mdsData.variance[this.dims]);
    // Vertical 1D labels are placed by width; re-measure once web fonts have loaded.
    if (document.fonts && !this._fontsHooked) {
      this._fontsHooked = true;
      document.fonts.ready.then(() => { this._measureLabels(); this._view.redraw(); });
    }
  }
}

/**
 * Hero 3D visualization: shows original and steered positions with trails.
 * Words are shown at their steered positions (bright) with ghost dots at
 * original positions and thin trails connecting them.
 *
 * wordData: array of { word, origCoord: [x,y,z], steeredCoord: [x,y,z], group: string }
 */
function renderHero3D(container, wordData, options = {}) {
  const { width = 800, height = 500 } = options;

  const el = typeof container === 'string' ? document.getElementById(container) : container;
  el.querySelectorAll('canvas').forEach(c => c.remove());

  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(50, width / height, 0.1, 100);
  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
  // Render at the screen's pixel density so the hero is sharp on high-DPI displays.
  renderer.setPixelRatio(window.devicePixelRatio || 1);
  renderer.setSize(width, height);
  el.appendChild(renderer.domElement);

  const controls = new THREE.OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.autoRotate = true;
  controls.autoRotateSpeed = 0.8;
  // Visible border so users know where the interactive canvas is
  renderer.domElement.style.border = '1px solid #e0e0e0';
  renderer.domElement.style.borderRadius = '4px';
  renderer.domElement.style.cursor = 'grab';
  renderer.domElement.addEventListener('pointerdown', () => { renderer.domElement.style.cursor = 'grabbing'; });
  renderer.domElement.addEventListener('pointerup', () => { renderer.domElement.style.cursor = 'grab'; });

  let pauseTimeout = null;
  function pauseOrbit() {
    controls.autoRotate = false;
    clearTimeout(pauseTimeout);
    pauseTimeout = setTimeout(() => { controls.autoRotate = true; }, 3000);
  }
  renderer.domElement.addEventListener('pointerdown', pauseOrbit);

  // Scale coords
  const allCoords = wordData.flatMap(d => [...d.origCoord, ...d.steeredCoord]);
  const maxAbs = Math.max(...allCoords.map(Math.abs)) || 1;
  const scale = 2 / maxAbs;

  // The camera orbits the middle of the cloud's bounding box. (The MDS origin is the cloud's
  // mean, which can sit well off center and push words out of the frame.)
  const center = new THREE.Vector3();
  {
    const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
    for (const d of wordData) for (const c of [d.origCoord, d.steeredCoord]) for (let j = 0; j < 3; j++) {
      lo[j] = Math.min(lo[j], c[j] * scale); hi[j] = Math.max(hi[j], c[j] * scale);
    }
    center.set((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2);
  }

  // Camera distance and label size: the closest distance (at least the original framing's)
  // at which every word and its label stays in frame at every orbit angle. On a narrow
  // canvas (phones) the labels grow with the distance so their on-screen size stays at
  // 0.8x the desktop size; on a wide one they keep their size.
  const DEFAULT_DIST = Math.hypot(2, 1.3, 2);
  let camDist = DEFAULT_DIST, labelScale = 1;
  {
    const k = 0.8 * (500 / height) / DEFAULT_DIST;   // phone label scale per unit of distance
    const scaleAt = D => width < 600 ? Math.max(1, k * D) : 1;
    const toVec = c => new THREE.Vector3(c[0] * scale, c[1] * scale, c[2] * scale);
    const dots = wordData.flatMap(d => [toVec(d.origCoord), toVec(d.steeredCoord)]);
    // Each label's text half-width, as a fraction of its sprite's width (the sprite is
    // a 512px canvas with the word drawn centered in bold 44px).
    const measure = document.createElement('canvas').getContext('2d');
    measure.font = 'bold 44px sans-serif';
    const labels = wordData.map(d => ({ pos: toVec(d.steeredCoord), half: measure.measureText(d.word).width / 512 / 2 }));
    const elev = Math.atan2(1.3, Math.hypot(2, 2));
    const probe = new THREE.PerspectiveCamera(camera.fov, camera.aspect, 0.1, 100);
    const v = new THREE.Vector3(), right = new THREE.Vector3();
    const fits = (D) => {
      const ls = scaleAt(D);
      for (let a = 0; a < 72; a++) {
        const th = (a / 72) * 2 * Math.PI;
        probe.position.set(center.x + D * Math.cos(elev) * Math.sin(th), center.y + D * Math.sin(elev),
                           center.z + D * Math.cos(elev) * Math.cos(th));
        probe.lookAt(center);
        probe.updateMatrixWorld();
        right.set(Math.cos(th), 0, -Math.sin(th));
        for (const p of dots) {
          v.copy(p).project(probe);
          if (Math.abs(v.x) > 0.97 || Math.abs(v.y) > 0.97) return false;
        }
        // Both ends of each label's text, at the top of the label (it sits 0.14 * ls above its dot).
        for (const { pos, half } of labels) {
          for (const sgn of [1, -1]) {
            v.copy(pos).addScaledVector(right, sgn * half * 0.7 * ls);
            v.y += (0.14 + 0.06) * ls;
            v.project(probe);
            if (Math.abs(v.x) > 0.97 || Math.abs(v.y) > 0.97) return false;
          }
        }
      }
      return true;
    };
    if (!fits(30)) throw new Error(`renderHero3D: words don't fit a ${width}x${height} canvas`);
    let lo = DEFAULT_DIST, hi = 30;
    if (fits(lo)) hi = lo;
    for (let i = 0; i < 25 && hi - lo > 0.01; i++) {
      const mid = (lo + hi) / 2;
      if (fits(mid)) hi = mid; else lo = mid;
    }
    camDist = hi;
    labelScale = scaleAt(camDist);
  }

  // Group colors
  const groupNames = [...new Set(wordData.map(d => d.group))];
  const groupPalette = ['#4a6a8a', '#5e8c61', '#8a6d94', '#b05c5c', '#6a9e9e', '#8b7355'];
  const groupColor = {};
  groupNames.forEach((g, i) => { groupColor[g] = groupPalette[i % groupPalette.length]; });

  for (const d of wordData) {
    const ox = d.origCoord.map(v => v * scale);
    const sx = d.steeredCoord.map(v => v * scale);
    const color = new THREE.Color(groupColor[d.group]);

    // Ghost dot (original position, faded)
    const ghostGeo = new THREE.SphereGeometry(0.03, 12, 12);
    const ghostMat = new THREE.MeshBasicMaterial({ color, transparent: true, opacity: 0.55 });
    const ghost = new THREE.Mesh(ghostGeo, ghostMat);
    ghost.position.set(...ox);
    scene.add(ghost);

    // Trail (original → steered)
    const trailGeo = new THREE.BufferGeometry().setFromPoints([
      new THREE.Vector3(...ox), new THREE.Vector3(...sx)
    ]);
    const trailMat = new THREE.LineBasicMaterial({ color, transparent: true, opacity: 0.45 });
    scene.add(new THREE.Line(trailGeo, trailMat));

    // Steered dot (bright)
    const dotGeo = new THREE.SphereGeometry(0.04, 16, 16);
    const dotMat = new THREE.MeshBasicMaterial({ color });
    const dot = new THREE.Mesh(dotGeo, dotMat);
    dot.position.set(...sx);
    scene.add(dot);

    // Label at steered position
    const canvas = document.createElement('canvas');
    const ctx = canvas.getContext('2d');
    canvas.width = 512; canvas.height = 128;
    ctx.font = 'bold 44px sans-serif';
    ctx.fillStyle = groupColor[d.group];
    ctx.textAlign = 'center';
    ctx.fillText(d.word, 256, 80);
    const texture = new THREE.CanvasTexture(canvas);
    const spriteMat = new THREE.SpriteMaterial({ map: texture });
    const sprite = new THREE.Sprite(spriteMat);
    sprite.position.set(sx[0], sx[1] + 0.14 * labelScale, sx[2]);
    sprite.scale.set(0.7 * labelScale, 0.175 * labelScale, 1);
    scene.add(sprite);
  }

  const f = camDist / DEFAULT_DIST;
  camera.position.set(center.x + 2 * f, center.y + 1.3 * f, center.z + 2 * f);
  camera.lookAt(center);
  controls.target.copy(center);

  // Render only while the canvas is on screen. OrbitControls (r128) turns and damps by a
  // fixed amount per frame, which spins twice as fast on a 120Hz screen and unevenly when
  // frames are uneven; scale both by the frame's duration (capped at 3 frames, so a stall
  // doesn't jump).
  let animId = null, tPrev = null;
  function animate(t) {
    animId = requestAnimationFrame(animate);
    const k = tPrev === null || t === undefined ? 1 : Math.min(3, (t - tPrev) / (1000 / 60));
    tPrev = t === undefined ? null : t;
    controls.autoRotateSpeed = 0.8 * k;
    controls.dampingFactor = 1 - Math.pow(1 - 0.05, k);
    controls.update();
    renderer.render(scene, camera);
  }
  animate();
  const io = new IntersectionObserver((es) => {
    const e = es[es.length - 1];  // entries arrive oldest first: the last is current
    if (e.isIntersecting && animId === null) animate();
    else if (!e.isIntersecting && animId !== null) { cancelAnimationFrame(animId); animId = null; tPrev = null; }
  }, { rootMargin: '100px' });
  io.observe(renderer.domElement);

  return { scene, camera, renderer, controls, el, camDist,
    // Free everything, including the WebGL context (browsers cap how many a page may hold).
    destroy() {
      io.disconnect();
      if (animId !== null) cancelAnimationFrame(animId);
      animId = null;
      clearTimeout(pauseTimeout);
      controls.dispose();
      scene.traverse(o => {
        if (o.geometry) o.geometry.dispose();
        if (o.material) { if (o.material.map) o.material.map.dispose(); o.material.dispose(); }
      });
      renderer.dispose();
      renderer.forceContextLoss();
      renderer.domElement.remove();
    }
  };
}

/**
 * Compute MDS at dimensions 1, 2, 3 from a raw distance matrix.
 * Returns the same shape as computeAllMDS: { coords, eigenvalues, variance }.
 */
function computeAllMDSFromMatrix(distMatrix, n) {
  const r1 = mds(distMatrix, n, 1);
  const r2 = mds(distMatrix, n, 2);
  const r3 = mds(distMatrix, n, 3);
  const allEig = r3.eigenvalues;
  const eigSum = allEig.reduce((a, b) => a + Math.max(0, b), 0);
  function varianceForDims(k) {
    if (eigSum <= 0) return 100;
    let topK = 0;
    for (let i = 0; i < k && i < allEig.length; i++) topK += Math.max(0, allEig[i]);
    return topK / eigSum * 100;
  }
  return {
    coords: { 1: r1.coords, 2: r2.coords, 3: r3.coords },
    eigenvalues: allEig,
    variance: { 1: varianceForDims(1), 2: varianceForDims(2), 3: varianceForDims(3) },
  };
}


/**
 * SteeringViz: dimension-switchable steering visualization with eigenvalue bars.
 *
 * Takes a pre-built joint distance matrix (over [steered_0..n, orig_0..n])
 * and wordData array, computes MDS at 1/2/3 dims, and renders with
 * Steer/Reset buttons, trails, ghost dots, arrows, and dimension switching.
 *
 * config: {
 *   plotEl,        // DOM element or ID for the SVG plot
 *   eigenEl,       // DOM element or ID for the eigenvalue selector (optional)
 *   wordData,      // array of { word, group } — one entry per unique word
 *   distMatrix,    // Float64Array, joint distance matrix of size (2n)x(2n)
 *   n,             // number of unique words (half of distMatrix dimension)
 *   arrows,        // optional array of { from, to } index pairs
 *   initialDims,   // 1, 2, or 3 (default 2)
 * }
 */
class SteeringViz {
  constructor(config) {
    this.plotEl = typeof config.plotEl === 'string'
      ? document.getElementById(config.plotEl) : config.plotEl;
    this.eigenEl = config.eigenEl
      ? (typeof config.eigenEl === 'string' ? document.getElementById(config.eigenEl) : config.eigenEl)
      : null;
    this.wordData = config.wordData;  // { word, group }[]
    this.arrows = config.arrows || [];
    this.n = config.n;                // number of words
    this.lassos = config.lassos || [];  // [{ label, members }]: "# label" blocks (see LASSO_PAD)
    this._prev = config.prev || null;  // the plot this one replaces, after an edit (see MORPH_MS)
    this.dims = this._prev?.dims || config.initialDims || 2;
    this.startSteered = config.startSteered || false;
    this.steered = this.startSteered;

    // Compute MDS at all dimensions from the joint distance matrix
    const nn = 2 * this.n;
    this.mdsData = computeAllMDSFromMatrix(config.distMatrix, nn);
    alignAxes(this.mdsData, this.wordData.map(d => d.word), this._prev);

    // Assign coords to wordData at each dimension level
    this._assignCoords();

    this._view = new DimView(st => this._draw(st));
    this._switchToken = 0;
    this._steerT = this.steered ? 1 : 0;  // 0 = original positions, 1 = steered

    // Create eigen selector
    if (this.eigenEl) {
      this.eigenEl.innerHTML = '';
      this.eigenSelector = createEigenSelector(
        this.eigenEl,
        this.mdsData.eigenvalues,
        this.dims,
        (newDims) => this._switchDims(newDims)
      );
    }

    this.render();
  }

  // What a plot rebuilt from an edit starts from (see MORPH_MS): each word's drawn position
  // and its original (ghost) position, the view, and the MDS layout.
  snapshot() {
    const D = this._drawn, S = this._sel, st = this._view.state;
    if (!D || !S || !st) return null;
    const pts = new Map(), ghosts = new Map(), raw = new Map();
    this.wordData.forEach(({ word }, i) => {
      pts.set(word, { x: D.x[i], y: D.y[i], ox: 0, oy: -8 });  // labels sit 8px above
      ghosts.set(word, { x: D.gx[i], y: D.gy[i] });
      raw.set(word, this.mdsData.coords[3][i]);
    });
    return { dims: this.dims, H: S.H, angle: st.angle, tilt: st.tilt, pts, ghosts, raw, lassos: new Set(this.lassos.map(l => l.label)) };
  }

  _clearMorphStyles() {
    const S = this._sel;
    if (!S) return;
    for (const s of [S.dots, S.labels, S.ghosts]) s.style('fill-opacity', null);
    for (const s of [S.trails, S.arrows, S.ghostArrows]) s.style('stroke-opacity', null);
    S.lassos.style('opacity', null);
  }

  _assignCoords() {
    const n = this.n;
    for (let dim = 1; dim <= 3; dim++) {
      const coords = this.mdsData.coords[dim];
      for (let i = 0; i < n; i++) {
        if (!this.wordData[i]._coords) this.wordData[i]._coords = {};
        this.wordData[i]._coords[dim] = {
          steered: coords[i],
          orig: coords[n + i],
        };
      }
    }
  }

  // The 1D, 2D and 3D layouts of all 2n points (steered 0..n-1, original n..2n-1) as
  // 3-vectors in one unit, the 2D layout's radius (see DimView).
  _layouts() {
    const raw2 = this.mdsData.coords[2];
    const c = Math.max(...raw2.map(([x, y]) => Math.hypot(x, y))) || 1;
    return {
      P1: this.mdsData.coords[1].map(([x]) => [x / c, 0, 0]),
      P2: raw2.map(([x, y]) => [x / c, y / c, 0]),
      P3: this.mdsData.coords[3].map(([x, y, z]) => [x / c, y / c, z / c]),
    };
  }

  // Canvas geometry shared by all views: one scale fitted to the 2D layout's extent
  // (8% padding, equal aspect), its center, canvas heights for 1D and 2D/3D, and the
  // 3D zoom-out k3.
  _geometry() {
    const L = this._L;
    const plotW = getResponsiveWidth(this.plotEl);
    const innerW = plotW - 20;  // 10px side margins
    const xs = [...L.P2.map(p => p[0]), ...L.P1.map(p => p[0])], ys = L.P2.map(p => p[1]);
    const pad = 0.08;
    const xMin = Math.min(...xs), xMax = Math.max(...xs), yMin = Math.min(...ys), yMax = Math.max(...ys);
    const spanX = ((xMax - xMin) || 0.1) * (1 + 2 * pad), spanY = ((yMax - yMin) || 0.1) * (1 + 2 * pad);
    const H2 = Math.max(Math.round(plotW * 0.3), Math.min(Math.round(plotW * 0.65), Math.round(innerW * spanY / spanX)));
    const H1 = Math.min(200, Math.round(plotW * 0.35));
    const m = lassoMargin(this.lassos);
    const px = Math.min((innerW - 2 * m) / spanX, (H2 - 2 * m) / spanY);
    const xmid = (xMin + xMax) / 2, ymid = (yMin + yMax) / 2;
    const k3 = spinFitZoom(L.P3, (innerW - 2 * m) / (2 * px) - Math.abs(xmid), (H2 - 2 * m) / (2 * px) - Math.abs(ymid));
    return { plotW, innerW, H1, H2, px, xmid, ymid, k3 };
  }

  // Build the SVG and the Steer/Reset controls once; _draw positions everything.
  _build() {
    const el = this.plotEl;
    const G = this._geom;
    const wordData = this.wordData, arrows = this.arrows;
    const groupNames = [...new Set(wordData.map(d => d.group))];
    const groupPalette = ['#4a6a8a', '#5e8c61', '#8a6d94', '#b05c5c', '#6a9e9e', '#8b7355'];
    const groupColor = {};
    groupNames.forEach((g, i) => { groupColor[g] = groupPalette[i % groupPalette.length]; });

    d3.select(el).selectAll('svg.plot').remove();
    d3.select(el).selectAll('.steer-controls').remove();
    const svg = d3.select(el).append('svg')
      .attr('class', 'plot').attr('width', G.plotW).attr('height', G.H2)
      .style('cursor', 'grab');
    svg.on('mousedown.cursor', () => svg.style('cursor', 'grabbing'));
    svg.on('mouseup.cursor', () => svg.style('cursor', 'grab'));
    const g = svg.append('g').attr('class', 'zoom-container')
      .append('g').attr('class', 'main').attr('transform', 'translate(10,0)');

    const lassoSel = buildLassos(g, this.lassos);
    const on = this.steered;
    g.selectAll('line.trail').data(wordData).enter().append('line')
      .attr('class', 'trail')
      .attr('stroke', d => groupColor[d.group]).attr('stroke-width', 1.5)
      .attr('opacity', on ? 0.4 : 0);
    g.selectAll('circle.ghost').data(wordData).enter().append('circle')
      .attr('class', 'ghost')
      .attr('r', 3).attr('fill', d => groupColor[d.group])
      .attr('opacity', on ? 0.3 : 0);
    g.selectAll('line.ghost-arrow').data(arrows).enter().append('line')
      .attr('class', 'ghost-arrow')
      .attr('stroke', '#ccc').attr('stroke-width', 1).attr('stroke-dasharray', '4,3')
      .attr('opacity', on ? 0.3 : 0);
    g.selectAll('line.active-arrow').data(arrows).enter().append('line')
      .attr('class', 'active-arrow')
      .attr('stroke', COLORS.arrow).attr('stroke-width', 1.5);
    g.selectAll('circle.word').data(wordData).enter().append('circle')
      .attr('class', 'word')
      .attr('r', 4).attr('fill', d => groupColor[d.group]);
    g.selectAll('text.word-label').data(wordData).enter().append('text')
      .attr('class', 'word-label')
      .attr('text-anchor', 'middle').attr('font-size', '11px').attr('fill', '#333')
      .text(d => d.word);
    this._sel = {
      svg, dots: g.selectAll('circle.word'), labels: g.selectAll('text.word-label'),
      ghosts: g.selectAll('circle.ghost'), trails: g.selectAll('line.trail'),
      ghostArrows: g.selectAll('line.ghost-arrow'), arrows: g.selectAll('line.active-arrow'),
      lassos: lassoSel, H: null,
    };
    // Where _draw last put each word and its ghost (what snapshot() hands on).
    const n = wordData.length;
    this._drawn = { x: new Array(n), y: new Array(n), gx: new Array(n), gy: new Array(n) };

    // Steer/Reset controls (hidden when startSteered: the plot is already in its final state)
    const controls = d3.select(el).append('div').attr('class', 'steer-controls')
      .style('margin-top', '8px').style('display', this.startSteered ? 'none' : 'flex')
      .style('gap', '8px').style('align-items', 'center');
    const toggleBtn = controls.append('button')
      .style('border', 'none').style('border-radius', '4px').style('padding', '5px 14px')
      .style('font-size', '13px').style('cursor', 'pointer');
    const statusText = controls.append('span').style('font-size', '12px').style('color', '#999');
    const showButton = () => {
      toggleBtn.text(this.steered ? 'Reset' : '▶ Steer')
        .style('background', this.steered ? '#ddd' : COLORS.point)
        .style('color', this.steered ? '#333' : 'white');
    };
    showButton();
    statusText.text(this.steered ? 'Steered embeddings' : 'Original embeddings');
    toggleBtn.on('click', () => {
      this.steered = !this.steered;
      showButton();
      const dur = this.steered ? 1500 : 800;
      statusText.text(this.steered ? 'Steering...' : 'Original embeddings');
      g.selectAll('circle.ghost, line.ghost-arrow').transition().duration(300).attr('opacity', this.steered ? 0.3 : 0);
      g.selectAll('line.trail').transition().duration(dur).attr('opacity', this.steered ? 0.4 : 0);
      // Move the words by animating the blend between original and steered positions.
      const from = this._steerT, to = this.steered ? 1 : 0;
      if (this._steerTimer) this._steerTimer.stop();
      this._steerTimer = d3.timer((elapsed) => {
        const u = Math.min(1, elapsed / dur);
        this._steerT = from + (to - from) * smooth(u);
        if (!this._view.running) this._view.redraw();
        if (u >= 1) {
          this._steerTimer.stop();
          if (this.steered) statusText.text('Steered embeddings');
        }
      });
    });
    return svg;
  }

  // Draw the plot for a view state (any blend of 1D, 2D and 3D).
  _draw(st) {
    const S = this._sel;
    if (!S) return;
    const G = this._geom, n = this.n, t = this._steerT, M = this._morph, D = this._drawn;
    // Only touch the height when it changes: setting it relayouts the page below.
    const H = morphHeight(M, st.H);
    if (S.H !== H) { S.svg.attr('height', H); S.H = H; }
    const p = viewProject(this._L, st);
    // The 2D layout's center sits at the canvas center; in 1D the line is centered vertically.
    const X = q => G.innerW / 2 + (q[0] - G.xmid) * G.px;
    const Y = q => st.H / 2 - (q[1] - G.ymid * (1 - st.w1)) * G.px;
    // Each word (between its original and steered place, by t) and its ghost (original);
    // after an edit, blended from where the replaced plot drew them (see MORPH_MS). A ghost
    // new to the plot starts from its word's old place.
    const blend = (f, q) => f ? [f.x + (X(q) - f.x) * M.e, f.y + (Y(q) - f.y) * M.e] : [X(q), Y(q)];
    for (let i = 0; i < n; i++) {
      const o = p[n + i], a = [o[0] + t * (p[i][0] - o[0]), o[1] + t * (p[i][1] - o[1])];
      const w = this.wordData[i].word, f = M && M.from.pts.get(w), g = M && (M.from.ghosts?.get(w) || f);
      [D.x[i], D.y[i]] = blend(f, a);
      [D.gx[i], D.gy[i]] = blend(g, o);
    }
    drawLassos(S.lassos, D.x, D.y, st.w1, M);
    S.dots.attr('cx', (d, i) => D.x[i]).attr('cy', (d, i) => D.y[i]);
    S.labels.attr('x', (d, i) => D.x[i]).attr('y', (d, i) => D.y[i] - 8);
    S.ghosts.attr('cx', (d, i) => D.gx[i]).attr('cy', (d, i) => D.gy[i]);
    S.trails
      .attr('x1', (d, i) => D.gx[i]).attr('y1', (d, i) => D.gy[i])
      .attr('x2', (d, i) => D.x[i]).attr('y2', (d, i) => D.y[i]);
    S.ghostArrows
      .attr('x1', d => D.gx[d.from]).attr('y1', d => D.gy[d.from])
      .attr('x2', d => D.gx[d.to]).attr('y2', d => D.gy[d.to]);
    S.arrows
      .attr('x1', d => D.x[d.from]).attr('y1', d => D.y[d.from])
      .attr('x2', d => D.x[d.to]).attr('y2', d => D.y[d.to]);
    if (M) {
      // Words new to the plot, and lines that touch one, fade in.
      const fresh = i => !M.from.pts.has(this.wordData[i].word);
      const a = (d, i) => fresh(i) ? M.e : null, la = d => fresh(d.from) || fresh(d.to) ? M.e : null;
      for (const s of [S.dots, S.labels, S.ghosts]) s.style('fill-opacity', a);
      S.trails.style('stroke-opacity', a);
      S.arrows.style('stroke-opacity', la);
      S.ghostArrows.style('stroke-opacity', la);
    }
  }

  // Switch dimension; every pair of 1D, 2D, 3D animates (see DimView).
  _switchDims(newDims) {
    if (newDims === this.dims) return;
    const token = ++this._switchToken;
    const svg = d3.select(this.plotEl).select('svg.plot');
    if (newDims === 3) detachPanZoom(svg);
    this.dims = newDims;
    if (this.eigenSelector) this.eigenSelector.update(newDims, this.mdsData.variance[newDims]);
    this._view.go(newDims, this._geom, () => {
      if (token === this._switchToken && newDims !== 3) attachPanZoom(svg);
    });
  }

  _stopRotation() {
    this._view.stop();
  }

  // Stop the animation loop, the steering timer and observers (rebuilt or removed).
  destroy() {
    this._view.destroy();
    if (this._steerTimer) this._steerTimer.stop();
    if (this._morphTimer) this._morphTimer.stop();
    this._sel = null;
  }

  // Build and draw the plot in its current dimension; after an edit, move from the replaced
  // plot (see MORPH_MS).
  render() {
    this._view.stop();
    this._L = this._layouts();
    this._geom = this._geometry();
    const svg = this._build();
    this._view.attach(svg.node());
    this._view.set(this.dims, this._geom);
    const prev = this._prev;
    if (prev && prev.dims === 3 && this.dims === 3) Object.assign(this._view.state, { angle: prev.angle, tilt: prev.tilt });
    startMorph(this);
    if (this.dims !== 3) attachPanZoom(svg);
    if (this.eigenSelector) this.eigenSelector.update(this.dims, this.mdsData.variance[this.dims]);
  }
}

// ── Subspace animation ─────────────────────────────────────────────────
const add3 = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const sub3 = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const mul3 = (a, s) => [a[0] * s, a[1] * s, a[2] * s];
const dot3 = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const lerp2 = (a, b, t) => [a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])];

// Everything the subspace animation draws, for word positions Q (3-vectors) and pairs
// { from, to }: the pair differences moved to the centroid, the direction (top eigenvector
// of sum_i delta_i delta_i^T, pointing along sum_i delta_i), each word with its component along the
// direction removed, and what is perpendicular to the direction: a line along u (in the
// xy-plane) and the plane spanned by u and v. Throws where the direction's orientation or
// the perpendicular line is undefined.
function subspaceScene(Q, pairs) {
  const c = [0, 1, 2].map(j => d3.mean(Q, q => q[j]));
  const diffs = pairs.map(p => sub3(Q[p.to], Q[p.from]));
  const C = [0, 1, 2].map(a => [0, 1, 2].map(b => d3.sum(diffs, d => d[a] * d[b])));
  const { u: U } = sortedSVD(C);
  let dir = [U[0][0], U[1][0], U[2][0]];
  const along = dot3(dir, diffs.reduce(add3, [0, 0, 0]));
  if (along === 0) throw new Error('subspace animation: the pair differences sum to a vector perpendicular to the direction, so it has no orientation');
  if (along < 0) dir = mul3(dir, -1);
  const comp = Q.map(q => dot3(sub3(q, c), dir));
  const steered = Q.map((q, i) => sub3(q, mul3(dir, comp[i])));
  const h = Math.hypot(dir[0], dir[1]);
  if (h < 1e-9) throw new Error('subspace animation: the direction is vertical, so the perpendicular line is undefined');
  const u = [-dir[1] / h, dir[0] / h, 0];
  const v = [dir[1] * u[2] - dir[2] * u[1], dir[2] * u[0] - dir[0] * u[2], dir[0] * u[1] - dir[1] * u[0]];
  // The line and plane reach 20% past the furthest steered word.
  const eu = 1.2 * d3.max(steered, s => Math.abs(dot3(sub3(s, c), u)));
  const ev = 1.2 * d3.max(steered, s => Math.abs(dot3(sub3(s, c), v)));
  return {
    Q, c, steered,
    dirStart: add3(c, mul3(dir, d3.min(comp))), dirEnd: add3(c, mul3(dir, d3.max(comp))),
    diffEnds: diffs.map(d => add3(c, d)),
    axis: [sub3(c, mul3(u, eu)), add3(c, mul3(u, eu))],
    plane: [[1, 1], [-1, 1], [-1, -1], [1, -1]].map(([a, b]) => add3(c, add3(mul3(u, a * eu), mul3(v, b * ev)))),
  };
}

/**
 * Step-by-step walkthrough of finding a direction from word pairs and projecting it out:
 *   0  arrows from each pair's first word to its second;
 *   1  the differences delta_i moved to start at the centroid;
 *   2  the direction (top eigenvector of sum_i delta_i delta_i^T);
 *   3  each word's component along it (dashed), and what is perpendicular to it
 *      (a line in 2D, a plane in 3D);
 *   4  each word moved by minus that component, onto the line or plane.
 * It runs on the 2D or 3D MDS layout itself, not in 100 dimensions (the article says so).
 *
 * 2D and 3D are one scene (see DimView): the layout is w2*P2 + w3*P3, i.e. (x, y, w3*z),
 * and subspaceScene recomputes the direction, projections, line and plane from it every
 * frame, so switching dimension at any step, even mid-step, moves everything continuously.
 * The perpendicular line lies in the plane: it fades out as the plane fades in. Every step's
 * quantities (opacities, how far the arrows and words have moved) are eased over time, so a
 * click mid-step continues from where things are. 1D is disabled: projecting out the only
 * axis would put every word on one point.
 *
 * wordData: [{ word }]; options.pairs: [{ from, to }] indices into wordData;
 * options.mdsData: computeAllMDS output for these words; options.eigenContainer: element
 * (or id) for the dimension selector.
 */
class SubspaceAnimation {
  constructor(el, wordData, { pairs = [], directionLabel = 'direction', mdsData, eigenContainer = null }) {
    if (!mdsData) throw new Error('subspace animation: mdsData is required');
    this.el = el;
    this.words = wordData.map(d => d.word);
    this.pairs = pairs;
    this.directionLabel = directionLabel;
    this.mdsData = mdsData;
    this.dims = 2;
    this.step = 0;
    // Both layouts in the unit of the 2D layout's radius.
    const raw2 = mdsData.coords[2];
    const r = d3.max(raw2, ([x, y]) => Math.hypot(x, y)) || 1;
    this._P2 = raw2.map(([x, y]) => [x / r, y / r, 0]);
    this._P3 = mdsData.coords[3].map(([x, y, z]) => [x / r, y / r, z / r]);
    // Eased step quantities, all 0..1 (see _goTo).
    this._tw = {};
    for (const k of ['pairA', 'transA', 'transT', 'dirA', 'perpA', 'projT', 'projA', 'ghostA', 'steerT']) {
      this._tw[k] = { from: 0, to: 0, t0: 0, delay: 0, dur: 1 };
    }
    this._tw.pairA.to = this._tw.pairA.from = 1;
    this._raf = null;
    this._view = new DimView(st => this._draw(st));

    const eigenEl = typeof eigenContainer === 'string' ? document.getElementById(eigenContainer) : eigenContainer;
    if (eigenEl) {
      eigenEl.innerHTML = '';
      this._selector = createEigenSelector(eigenEl, mdsData.eigenvalues, this.dims, d => this._switchDims(d));
      d3.select(eigenEl).selectAll('g.eigen-col').filter((d, i) => i === 0)
        .style('opacity', 0.4).style('cursor', 'not-allowed');
      this._selector.update(this.dims, mdsData.variance[this.dims]);
    }

    this._geom = this._geometry();
    const svg = this._build();
    this._view.attach(svg.node());
    this._view.set(this.dims, this._geom);
  }

  _sceneAt(w2, w3) {
    return subspaceScene(this._P2.map((p2, i) => add3(mul3(p2, w2), mul3(this._P3[i], w3))), this.pairs);
  }

  // One scale for 2D and 3D, fitted to the words and arrows the 2D steps draw (12% padding,
  // equal aspect; the perpendicular line may run off the edge), the canvas height, and the
  // 3D zoom-out k3 that keeps the spinning scene, plane included, inside.
  _geometry() {
    const plotW = getResponsiveWidth(this.el), innerW = plotW - 20;  // 10px side margins
    const s2 = this._sceneAt(1, 0);
    const pts = [...s2.Q, ...s2.steered, s2.dirStart, s2.dirEnd, ...s2.diffEnds];
    const [xMin, xMax] = d3.extent(pts, p => p[0]), [yMin, yMax] = d3.extent(pts, p => p[1]);
    const pad = 0.12;
    const spanX = ((xMax - xMin) || 0.2) * (1 + 2 * pad), spanY = ((yMax - yMin) || 0.2) * (1 + 2 * pad);
    const H = Math.max(Math.round(plotW * 0.35), Math.min(Math.round(plotW * 0.65), Math.round(innerW * spanY / spanX)));
    const px = Math.min(innerW / spanX, H / spanY);
    const xmid = (xMin + xMax) / 2, ymid = (yMin + yMax) / 2;
    const s3 = this._sceneAt(0, 1);
    const k3 = spinFitZoom([...s3.Q, ...s3.steered, s3.dirStart, s3.dirEnd, ...s3.diffEnds, ...s3.plane],
      innerW / (2 * px) - Math.abs(xmid), H / (2 * px) - Math.abs(ymid));
    return { plotW, innerW, H, H1: H, H2: H, px, xmid, ymid, k3 };
  }

  _build() {
    const el = this.el, G = this._geom, pairs = this.pairs, words = this.words;
    d3.select(el).selectAll('svg.plot, .anim-desc, .anim-controls').remove();
    const svg = d3.select(el).append('svg').attr('class', 'plot')
      .attr('width', G.plotW).attr('height', G.H);
    const g = svg.append('g').attr('transform', 'translate(10,0)');
    // Arrow sets are drawn opaque inside a group that carries the transparency, so a line
    // doesn't show darker where it runs under its own head.
    const plane = g.append('polygon').attr('class', 'perp-plane')
      .attr('fill', '#999').attr('fill-opacity', 0.08)
      .attr('stroke', '#999').attr('stroke-width', 0.5).attr('stroke-dasharray', '4,3');
    const axis = g.append('line').attr('class', 'perp-axis')
      .attr('stroke', '#999').attr('stroke-width', 1).attr('stroke-dasharray', '6,4');
    const pairG = g.append('g').attr('class', 'pair-arrows');
    pairG.selectAll('line').data(pairs).enter().append('line')
      .attr('stroke', COLORS.point).attr('stroke-width', 1.5);
    pairG.selectAll('path').data(pairs).enter().append('path').attr('fill', COLORS.point);
    const transG = g.append('g').attr('class', 'trans-arrows');
    transG.selectAll('line').data(pairs).enter().append('line');
    transG.selectAll('path').data(pairs).enter().append('path');
    const dirG = g.append('g').attr('class', 'dir-arrow');
    const dirLine = dirG.append('line')
      .attr('stroke', COLORS.direction).attr('stroke-width', 2.5).attr('stroke-dasharray', '8,4');
    const dirHead = dirG.append('path').attr('fill', COLORS.direction);
    const projG = g.append('g').attr('class', 'proj-lines');
    projG.selectAll('line').data(words).enter().append('line')
      .attr('stroke', COLORS.direction).attr('stroke-width', 1).attr('stroke-dasharray', '3,2');
    const ghostG = g.append('g').attr('class', 'ghosts');
    ghostG.selectAll('circle').data(words).enter().append('circle')
      .attr('class', 'ghost').attr('r', 3).attr('fill', COLORS.point);
    g.selectAll('circle.word-dot').data(words).enter().append('circle')
      .attr('class', 'word-dot').attr('r', 3.5).attr('fill', COLORS.point);
    g.selectAll('text.word-label').data(words).enter().append('text')
      .attr('class', 'word-label')
      .attr('text-anchor', 'middle').attr('font-size', '11px').attr('fill', '#333')
      .text(d => d);
    const dirLabel = g.append('text').attr('class', 'dir-label')
      .attr('text-anchor', 'middle')
      .attr('font-size', '12px').attr('font-weight', 'bold').attr('font-style', 'italic')
      .attr('fill', COLORS.direction).text(this.directionLabel);

    // Step text: all steps share one grid cell, so the box is as tall as the longest and the
    // page below doesn't shift between steps; the current one fades in.
    // TeX for MathJax, typeset below once the text is in the page.
    const km = (tex) => `$${tex}$`;
    const stepDescs = [
      `Each arrow connects a word pair, e.g., ${km('\\overrightarrow{\\text{woman}}')} to ${km('\\overrightarrow{\\text{man}}')}.`,
      `Move each pair’s difference vector ${km('\\boldsymbol{\\delta}_i = \\overrightarrow{w}_i^+ - \\overrightarrow{w}_i^-')} to a common origin: they point in roughly the same direction.`,
      `Take the top eigenvector of ${km('\\mathbf{C} = \\sum_{i=1}^{p} \\boldsymbol{\\delta}_i\\,\\boldsymbol{\\delta}_i^\\top')}: the direction that best explains these differences.`,
      `Mark each word’s component along that direction (its “gender component” ${km('\\overrightarrow{w}_{\\mathcal{B}}')}) with a dashed line.`,
      `Project it out: ${km('\\overrightarrow{w} - \\overrightarrow{w}_{\\mathcal{B}}')}`,
    ];
    const desc = d3.select(el).append('div').attr('class', 'anim-desc')
      .style('display', 'grid').style('font-size', '13px').style('color', '#555')
      .style('line-height', '1.3').style('padding', '2px 14px 0');
    const descs = desc.selectAll('div').data(stepDescs).enter().append('div')
      .style('grid-area', '1 / 1').style('transition', 'opacity 0.3s').html(d => d);
    if (!window.typesetMath) throw new Error('subspace animation: MathJax is not set up (window.typesetMath is missing)');
    window.typesetMath(desc.node());

    const ctrl = d3.select(el).append('div').attr('class', 'anim-controls')
      .style('margin-top', '6px').style('display', 'flex').style('gap', '8px').style('align-items', 'center');
    const btn = ctrl.append('button')
      .style('border', 'none').style('border-radius', '4px').style('padding', '5px 14px')
      .style('font-size', '13px').style('cursor', 'pointer');
    const counter = ctrl.append('span').style('font-size', '12px').style('color', '#999');
    btn.on('click', () => this._goTo(this.step >= 4 ? 0 : this.step + 1));

    this._sel = {
      svg, plane, axis, pairG, transG, dirG, dirLine, dirHead, dirLabel, projG, ghostG,
      pairLines: pairG.selectAll('line'), pairHeads: pairG.selectAll('path'),
      transLines: transG.selectAll('line'), transHeads: transG.selectAll('path'),
      projLines: projG.selectAll('line'), ghosts: ghostG.selectAll('circle'),
      dots: g.selectAll('circle.word-dot'), labels: g.selectAll('text.word-label'),
      descs, btn, counter,
    };
    this._showStep();
    return svg;
  }

  _showStep() {
    const S = this._sel, s = this.step;
    S.descs.style('opacity', (d, i) => i === s ? 1 : 0).attr('aria-hidden', (d, i) => i === s ? null : 'true');
    S.counter.text(`Step ${s + 1} of 5`);
    const last = s === 4;
    S.btn.text(last ? 'Reset' : 'Next ▶')
      .style('background', last ? '#ddd' : COLORS.point).style('color', last ? '#333' : 'white');
  }

  // Value of an eased step quantity now.
  _val(k, now) {
    const t = this._tw[k];
    const u = Math.min(1, Math.max(0, (now - t.t0 - t.delay) / t.dur));
    return t.from + (t.to - t.from) * smooth(u);
  }

  // Ease quantity k from where it is now to `to`.
  _tween(k, to, dur = 800, delay = 0) {
    const now = performance.now();
    this._tw[k] = { from: this._val(k, now), to, t0: now, delay, dur };
  }

  _goTo(s) {
    this.step = s;
    this._showStep();
    const T = (k, to, dur, delay) => this._tween(k, to, dur, delay);
    if (s === 0) {
      for (const k of ['transA', 'transT', 'dirA', 'perpA', 'projT', 'projA', 'ghostA', 'steerT']) T(k, 0);
      T('pairA', 1);
    } else if (s === 1) {
      T('pairA', 0.3); T('transA', 1, 200); T('transT', 1, 1200);
    } else if (s === 2) {
      T('transA', 0.35); T('dirA', 1);
    } else if (s === 3) {
      T('transA', 0); T('perpA', 1); T('projT', 1); T('projA', 1);
    } else {
      T('ghostA', 1, 300); T('pairA', 0); T('steerT', 1, 1200);
    }
    this._kick();
  }

  // Redraw every frame until the step quantities settle (the 3D spin redraws on its own).
  _kick() {
    if (this._raf) return;
    const loop = () => {
      this._raf = null;
      const now = performance.now();
      const busy = Object.values(this._tw).some(t => now < t.t0 + t.delay + t.dur);
      if (!this._view.running || !busy) this._view.redraw();
      if (busy) this._raf = requestAnimationFrame(loop);
    };
    this._raf = requestAnimationFrame(loop);
  }

  _draw(st) {
    const S = this._sel;
    if (!S) return;
    const G = this._geom, now = performance.now(), a = k => this._val(k, now);
    const sc = this._sceneAt(st.w2, st.w3);
    const P = p => {
      const [x, y] = project3Dto2D([mul3(p, st.k)], st.angle, st.tilt)[0];
      return [G.innerW / 2 + (x - G.xmid) * G.px, G.H / 2 - (y - G.ymid) * G.px];
    };
    const word = sc.Q.map(P), steered = sc.steered.map(P);
    const steerT = a('steerT'), transT = a('transT'), projT = a('projT');
    const at = word.map((w, i) => lerp2(w, steered[i], steerT));

    S.dots.attr('cx', (d, i) => at[i][0]).attr('cy', (d, i) => at[i][1]);
    S.labels.attr('x', (d, i) => at[i][0]).attr('y', (d, i) => at[i][1] - 8);
    S.ghosts.attr('cx', (d, i) => word[i][0]).attr('cy', (d, i) => word[i][1]);
    S.ghostG.attr('opacity', 0.4 * a('ghostA'));

    S.pairLines
      .attr('x1', d => word[d.from][0]).attr('y1', d => word[d.from][1])
      .attr('x2', d => word[d.to][0]).attr('y2', d => word[d.to][1]);
    S.pairHeads.attr('d', d => arrowHeadPath(...word[d.from], ...word[d.to], 1.5));
    S.pairG.attr('opacity', 0.45 * a('pairA'));

    // Differences slide from their pair to the centroid, turning from green to the arrow color.
    const c = P(sc.c), ends = sc.diffEnds.map(P);
    const t0 = this.pairs.map(d => lerp2(word[d.from], c, transT));
    const t1 = this.pairs.map((d, i) => lerp2(word[d.to], ends[i], transT));
    const transColor = d3.interpolateRgb(COLORS.highlight, COLORS.point)(transT), transW = 2 - 0.5 * transT;
    S.transLines.attr('stroke', transColor).attr('stroke-width', transW)
      .attr('x1', (d, i) => t0[i][0]).attr('y1', (d, i) => t0[i][1])
      .attr('x2', (d, i) => t1[i][0]).attr('y2', (d, i) => t1[i][1]);
    S.transHeads.attr('fill', transColor).attr('d', (d, i) => arrowHeadPath(...t0[i], ...t1[i], transW));
    S.transG.attr('opacity', a('transA') * (1 - 0.55 * transT));

    const ds = P(sc.dirStart), de = P(sc.dirEnd);
    S.dirLine.attr('x1', ds[0]).attr('y1', ds[1]).attr('x2', de[0]).attr('y2', de[1]);
    S.dirHead.attr('d', arrowHeadPath(...ds, ...de, 2.5));
    S.dirG.attr('opacity', 0.9 * a('dirA'));
    S.dirLabel.attr('x', de[0]).attr('y', de[1] - 10).attr('opacity', a('dirA'));

    // Each word's component along the direction grows from the word to its steered position.
    S.projLines
      .attr('x1', (d, i) => word[i][0]).attr('y1', (d, i) => word[i][1])
      .attr('x2', (d, i) => lerp2(word[i], steered[i], projT)[0])
      .attr('y2', (d, i) => lerp2(word[i], steered[i], projT)[1]);
    S.projG.attr('opacity', 0.6 * a('projA'));

    const perpA = a('perpA'), ax = sc.axis.map(P);
    S.axis.attr('x1', ax[0][0]).attr('y1', ax[0][1]).attr('x2', ax[1][0]).attr('y2', ax[1][1])
      .attr('opacity', 0.5 * perpA * (1 - st.w3));
    S.plane.attr('points', sc.plane.map(P).map(q => q.join(',')).join(' '))
      .attr('opacity', perpA * st.w3);
  }

  // Stop the animation loops and observers (rebuilt or removed).
  destroy() {
    this._view.destroy();
    if (this._raf) cancelAnimationFrame(this._raf);
    this._raf = null;
    this._sel = null;
  }

  _switchDims(newDims) {
    if (newDims === 1 || newDims === this.dims) {  // 1D is disabled
      if (this._selector) this._selector.update(this.dims, this.mdsData.variance[this.dims]);
      return;
    }
    this.dims = newDims;
    if (this._selector) this._selector.update(newDims, this.mdsData.variance[newDims]);
    this._sel.svg.style('cursor', newDims === 3 ? 'grab' : null);
    this._view.go(newDims, this._geom);
  }
}

function renderSubspaceAnimation(container, wordData, options = {}) {
  const el = typeof container === 'string' ? document.getElementById(container) : container;
  if (!el) return null;
  return new SubspaceAnimation(el, wordData, options);
}


export { EmbeddingViz, SteeringViz, computeAllMDS, computeAllMDSFromMatrix, renderHero3D, renderSubspaceAnimation };
