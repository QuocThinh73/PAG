// Motivation figure: one handoff under naive async, soft-constrained overlap and PAG, advanced step by step.
// Geometry, colors and annotations follow the paper's Fig. 2 (figures/motivation.py).
(() => {
  const root = document.getElementById("motivation");
  if (!root) return;

  const NS = "http://www.w3.org/2000/svg";
  const BLUE = "#2450D8", RED = "#E32636", GUIDE = "#DCD3F3", GRAY = "#D6D6D6", NEW = "#F9E547";
  const INK = "#3a3a3a", EDGE = "#BDBDBD", NEW_EDGE = "#D4BF1E", ARROW = "#9a9a9a", ROBOT = "#111111";
  const FADED_RED = "#F4A8AF"; // RED blended with white at 0.4: actions never executed

  // previous chunk, one marker per control step k = 0..8 (H = 9)
  const BX = [15.83, 57.77, 102.76, 145.7, 190.69, 237.72, 281.69, 326.65, 368.58];
  const BY = [192.5, 157.85, 127.0, 107.09, 97.13, 91.16, 81.21, 60.47, 33.24];
  const PREV = BX.map((x, k) => [x, BY[k]]);
  const S = 3; // execution horizon: the next chunk starts at k = S
  const D = 3; // inference delay: actions k = S..S+D-1 are committed, the handoff is at k = S+D
  const OLD_T = [515, 21], NEW_T = [515, 215], T_W = 40, T_H = 25;
  const OBSTACLE =
    "M288.503 108.05C294.545 108.941 296.501 107.763 298.323 107.763C298.919 108 308.971 113.137 " +
    "309.562 113.513C311.199 114.917 329.628 122.369 334.882 124.28C337.296 125.212 339.363 " +
    "124.644 341.907 128.547C343.765 131.397 346.362 136.029 347.728 139.348C349.094 142.666 " +
    "349.224 144.612 348.753 147.017C348.283 149.422 347.363 152.23 346.457 153.973C345.15 " +
    "156.486 343.169 160.035 338.442 163.235C333.06 166.879 327.188 170.328 322.164 170.376" +
    "C317.313 170.423 311.329 169.55 305.964 168.968C302.109 168.55 299.845 168.595 298.707 " +
    "169.022C296.198 169.962 292.38 171.926 286.297 175.676C283.879 177.167 280.659 178.643 " +
    "276.249 178.895C272.194 179.126 266.25 179.086 258.708 177.616C254.817 176.858 250.84 " +
    "175.857 247.835 174.665C242.542 172.565 238.779 170.752 235.916 168.863C230.613 165.363 " +
    "227.586 164.06 224.894 160.847C221.289 156.545 218.57 152.922 218.424 151.131C218.294 " +
    "149.545 218.352 148.49 219.091 147.528C221.71 144.115 223.516 142.746 223.674 140.979" +
    "C223.804 139.53 222.17 134.742 220.779 128.277C219.998 124.647 217.581 121.529 216.844 " +
    "117.714C216.066 113.692 215.412 110.304 216.855 108.276C217.121 107.902 217.496 107.68 " +
    "218.107 107.577C219.482 107.344 224.563 107.127 231.046 107.533C235.501 107.813 238.214 " +
    "107.324 243.061 106.212C252.417 104.067 255.1 103.65 257.594 102.99C259.894 102.383 " +
    "266.698 100.731 275.208 103.803C281.167 105.954 285.719 107.639 288.503 108.05Z";
  // spans the revisable overlap in the soft-constrained panel (drawn shifted by -614, -4)
  const BRACE = [
    "M892 98.3511C892 98.3511 899.588 102.635 906.723 99.4583C913.858 96.2815 934.51 86.2 " +
      "940.881 86.4395C947.252 86.679 949.82 91.7642 949.82 91.7642",
    "M993.86 53C993.86 53 991.967 61.5056 984.831 64.6824C977.696 67.8592 956.385 76.4607 " +
      "952.3 81.3554C948.216 86.25 950.276 91.5609 950.276 91.5609",
  ];
  const xy = (xs, ys) => xs.map((x, i) => [x, ys[i]]);
  // new chunk: a start point without marker, then markers for k = S..S+8
  const PANELS = [
    {
      key: "naive", title: "(a) Naive async", note: ["Boundary", "discontinuity"], noteAt: [358, 112],
      guide: "none", start: [109.3, 127.1],
      next: xy([147.65, 190.65, 238.65, 281.65, 327.65, 368.65, 409.65, 451.65, 494.35],
        [147.47, 166.47, 179.47, 190.47, 201.47, 207.47, 212.47, 220.47, 227.53]),
    },
    {
      key: "soft", title: "(b) Soft-constrained overlap", note: ["Old plan limits", "adaptation"], noteAt: [358, 112],
      guide: "overlap", start: [109.0, 132.0],
      next: xy([145.65, 190.65, 237.65, 282.65, 326.65, 368.65, 413.65, 453.65, 494.65],
        [117.47, 107.47, 102.47, 85.47, 67.47, 45.47, 53.47, 73.47, 102.47]),
    },
    {
      key: "ours", title: "(c) PAG (ours)", note: ["Consistent prefix,", "adaptive suffix"], noteAt: [150, 188],
      guide: "prefix", start: [109.0, 125.0],
      next: xy([145.65, 190.65, 237.65, 281.93, 326.65, 368.65, 404.65, 439.65, 477.65],
        [110.47, 100.47, 96.47, 98.0, 110.47, 133.47, 157.47, 182.47, 212.47]),
    },
  ];
  const H = PREV.length;

  // timeline in ms; each click plays one segment and stops at the next step
  const STEP = 500; // one control step
  const MOVE = 1000; // the target moves
  const FADE = 400; // something appears
  const T1 = (S - 1) * STEP; // the robot executes actions 1..S-1 of the previous chunk
  const T2 = T1 + MOVE; // the target moves
  const T3 = T2 + FADE; // inference is triggered
  const T4 = T3 + D * STEP; // the robot executes the committed actions during inference
  const T5 = T4 + FADE; // the new chunk arrives
  const T6 = T5 + (H - D) * STEP; // the robot executes the new chunk
  const STOPS = [0, T1, T2, T3, T4, T5, T6];
  const CAPTIONS = [
    "The robot (black) executes the previous chunk (blue), planned toward the target (yellow). " +
      "In asynchronous execution, the next chunk is inferred while the current one is still being executed.",
    `The robot executes the first <i>s</i> = ${S} actions of the previous chunk, one per control step. ` +
      "Then it requests the next chunk.",
    "The target moves. The rest of the previous chunk still heads to the old target (gray).",
    `The robot triggers inference, which takes <i>d</i> = ${D} control steps. ` +
      "The next <i>d</i> actions of the previous chunk are <b>committed</b>: they run before the new chunk arrives. " +
      "(b) guides the new chunk toward the prefix and the revisable suffix, PAG only toward the prefix.",
    `During inference, the robot keeps executing the <i>d</i> = ${D} committed actions.`,
    `The new chunk (red) arrives. Its first <i>d</i> = ${D} actions (faded) cover steps that are already executed, so they are skipped.`,
    "The robot switches to the new chunk. (a) Naive async jumps at the handoff. " +
      "(b) Guidance on the revisable suffix keeps the outdated plan, so the chunk misses the new target. " +
      "(c) PAG keeps the committed prefix and adapts the suffix to the new target.",
  ];

  const clamp = (x) => Math.min(Math.max(x, 0), 1);
  const smooth = (x) => x * x * (3 - 2 * x);
  const stepwise = (x) => Math.floor(x) + smooth(x - Math.floor(x)); // ease each control step
  const lerp = (a, b, w) => [a[0] + (b[0] - a[0]) * w, a[1] + (b[1] - a[1]) * w];
  const mid = (a, b) => lerp(a, b, 0.5);
  // smooth curve through points p[a..b] (Catmull-Rom as cubic Bezier)
  const curve = (p, a = 0, b = p.length - 1) => {
    let d = `M${p[a]}`;
    for (let i = a; i < b; i++) {
      const p0 = p[Math.max(i - 1, 0)], p1 = p[i], p2 = p[i + 1], p3 = p[Math.min(i + 2, p.length - 1)];
      const c1 = [p1[0] + (p2[0] - p0[0]) / 6, p1[1] + (p2[1] - p0[1]) / 6];
      const c2 = [p2[0] - (p3[0] - p1[0]) / 6, p2[1] - (p3[1] - p1[1]) / 6];
      d += ` C${c1} ${c2} ${p2}`;
    }
    return d;
  };
  const el = (parent, tag, attrs = {}) => {
    const e = document.createElementNS(NS, tag);
    for (const k in attrs) e.setAttribute(k, attrs[k]);
    parent.appendChild(e);
    return e;
  };
  const markers = (parent, points, color) =>
    points.forEach(([cx, cy]) => el(parent, "circle", { cx, cy, r: 6.6, fill: color, stroke: "#fff", "stroke-width": 1.4 }));
  const arrowHead = (defs, id, color) => {
    const m = el(defs, "marker", { id, viewBox: "0 0 10 10", refX: 9, refY: 5, markerWidth: 6, markerHeight: 6, orient: "auto" });
    el(m, "path", { d: "M0,0 L10,5 L0,10 Z", fill: color });
  };

  const swatch = (inner) => `<svg width="30" height="14" aria-hidden="true">${inner}</svg>`;
  const lineSwatch = (c) =>
    swatch(`<line x1="2" y1="7" x2="28" y2="7" stroke="${c}" stroke-width="2"/><circle cx="15" cy="7" r="4" fill="${c}" stroke="#fff"/>`);
  const boxSwatch = (fill, stroke = "none") =>
    swatch(`<rect x="3" y="1.5" width="24" height="11" rx="3" fill="${fill}" stroke="${stroke}"/>`);
  root.innerHTML = `
    <div class="motivation-legend">
      <span>${swatch(`<circle cx="15" cy="7" r="5.5" fill="${ROBOT}"/>`)}Robot</span>
      <span>${lineSwatch(BLUE)}Previous chunk</span>
      <span>${lineSwatch(RED)}Newly generated chunk</span>
      <span>${boxSwatch(GUIDE)}Committed prefix</span>
      <span>${swatch(`<defs><linearGradient id="motivation-legend-fade"><stop offset="0" stop-color="${GUIDE}"/>` +
        `<stop offset="1" stop-color="${GUIDE}" stop-opacity="0.12"/></linearGradient></defs>` +
        `<rect x="3" y="1.5" width="24" height="11" fill="url(#motivation-legend-fade)"/>`)}Revisable suffix</span>
      <span>${boxSwatch(GRAY, EDGE)}Old target</span>
      <span>${boxSwatch(NEW, NEW_EDGE)}New target</span>
    </div>
    <div class="motivation-panels"></div>
    <p class="motivation-caption" aria-live="polite"></p>
    <div class="motivation-controls">
      <button class="button is-small is-rounded motivation-back" type="button">Back</button>
      <span class="motivation-counter"></span>
      <button class="button is-small is-rounded is-dark motivation-next" type="button">Next</button>
    </div>`;
  const panelsDiv = root.querySelector(".motivation-panels");
  const caption = root.querySelector(".motivation-caption");
  const counter = root.querySelector(".motivation-counter");
  const back = root.querySelector(".motivation-back");
  const next = root.querySelector(".motivation-next");

  const views = PANELS.map((p) => {
    const fig = document.createElement("div");
    fig.className = "motivation-panel";
    panelsDiv.appendChild(fig);
    const svg = el(fig, "svg", { viewBox: "0 14 565 236", role: "img", "aria-label": `${p.title}: ${p.note.join(" ").toLowerCase()}.` });
    const title = document.createElement("div");
    title.className = "motivation-title";
    title.textContent = p.title;
    fig.appendChild(title);

    const defs = el(svg, "defs");
    arrowHead(defs, `motivation-ink-${p.key}`, INK);
    arrowHead(defs, `motivation-gray-${p.key}`, ARROW);
    const red = [p.start, ...p.next]; // red[i + 1] is the action at k = S + i
    const from = PREV[S + D - 1], to = p.next[D]; // last old and first new executed action

    // guidance band along the middle of the previous and the new chunk, shown once inference is triggered
    const inference = el(svg, "g");
    const band = PREV.slice(S).map((q, i) => mid(q, p.next[i]));
    const bandAttrs = { fill: "none", "stroke-width": 30, "stroke-linejoin": "round" };
    if (p.guide === "overlap") {
      const g = el(defs, "linearGradient", {
        id: `motivation-fade-${p.key}`, gradientUnits: "userSpaceOnUse", x1: band[D - 1][0], x2: band.at(-1)[0], y1: 0, y2: 0,
      });
      el(g, "stop", { offset: 0, "stop-color": GUIDE });
      el(g, "stop", { offset: 1, "stop-color": GUIDE, "stop-opacity": 0.12 });
      el(inference, "path", { d: curve(band, D - 1), ...bandAttrs, stroke: `url(#motivation-fade-${p.key})` });
    }
    if (p.guide !== "none") el(inference, "path", { d: curve(band, 0, D - 1), ...bandAttrs, stroke: GUIDE, "stroke-linecap": "round" });
    el(inference, "circle", {
      cx: PREV[S - 1][0], cy: PREV[S - 1][1], r: 15, fill: "none", stroke: ARROW, "stroke-width": 2, "stroke-dasharray": "4 3",
    });

    el(svg, "path", { d: OBSTACLE, fill: GRAY, stroke: EDGE, "stroke-width": 1.4 });
    el(svg, "rect", { x: OLD_T[0], y: OLD_T[1], width: T_W, height: T_H, rx: 5, fill: GRAY, stroke: EDGE, "stroke-width": 1.7 });
    const targetArrow = el(svg, "line", {
      x1: OLD_T[0] + T_W / 2, y1: OLD_T[1] + T_H + 3, x2: NEW_T[0] + T_W / 2, y2: NEW_T[1] - 3,
      stroke: ARROW, "stroke-width": 2.4, "marker-end": `url(#motivation-gray-${p.key})`,
    });
    const target = el(svg, "rect", { x: OLD_T[0], width: T_W, height: T_H, rx: 5, fill: NEW, stroke: NEW_EDGE, "stroke-width": 1.7 });

    // previous chunk: executed part, and the part after the handoff that is never executed
    const prevSuffix = el(svg, "g");
    el(prevSuffix, "path", { d: curve(PREV, S + D - 1), fill: "none", stroke: BLUE, "stroke-width": 3 });
    markers(prevSuffix, PREV.slice(S + D), BLUE);
    const prevPrefix = el(svg, "g");
    el(prevPrefix, "path", { d: curve(PREV, 0, S + D - 1), fill: "none", stroke: BLUE, "stroke-width": 3 });
    markers(prevPrefix, PREV.slice(0, S + D), BLUE);

    // new chunk: the committed steps (skipped, faded) and the executed suffix
    const nextChunk = el(svg, "g");
    el(nextChunk, "path", { d: curve(red, 0, D + 1), fill: "none", stroke: FADED_RED, "stroke-width": 3 });
    el(nextChunk, "path", { d: curve(red, D + 1), fill: "none", stroke: RED, "stroke-width": 3 });
    markers(nextChunk, p.next.slice(0, D), FADED_RED);
    markers(nextChunk, p.next.slice(D), RED);

    // handoff from the last committed action to the first new one, blue to red
    const g = el(defs, "linearGradient", {
      id: `motivation-handoff-${p.key}`, gradientUnits: "userSpaceOnUse", x1: from[0], y1: from[1], x2: to[0], y2: to[1],
    });
    el(g, "stop", { offset: 0, "stop-color": BLUE });
    el(g, "stop", { offset: 1, "stop-color": RED });
    const len = Math.hypot(to[0] - from[0], to[1] - from[1]);
    const [a, b] = [lerp(from, to, 8 / len), lerp(from, to, 1 - 8 / len)]; // stop at the marker edges
    const handoff = el(svg, "line", {
      x1: a[0], y1: a[1], x2: b[0], y2: b[1], stroke: `url(#motivation-handoff-${p.key})`, "stroke-width": 3.3,
      ...(p.key === "naive" ? { "stroke-dasharray": "5 3.5" } : {}),
    });

    const robot = el(svg, "circle", { r: 9.5, fill: ROBOT, stroke: "#fff", "stroke-width": 2.5 });

    // inference status
    const badge = el(svg, "g", { transform: "translate(10, 22)" });
    el(badge, "rect", { width: 214, height: 48, rx: 8, fill: "#f8f9fa", stroke: "#dee2e6", "stroke-width": 1.5 });
    const status = el(badge, "text", { x: 12, y: 22, "font-size": 19, fill: "#495057" });
    el(badge, "rect", { x: 12, y: 32, width: 190, height: 6, rx: 3, fill: "#dee2e6" });
    const progress = el(badge, "rect", { x: 12, y: 32, height: 6, rx: 3, fill: ROBOT });

    // annotation as in the paper
    const note = el(svg, "g");
    const text = el(note, "text", { x: p.noteAt[0], y: p.noteAt[1] + 20, "font-size": 24, fill: INK });
    p.note.forEach((line, i) => {
      const span = el(text, "tspan", { x: p.noteAt[0], dy: i ? 29 : 0 });
      span.textContent = line;
    });
    if (p.key === "naive") {
      const tip = lerp(from, to, 0.4);
      const start = [p.noteAt[0] - 4, p.noteAt[1] + 17];
      el(note, "path", {
        d: `M${start} Q${(start[0] + tip[0]) / 2},${start[1] - 22} ${tip}`,
        fill: "none", stroke: INK, "stroke-width": 2, "marker-end": `url(#motivation-ink-${p.key})`,
      });
    }
    if (p.key === "soft") {
      const brace = el(note, "g", { transform: "translate(-614, -4)" });
      BRACE.forEach((d) => el(brace, "path", { d, fill: "none", stroke: INK, "stroke-width": 2 }));
    }

    return {
      target, targetArrow, inference, prevSuffix, nextChunk, handoff, robot, badge, status, progress, note,
      path: PREV.slice(0, S + D).concat(p.next.slice(D)),
      noteAt: p.key === "naive" ? T5 : T6 - STEP,
    };
  });

  function render(t) {
    const moved = smooth(clamp((t - T1) / MOVE));
    const triggered = clamp((t - T2) / FADE);
    const arrived = clamp((t - T4) / FADE);
    const switched = clamp((t - T5) / FADE);
    let u = S - 1;
    if (t < T1) u = stepwise(t / STEP);
    else if (t >= T5) u = S + D - 1 + stepwise((t - T5) / STEP);
    else if (t >= T4) u = S + D - 1;
    else if (t >= T3) u = S - 1 + stepwise((t - T3) / STEP);

    for (const v of views) {
      v.target.setAttribute("y", OLD_T[1] + (NEW_T[1] - OLD_T[1]) * moved);
      v.targetArrow.setAttribute("opacity", clamp((t - T1 - MOVE + FADE) / FADE));
      v.inference.setAttribute("opacity", triggered);
      v.prevSuffix.setAttribute("opacity", 1 - 0.6 * switched);
      v.nextChunk.setAttribute("opacity", arrived);
      v.handoff.setAttribute("opacity", switched);

      v.badge.setAttribute("opacity", triggered * (1 - switched));
      v.status.textContent = t >= T4 ? "New chunk ready" : `Inferring (d = ${D} steps)`;
      v.progress.setAttribute("width", 190 * clamp((t - T3) / (T4 - T3)));

      const i = Math.min(Math.floor(u), v.path.length - 1);
      const [x, y] = i + 1 < v.path.length ? lerp(v.path[i], v.path[i + 1], u - i) : v.path[i];
      v.robot.setAttribute("cx", x);
      v.robot.setAttribute("cy", y);
      v.note.setAttribute("opacity", clamp((t - v.noteAt) / FADE));
    }
  }

  const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const last = STOPS.length - 1;
  let step = 0;
  let t = 0;
  let frame = null;
  function goTo(s, animate) {
    step = s;
    caption.innerHTML = CAPTIONS[s];
    counter.textContent = `Step ${s} / ${last}`;
    back.disabled = s === 0;
    next.textContent = s === last ? "Restart" : "Next";
    cancelAnimationFrame(frame);
    const to = STOPS[s];
    if (!animate || reduceMotion) {
      t = to;
      render(t);
      return;
    }
    const from = t;
    const start = performance.now();
    const tick = (now) => {
      t = Math.min(from + (now - start), to);
      render(t);
      if (t < to) frame = requestAnimationFrame(tick);
    };
    frame = requestAnimationFrame(tick);
  }
  next.addEventListener("click", () => (step === last ? goTo(0, false) : goTo(step + 1, true)));
  back.addEventListener("click", () => goTo(step - 1, false));
  goTo(0, false);
})();
