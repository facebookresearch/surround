(() => {
  'use strict';
  const mount = document.getElementById('overview-fig');
  if (!mount) return;
  const IMG = (document.currentScript?.getAttribute('src') ?? 'assets/js/overview-fig.js').replace(/js\/overview-fig\.js(\?.*)?$/, '') + 'img/overview/';
  const reduce = matchMedia('(prefers-reduced-motion: reduce)');
  const C = {
    pref: '#78B487', prefDark: '#3C8250', vid: '#87A5DC', vidDark: '#4264AA', text: '#E97132',
    dit: '#DEDAEA', student: '#F4BECD', panel1: '#F2EEFA', strip1: '#DED6F0', panel2: '#FBEEF4', strip2: '#F2D4E0',
  };

  const PARTS = {
    inputs: ['Input views', 'One or more unordered perspective photos of the scene. Each input view is encoded on its own as one clean (t = 0) latent frame and placed before the video tokens.', ['inputs', 'recon'], ['recon', 'prefix']],
    recon: ['3D reconstruction', 'A feed-forward 3D reconstruction model recovers a point cloud and the poses of the input views. The 6-DoF camera path is set in the same frame.', ['inputs', 'recon'], ['recon']],
    render: ['Panoramic renders', 'The point cloud is rendered into an equirectangular panorama at every pose on the path, providing the camera motion and the coarse scene layout.', ['recon', 'render', 'video'], ['render']],
    video: ['Video tokens', 'The VAE encodes the renders, which will be concatenated with the noisy video tokens.', ['render', 'video', 'dit'], ['encode', 'ditIn']],
    text: ['Text prompt', 'A caption describing the scene, here “a 360 video of a modern office…”.', ['text', 'dit'], ['ditIn']],
    dit: ['DiT', 'A pretrained video diffusion transformer, fine-tuned on 360° videos with flow matching. The loss covers only the video tokens.', ['text', 'inputs', 'video', 'dit', 'discard', 'output'], ['ditIn', 'ditOut']],
    discard: ['Discarded outputs', 'The outputs at the view-prefix positions are dropped. Only the video tokens are decoded.', ['inputs', 'dit', 'discard'], ['ditOut']],
    output: ['Generated 360° video', 'The VAE decodes the denoised tokens into equirectangular frames along the camera path.', ['dit', 'output'], ['ditOut', 'decode']],
    distill: ['Distillation', 'The bidirectional model is the teacher. A causal student is trained on its own chunk-by-chunk rollouts with Self Forcing and DMD.', ['dit', 'distill', 'student'], ['distill']],
    cache: ['Cached context', 'Each chunk attends to a fixed-size KV cache: the text prompt, the view prefix, the first chunk (an attention sink) and the previous chunk.', ['cache', 'student', 'chunk'], []],
    student: ['Causal few-step student', 'Initialized from the bidirectional model, with block-causal attention. Each chunk is also conditioned on its own panoramic renders.', ['distill', 'cache', 'student', 'chunk'], []],
    chunk: ['Chunk k', 'Each chunk takes 4 denoising steps. It then replaces the previous chunk in the cache, and the student moves on to the next chunk.', ['cache', 'student', 'chunk'], []],
  };
  const STREAM = new Set(['cache', 'student', 'chunk']);
  const HINT = 'Hover or tap the figure for details';

  const route = pts => pts.map((p, i) => `${i ? 'L' : 'M'}${p[0]},${p[1]}`).join(' ');
  const edge = (key, pts, cls = '') => `<path class="ovf-edge ${cls}" data-route="${key}" d="${route(pts)}" marker-end="url(#ovf-arrow)"/>`;
  const img = (x, y, w, h, src, stroke) => `<image href="${IMG}${src}.jpg" x="${x}" y="${y}" width="${w}" height="${h}" preserveAspectRatio="xMidYMid slice"/>` +
    (stroke ? `<rect x="${x}" y="${y}" width="${w}" height="${h}" fill="none" stroke="${stroke}" stroke-width="4.5"/>` : '');
  const tok = (x, y, fill) => `<rect class="ovf-tok" x="${x}" y="${y}" width="30" height="30" fill="${fill}"/>`;
  const vdots = (x, y) => [0, 11, 22].map(d => `<circle cx="${x}" cy="${y + d}" r="2.6" fill="#1c1b1a"/>`).join('');
  const hit = (x, y, w, h) => `<rect class="ovf-hit" x="${x}" y="${y}" width="${w}" height="${h}" rx="10"/>`;
  const part = (key, body) => `<g data-part="${key}" tabindex="0" role="button" aria-label="${PARTS[key][0]}">${body}</g>`;
  const label = (x, y, s, extra = '') => `<text x="${x}" y="${y}" text-anchor="middle" ${extra}>${s}</text>`;
  const strip = (y, h, fill) => `<path d="M50,${y}H28A18,18 0 0 0 10,${y + 18}V${y + h - 18}A18,18 0 0 0 28,${y + h}H50Z" fill="${fill}"/>`;
  const k = '<tspan font-style="italic">k</tspan>';
  const tag = (x, y, s, cls) => `<g class="ovf-tagg ${cls}" transform="translate(${x} ${y}) rotate(-90)"><rect x="-90" y="-18" width="180" height="36" rx="18"/>` +
    `<text class="ovf-tag" x="0" y="1" text-anchor="middle" dominant-baseline="central">${s}</text></g>`;

  const svg = `
<svg class="ovf-svg" viewBox="0 0 2000 730" role="group" aria-label="Overview of Surround. Stage 1: input views are reconstructed into 3D points, rendered into panoramas along the camera path and encoded as video tokens; the input views are also encoded individually as a clean view prefix; the DiT generates the 360° video. Stage 2: the model is distilled into a causal few-step student that generates chunk by chunk from a fixed-size cache.">
  <defs>
    <marker id="ovf-arrow" viewBox="0 0 10 10" refX="9.6" refY="5" markerWidth="6.6" markerHeight="6.6" orient="auto"><path d="M0,0.6 L10,5 L0,9.4 L2.6,5Z" fill="#404040"/></marker>
    <marker id="ovf-arrow-b" viewBox="0 0 10 10" refX="9.6" refY="5" markerWidth="6.6" markerHeight="6.6" orient="auto"><path d="M0,0.6 L10,5 L0,9.4 L2.6,5Z" fill="${C.vidDark}"/></marker>
    <pattern id="ovf-hatch" width="9" height="9" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><rect width="9" height="9" fill="${C.pref}"/><rect width="3.2" height="9" fill="#fff" opacity=".85"/></pattern>
  </defs>

  <rect x="10" y="4" width="1986" height="518" rx="18" fill="${C.panel1}"/>
  ${tag(32, 263, 'STAGE 1 · BIDIRECTIONAL', 's1')}
  <rect x="10" y="536" width="1986" height="186" rx="18" fill="${C.panel2}"/>
  ${tag(32, 629, 'STAGE 2', 's2')}
  <text x="68" y="611">Distillation into a causal</text><text x="68" y="645">student for streaming</text>

  ${part('inputs', `${hit(150, 14, 1110, 40)}${hit(1100, 14, 160, 230)}
    ${edge('prefix', [[160, 101], [160, 37], [1113, 37], [1113, 182], [1213, 182]])}
    <text class="ovf-halo" x="672" y="37" text-anchor="middle" dominant-baseline="central" fill="${C.prefDark}">individually encoded as <tspan font-style="italic">view prefix</tspan></text>
    <text class="ovf-small" x="1160" y="171" text-anchor="middle" fill="#5e9f6f"><tspan font-style="italic">t</tspan> = 0</text>
    <text class="ovf-small" x="1160" y="200" text-anchor="middle" fill="#5e9f6f">(clean)</text>
    ${tok(1217, 132, C.pref)}${tok(1217, 168, C.pref)}${tok(1217, 204, C.pref)}`)}

  ${part('inputs', `${hit(48, 95, 224, 410)}
    ${img(58, 103, 204, 118, 'in_0', C.pref)}${img(58, 226, 204, 118, 'in_1', C.pref)}${img(58, 349, 204, 118, 'in_2', C.pref)}
    ${label(160, 499, 'Input views')}`)}

  ${part('recon', `${hit(272, 100, 432, 410)}
    ${edge('recon', [[276, 283], [391, 283]])}${label(333, 263, '3D recon')}
    ${img(405, 107, 290, 356, 'points')}${label(550, 499, '3D points &amp; camera path')}`)}

  ${part('render', `${hit(700, 66, 368, 444)}
    ${edge('render', [[702, 292], [816, 292]])}${label(758, 272, 'render')}
    ${img(830, 76, 224, 112, 'render_0', C.vid)}${img(830, 198, 224, 112, 'render_1', C.vid)}${img(830, 352, 224, 112, 'render_2', C.vid)}
    ${vdots(942, 321)}${label(942, 499, 'Panoramic renders')}`)}

  ${part('text', `${hit(1140, 0, 190, 118)}
    <text class="ovf-prompt" x="1238" y="27" text-anchor="middle">“a 360 video of a</text>
    <text class="ovf-prompt" x="1238" y="57" text-anchor="middle">modern office…”</text>
    ${tok(1217, 80, C.text)}`)}

  ${part('video', `${hit(1072, 250, 192, 240)}
    ${edge('encode', [[1076, 372], [1191, 372]])}${label(1132, 352, 'encode')}
    ${[270, 306, 342, 378, 414, 450].map(y => tok(1217, y, C.vid)).join('')}`)}
  <rect class="ovf-dash" x="1207" y="70" width="50" height="418" rx="8"/>

  ${part('dit', `${hit(1262, 125, 274, 324)}
    ${edge('ditIn', [[1268, 295], [1322, 295]])}
    <rect x="1333" y="131" width="145" height="311" rx="26" fill="${C.dit}"/>
    <text class="ovf-dit" x="1405.5" y="292" text-anchor="middle" dominant-baseline="central">DiT</text>
    ${edge('ditOut', [[1487, 295], [1531, 295]])}`)}

  ${part('discard', `${hit(1490, 110, 160, 140)}
    <rect class="ovf-dash" x="1544" y="120" width="50" height="123" rx="8"/>
    ${[131, 167, 203].map(y => tok(1554, y, 'url(#ovf-hatch)')).join('')}
    <g transform="translate(1572 182) rotate(-55)"><rect x="-92" y="-21" width="184" height="42" fill="#fff" opacity=".8"/>
      <text class="ovf-discard" x="0" y="1" text-anchor="middle" dominant-baseline="central">discard</text></g>`)}

  ${part('output', `${hit(1540, 248, 66, 245)}${hit(1600, 70, 392, 440)}
    <rect class="ovf-dash" x="1544" y="252" width="50" height="236" rx="8"/>
    ${[263, 299, 335, 371, 407, 443].map(y => tok(1554, y, C.vidDark)).join('')}
    ${edge('decode', [[1607, 372], [1721, 372]])}${label(1662, 352, 'decode')}
    ${img(1745, 78, 218, 109, 'gen_0', C.vidDark)}${img(1745, 200, 218, 109, 'gen_1', C.vidDark)}${img(1745, 354, 218, 109, 'gen_2', C.vidDark)}
    ${vdots(1854, 322)}${label(1851, 499, 'Generated 360° video')}`)}

  ${part('distill', `${hit(1385, 446, 190, 112)}
    ${edge('distill', [[1405, 442], [1405, 560]])}
    ${label(1490, 516, 'Self-Forcing')}${label(1490, 549, '+ DMD')}`)}

  ${part('cache', `${hit(395, 576, 862, 120)}
    <rect class="ovf-dash" x="405" y="584" width="842" height="76" rx="14"/>
    <rect x="425" y="598" width="174" height="48" rx="7" fill="${C.text}"/>${label(512, 623, 'text tokens', 'dominant-baseline="central"')}
    <rect x="609" y="598" width="190" height="48" rx="7" fill="${C.pref}"/>${label(704, 623, 'view prefix', 'dominant-baseline="central"')}
    <rect x="810" y="598" width="210" height="48" rx="7" fill="${C.vid}"/>${label(915, 623, 'chunk 0 (sink)', 'dominant-baseline="central"')}
    <rect class="ovf-slot" x="1034" y="598" width="196" height="48" rx="7" fill="${C.vid}"/>
    <text class="ovf-prev" x="1132" y="623" text-anchor="middle" dominant-baseline="central">chunk ${k} − 1</text>
    <text class="ovf-muted" x="826" y="690" text-anchor="middle">cached context</text>`)}

  ${part('student', `${hit(1252, 556, 236, 134)}
    ${edge('cacheArrow', [[1254, 622], [1324, 622]])}
    <rect class="ovf-student" x="1333" y="563" width="145" height="119" rx="16" fill="${C.student}"/>
    ${label(1405.5, 595, 'causal', 'dominant-baseline="central"')}${label(1405.5, 624, 'few-step', 'dominant-baseline="central"')}${label(1405.5, 653, 'student', 'dominant-baseline="central"')}`)}

  ${part('chunk', `${hit(1480, 572, 270, 96)}
    ${edge('steps', [[1480, 622], [1593, 622]])}<text class="ovf-steps" x="1536" y="602" text-anchor="middle">4 steps</text>
    <g class="ovf-cur"><rect x="1604" y="598" width="138" height="48" rx="7" fill="${C.vidDark}"/>
      <text class="ovf-curtext" x="1673" y="623" text-anchor="middle" dominant-baseline="central" fill="#fff">chunk ${k}</text></g>
    <path class="ovf-ret" data-route="ret" d="${route([[1673, 650], [1673, 704], [1132, 704], [1132, 664]])}" marker-end="url(#ovf-arrow-b)"/>`)}

  <g class="ovf-dots" aria-hidden="true"></g>
</svg>`;

  mount.innerHTML = `<p class="ovf-swipe">Swipe sideways to see the whole figure.</p><div class="ovf-scroll">${svg}</div>
    <div class="ovf-chip" aria-hidden="true"><svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="m4 3 7.6 17 1.6-6 6-1.6L4 3Z"/></svg>${HINT}</div>
    <div class="ovf-tip" role="status" aria-live="polite" hidden><p class="ovf-desc"></p></div>`;

  const root = mount.querySelector('.ovf-svg');
  root.querySelectorAll('.ovf-tagg').forEach(g => {
    const w = g.querySelector('text').getComputedTextLength() + 36, r = g.querySelector('rect');
    if (w > 36) { r.setAttribute('x', -w / 2); r.setAttribute('width', w); }
  });
  const $ = s => root.querySelector(s);
  const desc = mount.querySelector('.ovf-desc'), tip = mount.querySelector('.ovf-tip'), chip = mount.querySelector('.ovf-chip');
  const dotsG = $('.ovf-dots');
  const routes = Object.fromEntries([...root.querySelectorAll('[data-route]')].map(p => [p.dataset.route, p]));
  const prev = $('.ovf-prev'), cur = $('.ovf-cur'), curText = $('.ovf-curtext'), steps = $('.ovf-steps');
  const slot = $('.ovf-slot'), studentRect = $('.ovf-student'), ret = $('.ovf-ret');
  const setDesc = key => {
    chip.classList.toggle('dim', Boolean(key));
    if (!key) { tip.hidden = true; return; }
    desc.innerHTML = `<b>${PARTS[key][0].replace(/ k$/, ' <i>k</i>')}.</b> ${PARTS[key][1]}`;
    tip.hidden = false;
  };
  // the description is a small tooltip next to the pointer (or under the focused part), kept inside the figure's width
  function placeTip(cx, cy) {
    if (tip.hidden) return;
    const fr = mount.getBoundingClientRect(), tw = tip.offsetWidth, th = tip.offsetHeight;
    let x = cx - fr.left + 16, y = cy - fr.top + 20;
    if (x + tw > fr.width - 4) x = cx - fr.left - tw - 16;
    x = Math.max(4, Math.min(x, fr.width - tw - 4));
    if (y + th > fr.height + 40) y = cy - fr.top - th - 14;
    tip.style.transform = `translate(${Math.round(x)}px, ${Math.round(y)}px)`;
  }
  function placeAtPart(key) {
    const rs = [...root.querySelectorAll(`[data-part="${key}"]`)].map(g => g.getBoundingClientRect());
    if (!rs.length) return;
    const l = Math.min(...rs.map(r => r.left)), r = Math.max(...rs.map(r => r.right)), b = Math.max(...rs.map(r => r.bottom));
    placeTip((l + r) / 2 - tip.offsetWidth / 2 - 16, b - 12);
  }

  const live = new Set();
  const ease = p => p < 0.5 ? 2 * p * p : 1 - (-2 * p + 2) ** 2 / 2;
  function dot(key, delay = 0) {
    const path = routes[key];
    if (!path || reduce.matches) return Promise.resolve();
    return new Promise(done => {
      const len = path.getTotalLength(), ms = 380 + len * 0.55;
      const c = document.createElementNS('http://www.w3.org/2000/svg', 'circle');
      c.setAttribute('r', '6.5'); c.setAttribute('class', 'ovf-dot'); c.style.opacity = '0';
      const item = { c, done, stop: false }; live.add(item); dotsG.append(c);
      let t0;
      const step = now => {
        if (item.stop) return;
        t0 ??= now + delay;
        const p = Math.max(0, Math.min(1, (now - t0) / ms));
        const pt = path.getPointAtLength(len * ease(p));
        c.setAttribute('cx', pt.x); c.setAttribute('cy', pt.y); c.style.opacity = now < t0 ? '0' : '1';
        if (p < 1) requestAnimationFrame(step); else { c.remove(); live.delete(item); done(); }
      };
      requestAnimationFrame(step);
    });
  }
  function clearDots() { for (const item of live) { item.stop = true; item.c.remove(); item.done(); } live.clear(); }

  let stream = null;
  const wait = (ms, token) => new Promise(r => setTimeout(r, ms)).then(() => { if (token.stop) throw token; });
  const chunkLabel = n => `chunk ${n}`;
  async function streamLoop(token) {
    let n = 2;
    try {
      for (;;) {
        prev.textContent = chunkLabel(n - 1); curText.textContent = chunkLabel(n);
        cur.style.opacity = '0.18'; steps.textContent = '4 steps';
        await dot('cacheArrow'); if (token.stop) throw token;
        for (let s = 1; s <= 4; s++) {
          steps.textContent = `step ${s} / 4`; studentRect.classList.add('ovf-tick');
          await wait(150, token); studentRect.classList.remove('ovf-tick'); await wait(170, token);
        }
        await dot('steps'); if (token.stop) throw token;
        cur.style.opacity = '1'; steps.textContent = '4 steps';
        await wait(450, token);
        ret.classList.add('on'); await dot('ret'); if (token.stop) throw token;
        prev.textContent = chunkLabel(n); slot.classList.add('ovf-flash');
        await wait(60, token); slot.classList.remove('ovf-flash'); ret.classList.remove('on');
        await wait(650, token);
        n = n >= 9 ? 2 : n + 1;
      }
    } catch (e) { if (e !== token) throw e; }
  }
  function startStream() {
    if (stream || reduce.matches) return;
    stream = { stop: false }; streamLoop(stream);
  }
  function stopStream() {
    if (!stream) return;
    stream.stop = true; stream = null;
    prev.innerHTML = `chunk ${k} − 1`; curText.innerHTML = `chunk ${k}`; steps.textContent = '4 steps';
    cur.style.opacity = ''; ret.classList.remove('on'); studentRect.classList.remove('ovf-tick');
  }

  let active = null, pinned = null;
  function activate(key) {
    if (key === active) return;
    const was = active; active = key;
    root.classList.toggle('is-focus', Boolean(key));
    root.querySelectorAll('[data-part]').forEach(g => g.classList.toggle('on', Boolean(key) && PARTS[key][2].includes(g.dataset.part)));
    setDesc(key);
    const streaming = key && STREAM.has(key);
    if (!streaming || !(was && STREAM.has(was))) { clearDots(); stopStream(); }
    if (!key) return;
    if (streaming) startStream(); else PARTS[key][3].forEach((r, i) => dot(r, i * 120));
  }
  const partOf = el => el?.closest?.('[data-part]')?.dataset.part ?? null;
  root.addEventListener('pointermove', e => {
    if (e.pointerType === 'touch') return;
    if (!pinned) activate(partOf(e.target));
    if (!pinned) placeTip(e.clientX, e.clientY);
  });
  root.addEventListener('pointerleave', e => { if (e.pointerType !== 'touch' && !pinned) activate(null); });
  root.addEventListener('click', e => {
    const key = partOf(e.target);
    pinned = key && key !== pinned ? key : null;
    activate(pinned ?? (key && e.pointerType !== 'touch' ? key : null));
    placeTip(e.clientX, e.clientY);
  });
  root.addEventListener('focusin', e => { const key = partOf(e.target); if (key && !e.target.matches(':hover')) { pinned = null; activate(key); placeAtPart(key); } });
  root.addEventListener('focusout', e => { if (!root.contains(e.relatedTarget)) activate(null); });
  root.addEventListener('keydown', e => { if (e.key === 'Escape') { pinned = null; activate(null); document.activeElement?.blur?.(); } });
  reduce.addEventListener('change', () => { if (reduce.matches) { clearDots(); stopStream(); } });
  setDesc(null);

  if ('IntersectionObserver' in window) {
    const io = new IntersectionObserver(entries => {
      if (!entries.some(en => en.isIntersecting)) return;
      io.disconnect();
      if (active) return;
      [['prefix', 0], ['recon', 0], ['render', 380], ['encode', 760], ['ditIn', 1100], ['ditOut', 1400], ['decode', 1650], ['distill', 1650], ['cacheArrow', 2050], ['steps', 2350]]
        .forEach(([r, t]) => dot(r, t));
    }, { threshold: 0.5 });
    io.observe(root);
  }
})();
