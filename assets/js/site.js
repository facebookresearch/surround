(function () {
  'use strict';
  var IS_FILE = location.protocol === 'file:';
  var FEW_FILES = document.documentElement.hasAttribute('data-few-files');
  var $ = function (sel, root) { return (root || document).querySelector(sel); };
  var $$ = function (sel, root) { return Array.prototype.slice.call((root || document).querySelectorAll(sel)); };

  var BASE = (function () {
    var s = document.currentScript && document.currentScript.getAttribute('src');
    return s ? s.replace(/js\/site\.js(\?.*)?$/, '') : 'assets/';
  })();

  var scriptCache = {};
  function loadScript(src) {
    if (!scriptCache[src]) {
      scriptCache[src] = new Promise(function (resolve, reject) {
        var s = document.createElement('script');
        s.src = src; s.async = true;
        s.onload = function () { resolve(); };
        s.onerror = function () { delete scriptCache[src]; reject(new Error('failed to load ' + src)); };
        document.head.appendChild(s);
      });
    }
    return scriptCache[src];
  }
  function b64ToTyped(b64, Ctor) {
    var bin = atob(b64), n = bin.length, bytes = new Uint8Array(n);
    for (var i = 0; i < n; i++) bytes[i] = bin.charCodeAt(i);
    return new Ctor(bytes.buffer);
  }
  function clamp(x, a, b) { return Math.max(a, Math.min(b, x)); }
  function el(tag, attrs, children) {
    var e = document.createElement(tag);
    for (var k in (attrs || {})) {
      if (k === 'text') e.textContent = attrs[k];
      else if (k === 'html') e.innerHTML = attrs[k];
      else e.setAttribute(k, attrs[k]);
    }
    (children || []).forEach(function (c) { e.appendChild(c); });
    return e;
  }

  function setupAutoplay() {
    var vids = $$('video[data-autoplay]');
    if (!('IntersectionObserver' in window)) { vids.forEach(function (v) { v.play().catch(function () {}); }); return; }
    var io = new IntersectionObserver(function (entries) {
      entries.forEach(function (e) {
        var v = e.target;
        if (v.closest('[hidden]')) return;
        if (e.isIntersecting) { if (!v.dataset.userPaused) v.play().catch(function () {}); }
        else if (!v.paused) v.pause();
      });
    }, { threshold: 0.25 });
    vids.forEach(function (v) { io.observe(v); });
  }

  function setupLazyPosters() {
    // posters of the videos below the fold: set when the video comes within ~1.5 screens (or its tab panel is shown);
    // they used to load all at once with the page (17 images, ~7 MB, most in tabs never opened)
    var vids = $$('video[data-poster]');
    var set = function (v) { if (v.dataset.poster) { v.poster = v.dataset.poster; delete v.dataset.poster; } };
    if (!('IntersectionObserver' in window)) { vids.forEach(set); return; }
    var io = new IntersectionObserver(function (es) {
      es.forEach(function (e) { if (e.isIntersecting) { set(e.target); io.unobserve(e.target); } });
    }, { rootMargin: '1400px 0px' });  // generous: ready well before the video scrolls into view
    vids.forEach(function (v) { io.observe(v); });
  }

  function setupFollow() {
    $$('video[data-follow]').forEach(function (f) {
      var row = f.closest('.cmp-row') || f.closest('[data-panel]'), lead = row && $('video:not([data-follow])', row);
      if (!lead) return;
      function sync() { if (Math.abs(f.currentTime - lead.currentTime) > 0.15) f.currentTime = lead.currentTime; }
      lead.addEventListener('play', function () { sync(); f.play().catch(function () {}); });
      lead.addEventListener('pause', function () { f.pause(); });
      lead.addEventListener('seeked', sync);
      lead.addEventListener('timeupdate', function () { if (!f.paused) sync(); });
    });
  }

  function onScreen(el) {
    var r = el.getBoundingClientRect();
    return r.width > 0 && r.bottom > 0 && r.top < (window.innerHeight || document.documentElement.clientHeight);
  }
  function setupTabs() {
    $$('[data-tabs]').forEach(function (group) {
      var buttons = $$('[data-tab]', group);
      var panels = $$('[data-panel]', group);
      function show(key) {
        buttons.forEach(function (b) { b.setAttribute('aria-selected', String(b.dataset.tab === key)); });
        panels.forEach(function (p) {
          var on = p.dataset.panel === key;
          p.hidden = !on;
          $$('video', p).forEach(function (v) {
            if (on) { if (v.hasAttribute('data-autoplay') && onScreen(v)) v.play().catch(function () {}); }
            else v.pause();
          });
        });
      }
      buttons.forEach(function (b) { b.addEventListener('click', function () { show(b.dataset.tab); }); });
      if (buttons.length) show(buttons[0].dataset.tab);
    });
  }

  var COL = { input: 0x3fae5a, cam: 0xe5383b };

  function Scene3D(canvas) {
    this.canvas = canvas;
    this.renderer = new THREE.WebGLRenderer({ canvas: canvas, antialias: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.setClearColor(0x121212, 1);
    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(50, 1, 0.01, 1000);
    this.controls = new THREE.OrbitControls(this.camera, canvas);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;
    this.controls.rotateSpeed = 0.6;
    this.controls.autoRotate = true;
    this.controls.autoRotateSpeed = 0.45;
    this.controls.maxPolarAngle = 82 * Math.PI / 180;
    var self = this;
    var stopAuto = function () { self.controls.autoRotate = false; };
    canvas.addEventListener('pointerdown', stopAuto);
    canvas.addEventListener('wheel', stopAuto, { passive: true });
    this.group = null;
    this.resize();
    if ('ResizeObserver' in window) new ResizeObserver(function () { self.resize(); }).observe(canvas);
    else window.addEventListener('resize', function () { self.resize(); });
  }
  Scene3D.prototype.resize = function () {
    var r = this.canvas.getBoundingClientRect();
    if (!r.width || !r.height) return;
    this.renderer.setSize(r.width, r.height, false);
    this.camera.aspect = r.width / r.height;
    this.camera.updateProjectionMatrix();
  };
  Scene3D.prototype.dispose = function () {
    if (!this.group) return;
    this.group.traverse(function (o) {
      if (o.geometry) o.geometry.dispose();
      if (o.material) {
        (Array.isArray(o.material) ? o.material : [o.material]).forEach(function (m) { if (m.map) m.map.dispose(); m.dispose(); });
      }
    });
    this.scene.remove(this.group);
    this.group = null;
  };
  function camPoint(t, ax, ay, az, x, y, z) {
    return new THREE.Vector3(
      t[0] + ax[0] * x + ay[0] * y + az[0] * z,
      t[1] + ax[1] * x + ay[1] * y + az[1] * z,
      t[2] + ax[2] * x + ay[2] * y + az[2] * z);
  }
  function frustumPositions(t, ax, ay, az, fovy, aspect, d) {
    var h = d * Math.tan(fovy * Math.PI / 360), w = h * aspect;
    var o = new THREE.Vector3(t[0], t[1], t[2]);
    var a = camPoint(t, ax, ay, az, -w, -h, d), b = camPoint(t, ax, ay, az, w, -h, d);
    var c = camPoint(t, ax, ay, az, w, h, d), e = camPoint(t, ax, ay, az, -w, h, d);
    var segs = [o, a, o, b, o, c, o, e, a, b, b, c, c, e, e, a];
    var arr = new Float32Array(segs.length * 3);
    segs.forEach(function (v, i) { arr[3 * i] = v.x; arr[3 * i + 1] = v.y; arr[3 * i + 2] = v.z; });
    return { arr: arr, corners: [a, b, c, e] };
  }
  var Y_UP = new THREE.Vector3(0, 1, 0), TMP = new THREE.Vector3();
  function placeEdge(m, a, b, r) {
    TMP.subVectors(b, a);
    var len = TMP.length();
    m.position.addVectors(a, b).multiplyScalar(0.5);
    m.quaternion.setFromUnitVectors(Y_UP, TMP.divideScalar(len || 1));
    m.scale.set(r, len, r);
  }
  function columns(R) {
    return [[R[0][0], R[1][0], R[2][0]], [R[0][1], R[1][1], R[2][1]], [R[0][2], R[1][2], R[2][2]]];
  }

  Scene3D.prototype.build = function (data) {
    this.dispose();
    var g = new THREE.Group();
    this.group = g;
    this.data = data;

    var q = b64ToTyped(data.points, Int16Array), col = b64ToTyped(data.colors, Uint8Array);
    var lo = data.bbox[0], hi = data.bbox[1], n = data.n;
    var pos = new Float32Array(n * 3), rgb = new Float32Array(n * 3), m = 0;
    for (var i = 0; i < n; i++) {
      var x = lo[0] + (q[3 * i] + 32768) / 65535 * (hi[0] - lo[0]);
      var y = lo[1] + (q[3 * i + 1] + 32768) / 65535 * (hi[1] - lo[1]);
      var z = lo[2] + (q[3 * i + 2] + 32768) / 65535 * (hi[2] - lo[2]);
      if (data.clipY !== null && y > data.clipY) continue;
      pos[3 * m] = x; pos[3 * m + 1] = y; pos[3 * m + 2] = z;
      rgb[3 * m] = col[3 * i] / 255; rgb[3 * m + 1] = col[3 * i + 1] / 255; rgb[3 * m + 2] = col[3 * i + 2] / 255;
      m++;
    }
    var geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(pos.subarray(0, 3 * m), 3));
    geo.setAttribute('color', new THREE.BufferAttribute(rgb.subarray(0, 3 * m), 3));

    var anchors = data.path.map(function (p) { return p.slice(0, 3); }).concat(data.cams.map(function (c) { return c.t; }));
    var ctr = data.center, pr = 0;
    anchors.forEach(function (a) { pr = Math.max(pr, Math.hypot(a[0] - ctr[0], a[1] - ctr[1], a[2] - ctr[2])); });
    pr = Math.max(pr, 1e-3);
    this.pathRadius = pr;
    var pc = [0, 0, 0], ppr = 0;
    data.path.forEach(function (p) { pc[0] += p[0] / data.path.length; pc[1] += p[1] / data.path.length; pc[2] += p[2] / data.path.length; });
    data.path.forEach(function (p) { ppr = Math.max(ppr, Math.hypot(p[0] - pc[0], p[1] - pc[1], p[2] - pc[2])); });
    this.markR = clamp(0.5 * ppr, 0.25 * pr, pr);
    var indoor = data.category !== 'aerial';
    var ptSize = (indoor ? 0.017 : 0.006) * Math.max(pr, 0.35 * data.radius);
    g.add(new THREE.Points(geo, new THREE.PointsMaterial({ size: ptSize, vertexColors: true, sizeAttenuation: true })));

    var fd = 0.16 * pr * (data.camScale || 1);  // camScale: per-scene frustum size (scene.js)
    var self = this;
    data.cams.forEach(function (c) {
      var ax = columns(c.R);
      var f = frustumPositions(c.t, ax[0], ax[1], ax[2], c.fovy, c.aspect, fd);
      var lg = new THREE.BufferGeometry();
      lg.setAttribute('position', new THREE.BufferAttribute(f.arr, 3));
      g.add(new THREE.LineSegments(lg, new THREE.LineBasicMaterial({ color: COL.input })));
      var pg = new THREE.BufferGeometry();
      var cs = f.corners;
      pg.setAttribute('position', new THREE.BufferAttribute(new Float32Array([
        cs[0].x, cs[0].y, cs[0].z, cs[1].x, cs[1].y, cs[1].z, cs[2].x, cs[2].y, cs[2].z, cs[3].x, cs[3].y, cs[3].z]), 3));
      pg.setAttribute('uv', new THREE.BufferAttribute(new Float32Array([0, 1, 1, 1, 1, 0, 0, 0]), 2));
      pg.setIndex([0, 2, 1, 0, 3, 2]);
      var tex = new THREE.TextureLoader().load(c.thumb, function () { self.dirty = true; });
      tex.minFilter = THREE.LinearFilter;
      g.add(new THREE.Mesh(pg, new THREE.MeshBasicMaterial({ map: tex, side: THREE.DoubleSide, transparent: true, opacity: 0.92 })));
    });

    var pts = data.path.map(function (p) { return new THREE.Vector3(p[0], p[1], p[2]); });
    var curve = new THREE.CatmullRomCurve3(pts);
    var segs = 480, radial = 8;
    var tube = new THREE.TubeGeometry(curve, segs, 0.02 * this.markR, radial, false);
    this.trail = new THREE.Mesh(tube, new THREE.MeshBasicMaterial({ color: COL.cam }));
    this.trailSegs = segs; this.trailRadial = radial;
    g.add(this.trail);
    var cum = [0];
    for (var k = 1; k < pts.length; k++) cum.push(cum[k - 1] + pts[k].distanceTo(pts[k - 1]));
    var total = Math.max(cum[cum.length - 1], 1e-9);
    this.pathFrac = cum.map(function (c) { return c / total; });

    var edgeGeo = new THREE.CylinderGeometry(1, 1, 1, 6, 1, true), edgeMat = new THREE.MeshBasicMaterial({ color: COL.cam });
    var glassMat = new THREE.MeshBasicMaterial({ color: COL.cam, transparent: true, opacity: 0.16, side: THREE.DoubleSide, depthWrite: false });
    this.edgeR = 0.012 * this.markR;
    this.frustum = new THREE.Group();
    this.edges = [];
    for (var e = 0; e < 8; e++) { var em = new THREE.Mesh(edgeGeo, edgeMat); this.edges.push(em); this.frustum.add(em); }
    this.glassGeo = new THREE.BufferGeometry();
    this.glassGeo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(18 * 3), 3));
    this.frustum.add(new THREE.Mesh(this.glassGeo, glassMat));
    g.add(this.frustum);
    var sr = 0.2 * this.markR;
    this.cam360 = new THREE.Group();
    this.cam360.add(new THREE.Mesh(new THREE.SphereGeometry(sr, 32, 16), glassMat));
    var ringGeo = new THREE.TorusGeometry(sr, this.edgeR, 6, 64);
    [[Math.PI / 2, 0], [0, 0], [0, Math.PI / 2]].forEach(function (rot) {
      var ring = new THREE.Mesh(ringGeo, edgeMat);
      ring.rotation.set(rot[0], rot[1], 0);
      self.cam360.add(ring);
    });
    g.add(this.cam360);
    this.basis = new THREE.Matrix4();
    this.scene.add(g);

    var p0 = data.path[0], fwd = new THREE.Vector3(p0[9], 0, p0[11]);
    if (fwd.lengthSq() < 1e-6) fwd.set(0, 0, 1);
    fwd.normalize();
    var el = (indoor ? 58 : 52) * Math.PI / 180, dist = (indoor ? 2.5 : 2.4) * pr * (data.viewScale || 1);  // viewScale: per-scene zoom-out (scene.js)
    if (this.camera.aspect < 0.9) dist *= Math.pow(0.9 / this.camera.aspect, 0.85);  // narrow boxes (interactive section): keep the room in frame
    var target = new THREE.Vector3(ctr[0], ctr[1], ctr[2]);
    if (indoor) {
      var ys = data.path.map(function (p) { return p[1]; });
      target.y = Math.min.apply(null, ys) - 0.3 * pr;
    }
    this.camera.near = pr * 0.01; this.camera.far = pr * 400;
    this.camera.updateProjectionMatrix();
    this.camera.position.copy(target).addScaledVector(fwd, -Math.cos(el) * dist).add(new THREE.Vector3(0, Math.sin(el) * dist, 0));
    this.controls.target.copy(target);
    this.controls.autoRotate = true;
    this.controls.update();
    this.setFrame(0, null);
  };

  Scene3D.prototype.setFrame = function (i, look) {
    var d = this.data;
    if (!d) return;
    i = clamp(i, 0, d.path.length - 1);
    var p = d.path[i];
    var t = [p[0], p[1], p[2]], ax = [p[3], p[4], p[5]], ay = [p[6], p[7], p[8]], az = [p[9], p[10], p[11]];
    this.trail.geometry.setDrawRange(0, Math.round(this.pathFrac[i] * this.trailSegs) * this.trailRadial * 6);
    var pr = this.markR;
    this.frustum.visible = !!look;
    this.cam360.visible = !look;
    if (!look) {
      this.cam360.position.set(t[0], t[1], t[2]);
      this.basis.makeBasis(new THREE.Vector3().fromArray(ax), new THREE.Vector3().fromArray(ay), new THREE.Vector3().fromArray(az));
      this.cam360.quaternion.setFromRotationMatrix(this.basis);
      return;
    }
    var a = look.yaw * Math.PI / 180, b = look.pitch * Math.PI / 180;
    var ca = Math.cos(a), sa = Math.sin(a), cb = Math.cos(b), sb = Math.sin(b);
    var lx = [ca, 0, -sa], ly = [sa * sb, cb, ca * sb], lz = [sa * cb, -sb, ca * cb];
    var toW = function (v) { return [ax[0] * v[0] + ay[0] * v[1] + az[0] * v[2], ax[1] * v[0] + ay[1] * v[1] + az[1] * v[2], ax[2] * v[0] + ay[2] * v[1] + az[2] * v[2]]; };
    var f = frustumPositions(t, toW(lx), toW(ly), toW(lz), look.fovy, look.aspect, 0.5 * pr);
    var c = f.corners, o = new THREE.Vector3(t[0], t[1], t[2]);
    var ends = [[o, c[0]], [o, c[1]], [o, c[2]], [o, c[3]], [c[0], c[1]], [c[1], c[2]], [c[2], c[3]], [c[3], c[0]]];
    var r = this.edgeR;
    this.edges.forEach(function (m, k) { placeEdge(m, ends[k][0], ends[k][1], r); });
    var tri = [o, c[0], c[1], o, c[1], c[2], o, c[2], c[3], o, c[3], c[0], c[0], c[1], c[2], c[0], c[2], c[3]];
    var arr = this.glassGeo.attributes.position.array;
    tri.forEach(function (v, k) { arr[3 * k] = v.x; arr[3 * k + 1] = v.y; arr[3 * k + 2] = v.z; });
    this.glassGeo.attributes.position.needsUpdate = true;
    this.glassGeo.computeBoundingSphere();
  };
  Scene3D.prototype.render = function () {
    this.controls.update();
    this.renderer.render(this.scene, this.camera);
  };
  window.SurroundScene3D = Scene3D;

  function PanoViewer(container) {
    this.container = container;
    this.renderer = new THREE.WebGLRenderer({ antialias: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    container.appendChild(this.renderer.domElement);
    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(70, 2, 0.1, 100);
    var geo = new THREE.SphereGeometry(10, 96, 48);
    geo.scale(-1, 1, 1);
    this.material = new THREE.MeshBasicMaterial({ color: 0xffffff });
    this.scene.add(new THREE.Mesh(geo, this.material));
    this.lon = 180; this.lat = 0; this.fov = 70;
    this.texture = null;
    var self = this, drag = null;
    var cv = this.renderer.domElement;
    cv.addEventListener('pointerdown', function (e) { drag = { x: e.clientX, y: e.clientY, lon: self.lon, lat: self.lat }; cv.setPointerCapture(e.pointerId); });
    cv.addEventListener('pointermove', function (e) {
      if (!drag) return;
      var k = 0.12 * self.fov / 70;
      self.lon = drag.lon + (drag.x - e.clientX) * k;
      self.lat = clamp(drag.lat + (e.clientY - drag.y) * k, -85, 85);
    });
    var end = function () { drag = null; };
    cv.addEventListener('pointerup', end); cv.addEventListener('pointercancel', end);
    cv.addEventListener('wheel', function (e) { e.preventDefault(); self.fov = clamp(self.fov + Math.sign(e.deltaY) * 4, 35, 110); }, { passive: false });
    this.resize();
    if ('ResizeObserver' in window) new ResizeObserver(function () { self.resize(); }).observe(container);
  }
  PanoViewer.prototype.resize = function () {
    var r = this.container.getBoundingClientRect();
    if (!r.width || !r.height) return;
    this.renderer.setSize(r.width, r.height);
    this.camera.aspect = r.width / r.height;
    this.camera.updateProjectionMatrix();
  };
  PanoViewer.prototype.setVideo = function (video) {
    if (this.texture) this.texture.dispose();
    if (this.unwatch) { this.unwatch(); this.unwatch = null; }
    this.texture = video ? new THREE.VideoTexture(video) : null;
    if (this.texture) {
      this.texture.minFilter = THREE.LinearFilter; this.texture.generateMipmaps = false;
      var tex = this.texture;
      var refresh = function () { if (video.readyState >= 2) tex.needsUpdate = true; };
      var evs = ['loadeddata', 'seeked', 'pause'];
      evs.forEach(function (e) { video.addEventListener(e, refresh); });
      this.unwatch = function () { evs.forEach(function (e) { video.removeEventListener(e, refresh); }); };
      refresh();
    }
    this.material.map = this.texture;
    this.material.needsUpdate = true;
  };
  PanoViewer.prototype.reset = function () { this.lon = 180; this.lat = 0; this.fov = 70; };
  PanoViewer.prototype.render = function () {
    if (this.camera.fov !== this.fov) { this.camera.fov = this.fov; this.camera.updateProjectionMatrix(); }
    var phi = (90 - this.lat) * Math.PI / 180, th = this.lon * Math.PI / 180;
    this.camera.lookAt(Math.sin(phi) * Math.cos(th), Math.cos(phi), Math.sin(phi) * Math.sin(th));
    this.renderer.render(this.scene, this.camera);
  };
  PanoViewer.prototype.look = function () {
    return { yaw: this.lon - 180, pitch: this.lat, fovy: this.fov, aspect: this.camera.aspect };
  };

  function Explorer(root, index) {
    this.root = root;
    this.index = index;
    this.main = $('.ex-main', root);
    this.pip = $('.ex-pip', root);
    this.flat = $('.ex-flat', root);
    this.panoBox = $('.ex-pano', root);
    this.loading = $('.ex-loading', root);
    this.lookBtn = $('.ex-look', root);
    this.hint = $('.ex-hint', root);
    this.playBtn = $('.ex-play', root);
    this.scrub = $('.ex-scrub', root);
    this.view3d = new Scene3D($('.ex-3d canvas', root));
    this.pano = null;
    this.lookMode = false;
    this.userPaused = false;
    this.visible = true;
    this.data = null;
    this.loadId = 0;
    this.bind();
    this.buildStrip();
    var self = this;
    if ('IntersectionObserver' in window) {
      new IntersectionObserver(function (es) {
        self.visible = es[0].isIntersecting;
        var v = self.driver();
        if (!self.visible) { self.main.pause(); self.pip.pause(); }
        else if (!self.userPaused && v) v.play().catch(function () {});
      }, { threshold: 0.05 }).observe(root);
    }
    this.loop();
  }
  Explorer.prototype.buildStrip = function () {
    var self = this, strip = $('.ex-strip', this.root);
    var byId = {};
    this.index.scenes.forEach(function (s) { byId[s.id] = s; });
    var list = (this.index.explorer || this.index.scenes.map(function (s) { return s.id; }))
      .map(function (id) { return byId[id]; }).filter(Boolean);
    list.forEach(function (s) {
      var b = el('button', { type: 'button', role: 'option', 'data-id': s.id, title: s.title }, [
        el('img', { src: s.thumb, alt: s.title, loading: 'lazy' }),
        el('span', { text: s.title }),
        el('small', { text: s.views === 1 ? '1 input image' : s.views + ' input images' })]);
      b.addEventListener('click', function () { self.load(s.id); });
      strip.appendChild(b);
    });
    this.order = list.map(function (s) { return s.id; });
    // the arrows scroll the strip by a screenful of cards (snapped to card edges); clicking a card switches scene
    var prev = $('.ex-prev', this.root), next = $('.ex-next', this.root);
    var cardStep = function () {
      var b = $('button', strip);
      return b ? b.offsetWidth + (parseFloat(getComputedStyle(strip).columnGap) || 0) : 150;
    };
    var page = function (d) {
      var w = cardStep(), n = Math.max(1, Math.floor(strip.clientWidth / w) - 1);
      var target = Math.round((strip.scrollLeft + d * n * w) / w) * w;
      strip.scrollTo({ left: Math.max(0, Math.min(target, strip.scrollWidth - strip.clientWidth)), behavior: 'smooth' });
    };
    var sync = function () {  // an arrow is disabled at its end of the strip (both when nothing overflows)
      var max = strip.scrollWidth - strip.clientWidth;
      if (prev) prev.disabled = strip.scrollLeft <= 1;
      if (next) next.disabled = strip.scrollLeft >= max - 1;
    };
    if (prev) prev.addEventListener('click', function () { page(-1); });
    if (next) next.addEventListener('click', function () { page(1); });
    strip.addEventListener('scroll', sync, { passive: true });
    window.addEventListener('resize', sync);
    sync();
    this.load(list[0].id);  // the default example loads with the page
  };
  // keep the selected example's thumbnail in view inside the strip (without scrolling the page)
  Explorer.prototype.revealThumb = function (id) {
    var strip = $('.ex-strip', this.root), b = $('.ex-strip button[data-id="' + id + '"]', this.root);
    if (!strip || !b) return;
    var left = b.offsetLeft - (strip.clientWidth - b.offsetWidth) / 2;  // centred (the browser clamps at the ends)
    strip.scrollTo({ left: Math.max(0, Math.min(left, strip.scrollWidth - strip.clientWidth)), behavior: 'smooth' });
  };
  Explorer.prototype.driver = function () {
    return this.main;
  };
  Explorer.prototype.setLoading = function (on) { this.loading.hidden = !on; };

  Explorer.prototype.load = function (id) {
    var self = this, my = ++this.loadId;
    $$('.ex-strip button', this.root).forEach(function (b) { b.setAttribute('aria-selected', String(b.dataset.id === id)); });
    this.curId = id;
    this.revealThumb(id);
    var entry = this.index.scenes.filter(function (s) { return s.id === id; })[0];
    this.setLoading(true);
    this.main.poster = entry.poster;
    loadScript(BASE + 'scenes/' + id + '/scene.js').then(function () {
      if (my !== self.loadId) return;
      var d = window.SURROUND_SCENES[id];
      self.data = d;
      self.main.src = d.video;
      self.pip.src = d.render;
      self.scrub.max = String(d.frames - 1);
      self.view3d.build(d);
      self.fillInfo(d);
      var start = function () {
        if (my !== self.loadId) return;
        self.setLoading(false);
        if (self.lookMode) self.enterLook();
        else if (!self.userPaused && self.visible) self.main.play().catch(function () {});
      };
      if (self.main.readyState >= 2) start();
      else self.main.addEventListener('loadeddata', start, { once: true });
    }).catch(function (e) { console.error(e); self.setLoading(false); });
  };
  Explorer.prototype.fillInfo = function (d) {
    var t = $('.ex-title', this.root);
    t.textContent = d.title;
    t.appendChild(el('small', { text: d.views === 1 ? '1 input image' : d.views + ' input images' }));
    var box = $('.ex-inputs', this.root);
    box.innerHTML = '';
    d.cams.forEach(function (c, k) {
      var alt = 'Input image ' + (k + 1);
      if (FEW_FILES && c.thumb) { box.appendChild(el('img', { src: c.thumb, alt: alt })); return; }
      var src = BASE + 'scenes/' + d.id + '/' + c.src;
      box.appendChild(el('a', { href: src, target: '_blank', rel: 'noopener' }, [el('img', { src: src, alt: alt })]));
    });
    var cr = $('.src-credit', this.root), meta = this.index.scenes.filter(function (s) { return s.id === d.id; })[0];
    if (cr) { cr.innerHTML = (meta && meta.credit) || ''; cr.hidden = !cr.innerHTML; }  // photo / dataset credit (build/credits.py)
    var pr = $('.ex-prompt', this.root);
    pr.hidden = !d.prompt;
    $('p', pr).textContent = d.prompt || '';
  };

  Explorer.prototype.bind = function () {
    var self = this;
    this.playBtn.addEventListener('click', function () {
      var v = self.driver();
      if (!v) return;
      if (v.paused) { self.userPaused = false; v.play().catch(function () {}); }
      else { self.userPaused = true; v.pause(); }
    });
    this.scrub.addEventListener('input', function () {
      var v = self.driver();
      if (!v || !self.data) return;
      v.currentTime = (Number(self.scrub.value) + 0.25) / self.data.fps;
      self.pip.currentTime = v.currentTime;
      paintBar(self.scrub, Number(self.scrub.value), self.data.frames);
    });
    this.scrub.addEventListener('pointerdown', function () { self.scrubbing = true; });
    ['pointerup', 'pointercancel', 'change'].forEach(function (t) { self.scrub.addEventListener(t, function () { self.scrubbing = false; }); });
    this.lookBtn.addEventListener('click', function () {
      if (self.lookMode) self.exitLook(); else { self.lookMode = true; self.enterLook(); }
    });
  };
  Explorer.prototype.enterLook = function () {
    if (!this.data) return;
    this.lookMode = true;
    this.lookBtn.setAttribute('aria-pressed', 'true');
    if (!this.pano) this.pano = new PanoViewer(this.panoBox);
    this.panoBox.hidden = false;
    this.hint.hidden = false;
    this.pano.resize();
    this.flat.style.visibility = 'hidden';
    this.pano.setVideo(this.main);  // the page is served over http(s): the 360 view samples the main video directly
  };
  Explorer.prototype.exitLook = function () {
    this.lookMode = false;
    this.lookBtn.setAttribute('aria-pressed', 'false');
    this.panoBox.hidden = true;
    this.hint.hidden = true;
    this.flat.style.visibility = '';
    if (this.pano) this.pano.setVideo(null);
  };
  Explorer.prototype.loop = function () {
    var self = this;
    var tick = function () {
      requestAnimationFrame(tick);
      if (!self.visible || !self.data) return;
      var v = self.driver(), d = self.data;
      if (v) {
        var f = clamp(Math.floor(v.currentTime * d.fps + 1e-3), 0, d.frames - 1);
        if (!self.scrubbing) { self.scrub.value = String(f); paintBar(self.scrub, f, d.frames); }
        self.playBtn.classList.toggle('paused', v.paused);
        self.playBtn.setAttribute('aria-label', v.paused ? 'Play' : 'Pause');
        if (!self.lookMode) {
          if (Math.abs(self.pip.currentTime - v.currentTime) > 0.12) self.pip.currentTime = v.currentTime;
          if (v.paused !== self.pip.paused) { if (v.paused) self.pip.pause(); else self.pip.play().catch(function () {}); }
        }
        self.view3d.setFrame(f, self.lookMode && self.pano ? self.pano.look() : null);
      }
      self.view3d.render();
      if (self.lookMode && self.pano) self.pano.render();
    };
    requestAnimationFrame(tick);
  };

  function setupSplat() {
    // Interactive 3DGS (assets/js/splat-viewer.js, built by build/splat). One viewer per .splat box; "Click to explore!"
    // downloads the scene, which then appears with the teaser-like reveal (viewer `intro`). Loading a scene unloads any
    // other, so only one model is in GPU memory at a time.
    // data-format="spz": the compressed model (assets/splat/<id>.spz + its precision companion <id>.range.gz); otherwise
    // assets/splat/<id>.ply.
    var boxes = $$('.splat');
    if (!boxes.length) return;
    // data-view='{"yaw":..,"pitch":..,"pos":[x,y,z]}': the start viewpoint (radians, scene units). With ?pose in the URL, each
    // live viewer shows its current pose with a Copy button, to pick these start viewpoints (not shown to visitors).
    var POSE = /[?&]pose\b/.test(location.search);
    var r3 = function (v) { return Math.round(v * 1000) / 1000; };
    function showPose(box) {
      var el = $('.pose-readout', box);
      if (!el) {
        el = document.createElement('div'); el.className = 'pose-readout';
        el.innerHTML = '<code></code><button type="button">Copy</button>';
        box.appendChild(el);
        var code = $('code', el), btn = $('button', el);
        btn.addEventListener('click', function () {
          var done = function () { btn.textContent = 'Copied'; setTimeout(function () { btn.textContent = 'Copy'; }, 1200); };
          if (navigator.clipboard && window.isSecureContext) { navigator.clipboard.writeText(code.textContent).then(done); return; }
          var r = document.createRange(); r.selectNodeContents(code);
          var sel = getSelection(); sel.removeAllRanges(); sel.addRange(r); document.execCommand('copy'); sel.removeAllRanges(); done();
        });
      }
      el.hidden = false;
    }
    if (POSE) {
      var poseTick = function () {
        requestAnimationFrame(poseTick);
        boxes.forEach(function (b) {
          var el = b.viewer && $('.pose-readout', b);
          if (!el) return;
          var st = b.viewer.getState(), code = $('code', el);
          var text = b.dataset.id + " data-view='" + JSON.stringify({ yaw: r3(st.yaw), pitch: r3(st.pitch), pos: st.pos.map(r3) }) + "'";
          if (code.textContent !== text) code.textContent = text;
        });
      };
      requestAnimationFrame(poseTick);
    }
    var bundle = null;
    function loadBundle() {
      if (!bundle) {
        var prevThree = window.__THREE__;  // the bundle has its own three; keep it from clashing with the page's
        delete window.__THREE__;
        bundle = loadScript(BASE + 'js/splat-viewer.js').then(function () { if (prevThree) window.__THREE__ = prevThree; });
      }
      return bundle;
    }
    function parts(box) {
      return { start: $('.splat-start', box), bar: $('.splat-progress', box), status: $('.splat-status', box),
               hint: $('.splat-hint', box), poster: $('.splat-poster', box) };
    }
    function unload(box) {
      box.token = (box.token || 0) + 1;  // also cancels a load still in progress
      if (box.abort) { box.abort.abort(); box.abort = null; }  // and stops its download
      box.busy = false;
      if (box.viewer) { box.viewer.dispose(); box.viewer = null; }
      var u = parts(box);
      u.poster.hidden = false; u.start.hidden = false; u.hint.hidden = true; u.bar.hidden = true; u.status.hidden = true;
      box.classList.remove('live');
      var pr = $('.pose-readout', box);
      if (pr) pr.hidden = true;
    }
    boxes.forEach(function (box) {
      var u = parts(box), barFill = $('i', u.bar);
      var progress = function (f) { barFill.style.width = Math.round(100 * f) + '%'; };
      var say = function (text) { u.status.textContent = text; u.status.hidden = !text; };
      var total = +box.dataset.bytes || 0, got = 0, shown = -1;
      var mb = function (b) { return (b / 1e6).toFixed(1); };
      var fetchBytes = function (name) {  // one file, counted into the box's progress ("23.4 / 70.8 MB", every 0.1 MB)
        return fetch(BASE + 'splat/' + name, { signal: box.abort && box.abort.signal }).then(function (r) {
          if (!r.ok) throw new Error('download failed: ' + r.status);
          var chunks = [], reader = r.body.getReader();
          var pump = function () {
            return reader.read().then(function (c) {
              if (c.done) return new Blob(chunks).arrayBuffer();
              chunks.push(c.value); got += c.value.length;
              if (total) progress(0.75 * Math.min(1, got / total));
              if (mb(got) !== shown) {
                shown = mb(got);
                say('Downloading the scene… ' + shown + (total ? ' / ' + mb(total) : '') + ' MB');
              }
              return pump();
            });
          };
          return pump();
        });
      };
      var isSpz = box.dataset.format === 'spz';

      box.loadScene = function () {
        if (box.viewer || box.busy || box.failed) return;
        boxes.forEach(function (b) { if (b !== box) unload(b); });
        box.busy = true;
        var token = box.token = (box.token || 0) + 1, current = function () { return token === box.token; };
        u.start.hidden = true; u.bar.hidden = false; progress(0.02);
        if (IS_FILE) { u.bar.hidden = true; say('The 3D viewer needs the page to be served over http(s).'); return; }
        say('Downloading the scene…');
        loadBundle().then(function () {
          if (!current()) return;  // another scene was shown meanwhile
          got = 0; shown = -1;
          box.abort = window.AbortController ? new AbortController() : null;
          var ready = function (b) { progress(0.8); say('Preparing the splats…'); return b; };
          var model = isSpz
            ? { spz: fetchBytes(box.dataset.id + '.spz'), detail: fetchBytes(box.dataset.id + '.range.gz'), points: +box.dataset.points }
            : { bytes: fetchBytes(box.dataset.id + '.ply') };
          if (isSpz) Promise.all([model.spz, model.detail]).then(ready, function () {}); else model.bytes = model.bytes.then(ready);
          box.viewer = window.SurroundSplat.mount(box, Object.assign(model, {
            startYaw: +(box.dataset.yaw || 0) * Math.PI / 180, startPitch: +(box.dataset.pitch || 0) * Math.PI / 180,
            speed: +(box.dataset.speed || 0.8), fov: +(box.dataset.fov || 75), matrix: JSON.parse(box.dataset.matrix),
            intro: true,
            onProgress: function (f) { progress(Math.max(0.8, f)); },
            onReady: function () {
              if (!current()) return;
              box.busy = false; u.bar.hidden = true; say(''); u.poster.hidden = true; u.hint.hidden = false; box.classList.add('live');
            },
            onError: function (e) {
              if (!current()) return;
              console.error(e); box.busy = false; box.failed = true; u.bar.hidden = true; say('The 3D scene could not be loaded (' + e.message + ').');
            }
          }));
          if (box.dataset.view) {
            try { box.viewer.setState(JSON.parse(box.dataset.view)); } catch (e) { console.error('bad data-view', e); }
          }
          if (POSE) showPose(box);
        }).catch(function (e) { console.error(e); box.busy = false; box.failed = true; u.bar.hidden = true; say('The 3D viewer could not be loaded (' + e.message + ').'); });
      };
      u.start.addEventListener('click', box.loadScene);
    });
  }

  function paintBar(scrub, f, frames) {
    // the player bar's played fill and its frame counter
    scrub.style.setProperty('--p', (100 * f / Math.max(1, frames - 1)).toFixed(2) + '%');
    var count = scrub.parentNode.querySelector('.pb-count');
    if (count) count.textContent = 'Frame ' + (f + 1) + ' of ' + frames;
  }

  function setupBars() {
    // player bars with data-frames/data-fps (3DGS section videos, rollouts): play/pause and seek the panel's main video
    var bars = $$('.pbar[data-frames]').map(function (bar) {
      var it = { bar: bar, play: $('.pb-play', bar), scrub: $('.pb-scrub', bar), video: $('video:not([data-follow])', bar.closest('[data-panel]')),
                 frames: +bar.dataset.frames, fps: +bar.dataset.fps, scrubbing: false };
      it.play.addEventListener('click', function () {
        var v = it.video;
        if (v.paused) { delete v.dataset.userPaused; v.play().catch(function () {}); }
        else { v.dataset.userPaused = '1'; v.pause(); }
      });
      it.scrub.addEventListener('input', function () {
        it.video.currentTime = (Number(it.scrub.value) + 0.25) / it.fps;
        paintBar(it.scrub, Number(it.scrub.value), it.frames);
      });
      it.scrub.addEventListener('pointerdown', function () { it.scrubbing = true; });
      ['pointerup', 'pointercancel', 'change'].forEach(function (t) { it.scrub.addEventListener(t, function () { it.scrubbing = false; }); });
      return it;
    });
    if (!bars.length) return;
    var tick = function () {
      requestAnimationFrame(tick);
      bars.forEach(function (it) {
        if (!it.bar.offsetParent) return;
        var v = it.video, f = clamp(Math.floor(v.currentTime * it.fps + 1e-3), 0, it.frames - 1);
        if (!it.scrubbing) { it.scrub.value = String(f); paintBar(it.scrub, f, it.frames); }
        it.play.classList.toggle('paused', v.paused);
        it.play.setAttribute('aria-label', v.paused ? 'Play' : 'Pause');
      });
    };
    requestAnimationFrame(tick);
  }

  function setupDragHints() {
    // the hand on each point-cloud view fades out after the first drag there
    document.addEventListener('pointerdown', function (e) {
      var box = e.target.closest ? e.target.closest('.ex-3d') : null;
      if (box) box.classList.add('touched');
    });
  }

  function setupLightbox() {
    // links to images open over the page instead of in a new tab; click anywhere (or Esc) to close
    var lb = document.createElement('div'), img = document.createElement('img');
    lb.className = 'lightbox'; lb.hidden = true; lb.setAttribute('role', 'dialog'); lb.title = 'Click anywhere to close';
    img.alt = ''; lb.appendChild(img); document.body.appendChild(lb);
    var close = function () { lb.hidden = true; img.removeAttribute('src'); document.documentElement.classList.remove('lb-open'); };
    lb.addEventListener('click', close);
    document.addEventListener('keydown', function (e) { if (e.key === 'Escape' && !lb.hidden) close(); });
    document.addEventListener('click', function (e) {
      if (e.defaultPrevented || e.button !== 0 || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return;
      var a = e.target.closest ? e.target.closest('a[href]') : null;
      if (!a || !/[.](jpe?g|png|webp)([?#].*)?$/i.test(a.getAttribute('href'))) return;
      e.preventDefault();
      var thumb = a.querySelector('img');
      img.src = a.href; img.alt = thumb ? thumb.alt : '';
      lb.hidden = false; document.documentElement.classList.add('lb-open');
    });
  }

  function setupVideoZoom() {
    // "enlarge" on the 360 videos (the 3DGS section, the results explorer, the rollouts): the video and its player bar move into an overlay (the same elements, so
    // playback and the bar carry on) and back on close (the button again, Esc, or a click outside the video)
    var modal = document.createElement('div'), box = document.createElement('div'), open = null;
    modal.className = 'vid-modal'; modal.hidden = true; modal.setAttribute('role', 'dialog'); modal.setAttribute('aria-label', 'Enlarged video');
    box.className = 'vm-box'; modal.appendChild(box); document.body.appendChild(modal);
    var setLabel = function (btn, big) {
      btn.setAttribute('aria-label', big ? 'Shrink the video' : 'Enlarge the video'); btn.title = big ? 'Shrink' : 'Enlarge';
    };
    var close = function () {
      if (!open) return;
      open.vidMark.parentNode.replaceChild(open.vid, open.vidMark);
      if (open.bar) open.barMark.parentNode.replaceChild(open.bar, open.barMark);
      modal.hidden = true; document.documentElement.classList.remove('lb-open');
      setLabel(open.btn, false); open.btn.focus(); open = null;
    };
    document.addEventListener('click', function (e) {
      var btn = e.target.closest ? e.target.closest('.vid-zoom') : null;
      if (!btn) return;
      e.preventDefault();
      if (open) { close(); return; }
      var vid = btn.closest('.ix-video, .ex-video'), stage = vid.closest('.ex-stage');
      var bar = stage ? (stage.nextElementSibling && stage.nextElementSibling.classList.contains('pbar') ? stage.nextElementSibling : null)
                      : $('.pbar', vid.parentNode);
      open = { btn: btn, vid: vid, bar: bar, vidMark: document.createComment('video'), barMark: document.createComment('bar') };
      vid.parentNode.insertBefore(open.vidMark, vid);
      if (bar) bar.parentNode.insertBefore(open.barMark, bar);
      box.appendChild(vid);  // a synchronous move: the video keeps playing
      if (bar) box.appendChild(bar);
      modal.hidden = false; document.documentElement.classList.add('lb-open');
      setLabel(btn, true); btn.focus();
    });
    modal.addEventListener('click', function (e) { if (e.target === modal) close(); });
    document.addEventListener('keydown', function (e) { if (e.key === 'Escape' && open) close(); });
  }

  function setupIx3D() {
    // 3D views outside the explorer (rollouts; assets/scenes/<id>/scene.js), each following its panel's video.
    // Loaded when the section comes near the viewport and the panel is shown; only visible views render.
    var boxes = $$('.ix-3d');
    if (!boxes.length || !window.THREE) return;
    var items = boxes.map(function (box) {
      return { box: box, canvas: $('canvas', box), video: $('video', box.closest('[data-panel]')), id: box.dataset.scene, view: null, busy: false };
    });
    var hasIO = 'IntersectionObserver' in window;
    items.forEach(function (it) {  // per panel: load and render only near the viewport
      it.near = !hasIO;
      if (hasIO) new IntersectionObserver(function (es) { it.near = es[0].isIntersecting; }, { rootMargin: '600px 0px' }).observe(it.box);
    });
    var tick = function () {
      requestAnimationFrame(tick);
      items.forEach(function (it) {
        if (!it.near || !it.box.offsetParent) return;
        if (!it.view) {
          if (it.busy) return;
          it.busy = true;
          loadScript(BASE + 'scenes/' + it.id + '/scene.js').then(function () {
            it.view = new Scene3D(it.canvas);
            it.view.build(window.SURROUND_SCENES[it.id]);
          }).catch(function (e) { console.error(e); });
          return;
        }
        var d = it.view.data;
        if (d && it.video) it.view.setFrame(clamp(Math.floor(it.video.currentTime * d.fps + 1e-3), 0, d.frames - 1), null);
        it.view.render();
      });
    };
    requestAnimationFrame(tick);
  }

  function setupToc() {
    var nav = $('.toc');
    if (!nav) return;
    var links = $$('a', nav), secs = links.map(function (a) { return document.querySelector(a.getAttribute('href')); }), cur = -1;
    function onScroll() {
      var y = window.scrollY + window.innerHeight * 0.3, c = 0;
      var atEnd = window.scrollY + window.innerHeight >= document.documentElement.scrollHeight - 2;
      secs.forEach(function (s, i) { if (s && s.getBoundingClientRect().top + window.scrollY <= y) c = i; });
      if (atEnd) c = secs.length - 1;
      if (c === cur) return;
      cur = c;
      links.forEach(function (a, i) { a.classList.toggle('on', i === c); });
    }
    window.addEventListener('scroll', onScroll, { passive: true });
    window.addEventListener('resize', onScroll);
    onScroll();
  }

  document.addEventListener('DOMContentLoaded', function () {
    setupAutoplay();
    setupLazyPosters();
    setupFollow();
    setupTabs();
    setupToc();
    setupSplat();
    setupIx3D();
    setupLightbox();
    setupVideoZoom();
    setupDragHints();
    setupBars();
    var root = $('#explorer');
    if (root && window.SURROUND_INDEX && window.THREE) {
      try { window.surroundExplorer = new Explorer(root, window.SURROUND_INDEX); }
      catch (e) { console.error(e); }
    }
  });
})();

(function () {
  document.querySelectorAll('.btn-copy').forEach(function (b) {
    b.addEventListener('click', function () {
      var code = b.parentNode.querySelector('code');
      function done() { b.textContent = 'Copied'; setTimeout(function () { b.textContent = 'Copy'; }, 1500); }
      if (navigator.clipboard && window.isSecureContext) navigator.clipboard.writeText(code.textContent).then(done);
      else {
        var r = document.createRange(); r.selectNodeContents(code);
        var s = getSelection(); s.removeAllRanges(); s.addRange(r);
        document.execCommand('copy'); s.removeAllRanges(); done();
      }
    });
  });
})();
