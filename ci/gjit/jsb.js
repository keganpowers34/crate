// JIT workloads for crate (kegan-gjit17), for node, SpiderMonkey's js shell and gjs.
//   ENGINE jsb.js PHASE[,PHASE..] [SCALE]
// load    a page load: many distinct functions made from source, each run until the engine's
//         compilers have made code for it (baseline, then optimised), old ones still called
// steady  warmed-up code: objects and methods, typed arrays, strings, regular expressions, sort
// frames  300 animation frames: the same work every frame, plus two functions never run before
//         (what scrolling to new content runs); per-frame times
// Lines starting with R are results (hashed); lines starting with T are times.
var isNode = typeof process !== 'undefined' && process.versions && process.versions.node;
var args = isNode ? process.argv.slice(2) : (typeof scriptArgs !== 'undefined' ? scriptArgs : ARGV);
var out = isNode ? function (s) { process.stdout.write(s + '\n'); } : print;
var now;
if (typeof performance !== 'undefined' && performance.now) now = function () { return performance.now(); };
else if (typeof dateNow === 'function') now = dateNow;
else now = function () { return imports.gi.GLib.get_monotonic_time() / 1000; };
var phases = (args[0] || 'load,steady,frames').split(',');
var scale = +(args[1] || 1);
// "times": also each frame's start and length and node's collections, on CLOCK_MONOTONIC (us, for ci/timeline.py).
var times = args[2] === 'times' && isNode, gcs = [];
if (times) {
  var PH = require('perf_hooks');
  new PH.PerformanceObserver(function (l) { l.getEntries().forEach(function (e) { gcs.push(e); }); }).observe({ entryTypes: ['gc'] });
}
function mono() { return Number(process.hrtime.bigint()) / 1000; }

var seed = 12345;
function rnd(n) { seed = (seed * 1103515245 + 12345) & 0x7fffffff; return (seed >> 8) % n; }

// A distinct function: a loop over arithmetic, an object's properties and an array.
function make(i) {
  var s = 'var t=x|0,o={a:t,b:' + i + ',c' + (i % 37) + ':1},r=[1,2,3,' + (i % 11) + '];for(var k=0;k<n;k++){';
  var m = 4 + i % 9;
  for (var j = 0; j < m; j++) {
    switch ((i * 7 + j * 13) % 6) {
      case 0: s += 't=(t*' + (3 + (i + j) % 29) + '+k)|0;'; break;
      case 1: s += 'o.a=(o.a^t)+' + j + '|0;'; break;
      case 2: s += 'if(t&' + (1 << (j % 5)) + ')t=(t+o.b)|0;else t=(t-' + (i % 101) + ')|0;'; break;
      case 3: s += 't=(t+r[(k+' + j + ')&3])|0;'; break;
      case 4: s += 'o.b=(o.b+o.c' + (i % 37) + ')|0;t^=o.b;'; break;
      case 5: s += 't=(t<<' + (1 + j % 4) + '|t>>>' + (31 - j % 4) + ');'; break;
    }
  }
  return new Function('x', 'n', s + '}return (t^o.a^o.b)|0;');
}

function load(count, base) {
  var fs = [], acc = 0;
  for (var i = 0; i < count; i++) {
    var f = make(base + i);
    fs.push(f);
    for (var c = 0; c < 60; c++) acc = (acc * 31 + f(c, 50)) | 0;
    // Code already made keeps running, as a page's event handlers do.
    for (var b = Math.max(0, i - 20); b < i; b++) acc = (acc + fs[b](i, 20)) | 0;
  }
  for (var r = 0; r < 10; r++) for (i = 0; i < count; i++) acc = (acc * 33 + fs[i](r, 40)) | 0;
  return acc;
}

function Vec(x, y) { this.x = x; this.y = y; }
Vec.prototype.add = function (o) { return new Vec(this.x + o.x | 0, this.y + o.y | 0); };
Vec.prototype.dot = function (o) { return Math.imul(this.x, o.x) + Math.imul(this.y, o.y) | 0; };
class Shape { constructor(w) { this.w = w; } area() { return this.w; } grow(d) { this.w = (this.w + d) & 1023; } }
class Sq extends Shape { area() { return this.w * this.w | 0; } }
class Re extends Shape { constructor(w, h) { super(w); this.h = h; } area() { return this.w * this.h | 0; } }
class Tri extends Shape { constructor(w, h) { super(w); this.h = h; } area() { return (this.w * this.h) >> 1; } }
var shapes = [];
for (var i = 0; i < 300; i++) shapes.push(i % 3 == 0 ? new Sq(i) : i % 3 == 1 ? new Re(i, 7) : new Tri(i, 9));
var ta = new Int32Array(4096);
var words = [];
for (i = 0; i < 400; i++) words.push('w' + (i * 7919 % 1000) + 'x');
var css = '';
for (i = 0; i < 60; i++) css += '.item-' + i + ' > a:hover { color: #' + (0x100000 + i * 4099).toString(16) + '; margin: ' + i + 'px ' + (i * 2) + 'px }\n';

function work(n) {
  var acc = 0, i, k;
  for (k = 0; k < n; k++) {
    var v = new Vec(k, 1), d = new Vec(3, 5);
    for (i = 0; i < 400; i++) { v = v.add(d); acc = (acc + v.dot(d)) | 0; }
    for (i = 0; i < shapes.length; i++) { acc = (acc + shapes[i].area()) | 0; shapes[i].grow(k & 3); }
    for (i = 0; i < 4096; i++) ta[i] = (ta[i] * 5 + i + k) | 0;
    for (i = 1; i < 4096; i += 3) acc ^= ta[i] + ta[i - 1];
    var m = new Map();
    for (i = 0; i < words.length; i++) m.set(words[i], (m.get(words[i]) || 0) + i);
    acc = (acc + m.size) | 0;
    var re = /\.item-(\d+)[^{]*\{ color: #([0-9a-f]+); margin: (\d+)px/g, q;
    while ((q = re.exec(css))) acc = (acc + (+q[1]) + parseInt(q[2], 16) + (+q[3])) | 0;
    var s = words.slice().sort(function (a, b) { return a < b ? -1 : a > b ? 1 : 0; });
    acc = (acc * 31 + s[k % 400].charCodeAt(1)) | 0;
    acc = (acc + JSON.stringify(JSON.parse(JSON.stringify({ a: s.slice(0, 40), k: k }))).length) | 0;
  }
  return acc;
}

function pct(a, p) { return a[Math.min(a.length - 1, Math.floor(a.length * p))]; }
var t0, t1;
for (var pi = 0; pi < phases.length; pi++) {
  var ph = phases[pi];
  if (ph === 'load') {
    t0 = now();
    var a = load(Math.round(400 * scale), 0);
    t1 = now();
    out('R load ' + a);
    out('T load ' + (t1 - t0).toFixed(2));
  } else if (ph === 'steady') {
    var w = work(Math.round(60 * scale));       // warm-up
    t0 = now();
    w = (w * 31 + work(Math.round(200 * scale))) | 0;
    t1 = now();
    out('R steady ' + w);
    out('T steady ' + (t1 - t0).toFixed(2));
  } else if (ph === 'frames') {
    var fr = [], z = 0, kept = [], ft = [];
    z = work(40);
    for (var f = 0; f < 300 * scale; f++) {
      if (times) ft.push(mono());
      t0 = now();
      z = (z * 31 + work(1)) | 0;
      for (var g = 0; g < 2; g++) {
        var nf = make(10000 + f * 2 + g);
        kept.push(nf);
        for (var c = 0; c < 60; c++) z = (z + nf(c, 30)) | 0;
      }
      for (g = Math.max(0, kept.length - 40); g < kept.length; g++) z = (z + kept[g](f, 20)) | 0;
      fr.push(now() - t0);
    }
    if (times) {
      out('T ft ' + ft.map(function (t, i) { return t.toFixed(0) + ',' + (fr[i] * 1000).toFixed(0); }).join(' '));
      var off = mono() - now() * 1000;
      setTimeout(function () {
        out('T gc ' + gcs.map(function (e) { return (e.startTime * 1000 + off).toFixed(0) + ',' + (e.duration * 1000).toFixed(0) + ',' + e.detail.kind; }).join(' '));
      }, 20);
    }
    var tot = fr.reduce(function (a, b) { return a + b; }, 0);
    fr.sort(function (a, b) { return a - b; });
    out('R frames ' + z);
    out('T frames ' + tot.toFixed(2) + ' p50 ' + pct(fr, 0.5).toFixed(3) + ' p95 ' + pct(fr, 0.95).toFixed(3) +
      ' p99 ' + pct(fr, 0.99).toFixed(3) + ' max ' + fr[fr.length - 1].toFixed(3));
  }
}
