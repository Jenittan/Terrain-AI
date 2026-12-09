/*
 * Animated Topographic Contour Background
 * Seeded 2D gradient noise + Marching Squares contour extraction on HTML5 Canvas.
 * Strictly renders Deep Forest Green (#183D32) contour lines over transparent/off-white (#F7F7F2).
 */
(function () {
  "use strict";

  var COLOR_RGB = "24, 61, 50";

  function mulberry32(seed) {
    var t = seed >>> 0;
    return function () {
      t += 0x6D2B79F5;
      var r = Math.imul(t ^ (t >>> 15), 1 | t);
      r ^= r + Math.imul(r ^ (r >>> 7), 61 | r);
      return ((r ^ (r >>> 14)) >>> 0) / 4294967296;
    };
  }

  function createNoise2D(seed) {
    var rand = mulberry32(seed);
    var p = new Uint8Array(256);
    var i;
    for (i = 0; i < 256; i++) {
      p[i] = i;
    }
    for (i = 255; i > 0; i--) {
      var j = Math.floor(rand() * (i + 1));
      var tmp = p[i];
      p[i] = p[j];
      p[j] = tmp;
    }
    var perm = new Uint8Array(512);
    for (i = 0; i < 512; i++) {
      perm[i] = p[i & 255];
    }

    var grads = [
      [1, 1], [-1, 1], [1, -1], [-1, -1],
      [1, 0], [-1, 0], [0, 1], [0, -1]
    ];

    function fade(t) {
      return t * t * t * (t * (t * 6 - 15) + 10);
    }

    function lerp(a, b, t) {
      return a + t * (b - a);
    }

    function dot(gIdx, x, y) {
      var g = grads[gIdx & 7];
      return g[0] * x + g[1] * y;
    }

    return function noise(x, y) {
      var xi = Math.floor(x);
      var yi = Math.floor(y);
      var xf = x - xi;
      var yf = y - yi;

      var X = xi & 255;
      var Y = yi & 255;

      var u = fade(xf);
      var v = fade(yf);

      var aa = perm[perm[X] + Y];
      var ab = perm[perm[X] + Y + 1];
      var ba = perm[perm[X + 1] + Y];
      var bb = perm[perm[X + 1] + Y + 1];

      var x1 = lerp(dot(aa, xf, yf), dot(ba, xf - 1, yf), u);
      var x2 = lerp(dot(ab, xf, yf - 1), dot(bb, xf - 1, yf - 1), u);
      return lerp(x1, x2, v);
    };
  }

  function interp(t, v1, v2, c1, c2) {
    var denom = v2 - v1;
    if (Math.abs(denom) < 1e-6) {
      return (c1 + c2) * 0.5;
    }
    var ratio = (t - v1) / denom;
    if (ratio < 0) ratio = 0;
    if (ratio > 1) ratio = 1;
    return c1 + ratio * (c2 - c1);
  }

  function TopoLayer(canvas) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.variant = canvas.getAttribute("data-topo") || "subtle";
    this.seed = parseInt(canvas.getAttribute("data-seed") || "1832", 10);
    this.noise = createNoise2D(this.seed);

    this.width = 0;
    this.height = 0;
    this.dpr = 1;
    this.cols = 0;
    this.rows = 0;
    this.cellSize = 22;
    this.field = new Float32Array(0);

    this.time = 0;
    this.isVisible = true;
    this.lastFrameTs = 0;
    this.rafId = null;

    this.pointer = { x: -9999, y: -9999, targetActive: 0, active: 0 };
    this.ripples = [];

    this.reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    this.isFinePointer = window.matchMedia("(pointer: fine)").matches && window.innerWidth > 768;

    this.resize();
    this.bindEvents();
    this.drawFrame(0);
    if (!this.reducedMotion) {
      this.start();
    }
  }

  TopoLayer.prototype.resize = function () {
    var rect = this.canvas.parentElement
      ? this.canvas.parentElement.getBoundingClientRect()
      : { width: window.innerWidth, height: window.innerHeight };

    this.width = Math.max(1, Math.floor(rect.width || window.innerWidth));
    this.height = Math.max(1, Math.floor(rect.height || window.innerHeight));
    this.dpr = Math.min(window.devicePixelRatio || 1, 1.75);

    this.canvas.width = Math.floor(this.width * this.dpr);
    this.canvas.height = Math.floor(this.height * this.dpr);
    this.canvas.style.width = this.width + "px";
    this.canvas.style.height = this.height + "px";

    this.isFinePointer = window.matchMedia("(pointer: fine)").matches && window.innerWidth > 768;
    this.cellSize = this.width < 640 ? 24 : (this.variant === "prominent" ? 18 : 24);
    this.cols = Math.ceil(this.width / this.cellSize) + 2;
    this.rows = Math.ceil(this.height / this.cellSize) + 2;
    this.field = new Float32Array(this.cols * this.rows);
  };

  TopoLayer.prototype.bindEvents = function () {
    var self = this;

    if (typeof IntersectionObserver !== "undefined") {
      var io = new IntersectionObserver(
        function (entries) {
          entries.forEach(function (entry) {
            self.isVisible = entry.isIntersecting;
            if (self.isVisible && !self.reducedMotion && !self.rafId) {
              self.start();
            }
          });
        },
        { threshold: 0.02 }
      );
      io.observe(this.canvas);
    }

    if (this.variant === "prominent" && this.isFinePointer && !this.reducedMotion) {
      window.addEventListener(
        "mousemove",
        function (e) {
          var rect = self.canvas.getBoundingClientRect();
          if (e.clientY >= rect.top && e.clientY <= rect.bottom && e.clientX >= rect.left && e.clientX <= rect.right) {
            self.pointer.x = e.clientX - rect.left;
            self.pointer.y = e.clientY - rect.top;
            self.pointer.targetActive = 1;
          } else {
            self.pointer.targetActive = 0;
          }
        },
        { passive: true }
      );

      window.addEventListener(
        "click",
        function (e) {
          if (e.target && (e.target.closest("a, button, input, select, textarea, form"))) {
            return;
          }
          var rect = self.canvas.getBoundingClientRect();
          if (e.clientY >= rect.top && e.clientY <= rect.bottom && e.clientX >= rect.left && e.clientX <= rect.right) {
            self.ripples.push({
              x: e.clientX - rect.left,
              y: e.clientY - rect.top,
              radius: 8,
              strength: 0.22
            });
            if (self.ripples.length > 3) {
              self.ripples.shift();
            }
          }
        },
        { passive: true }
      );
    }
  };

  TopoLayer.prototype.computeField = function () {
    var cols = this.cols;
    var rows = this.rows;
    var cell = this.cellSize;
    var scale = this.variant === "prominent" ? 0.0029 : 0.0022;
    var driftX = this.time * 0.14;
    var driftY = this.time * 0.09;

    this.pointer.active += (this.pointer.targetActive - this.pointer.active) * 0.08;
    var usePointer = this.isFinePointer && this.pointer.active > 0.01;
    var px = this.pointer.x;
    var py = this.pointer.y;
    var pRadiusSq = 185 * 185;

    var r;
    for (r = this.ripples.length - 1; r >= 0; r--) {
      this.ripples[r].radius += 3.2;
      this.ripples[r].strength *= 0.965;
      if (this.ripples[r].strength < 0.008) {
        this.ripples.splice(r, 1);
      }
    }

    var idx = 0;
    for (var y = 0; y < rows; y++) {
      var wy = y * cell;
      for (var x = 0; x < cols; x++) {
        var wx = x * cell;
        var nx = wx * scale + driftX;
        var ny = wy * scale + driftY;

        // Two-octave organic terrain elevation
        var val =
          this.noise(nx, ny) * 0.68 +
          this.noise(nx * 2.05 + 17.3, ny * 2.05 - 11.7) * 0.32;

        // Subtle directional ridge bias
        val += Math.sin((wx * 0.0014) + (wy * 0.0011) + this.time * 0.04) * 0.08;

        if (usePointer) {
          var dx = wx - px;
          var dy = wy - py;
          var d2 = dx * dx + dy * dy;
          if (d2 < pRadiusSq) {
            var falloff = Math.exp(-d2 / (2 * 88 * 88));
            val += falloff * 0.24 * this.pointer.active;
          }
        }

        for (r = 0; r < this.ripples.length; r++) {
          var rp = this.ripples[r];
          var rx = wx - rp.x;
          var ry = wy - rp.y;
          var dist = Math.sqrt(rx * rx + ry * ry);
          var band = Math.abs(dist - rp.radius);
          if (band < 70) {
            val += Math.cos((band / 70) * Math.PI * 0.5) * rp.strength;
          }
        }

        this.field[idx++] = val;
      }
    }
  };

  TopoLayer.prototype.drawContours = function () {
    var ctx = this.ctx;
    var cols = this.cols;
    var rows = this.rows;
    var cell = this.cellSize;
    var field = this.field;

    ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
    ctx.clearRect(0, 0, this.width, this.height);

    var levelCount = this.variant === "prominent" ? 13 : 9;
    var minVal = -0.58;
    var maxVal = 0.58;
    var step = (maxVal - minVal) / (levelCount - 1);

    var minorAlpha = this.variant === "prominent" ? 0.115 : 0.055;
    var majorAlpha = this.variant === "prominent" ? 0.23 : 0.095;

    ctx.lineCap = "round";
    ctx.lineJoin = "round";

    for (var l = 0; l < levelCount; l++) {
      var threshold = minVal + l * step;
      var isMajor = l % 4 === 1;

      ctx.beginPath();
      ctx.strokeStyle = "rgba(" + COLOR_RGB + ", " + (isMajor ? majorAlpha : minorAlpha) + ")";
      ctx.lineWidth = isMajor ? 1.3 : 0.8;

      for (var y = 0; y < rows - 1; y++) {
        var rowOffset = y * cols;
        var nextRowOffset = (y + 1) * cols;
        var py = y * cell;
        var ny = py + cell;

        for (var x = 0; x < cols - 1; x++) {
          var v0 = field[rowOffset + x];
          var v1 = field[rowOffset + x + 1];
          var v2 = field[nextRowOffset + x + 1];
          var v3 = field[nextRowOffset + x];

          var state = 0;
          if (v0 >= threshold) state |= 8;
          if (v1 >= threshold) state |= 4;
          if (v2 >= threshold) state |= 2;
          if (v3 >= threshold) state |= 1;

          if (state === 0 || state === 15) {
            continue;
          }

          var px = x * cell;
          var nx = px + cell;

          var topX = interp(threshold, v0, v1, px, nx);
          var rightY = interp(threshold, v1, v2, py, ny);
          var bottomX = interp(threshold, v3, v2, px, nx);
          var leftY = interp(threshold, v0, v3, py, ny);

          switch (state) {
            case 1:
            case 14:
              ctx.moveTo(px, leftY);
              ctx.lineTo(bottomX, ny);
              break;
            case 2:
            case 13:
              ctx.moveTo(bottomX, ny);
              ctx.lineTo(nx, rightY);
              break;
            case 3:
            case 12:
              ctx.moveTo(px, leftY);
              ctx.lineTo(nx, rightY);
              break;
            case 4:
            case 11:
              ctx.moveTo(topX, py);
              ctx.lineTo(nx, rightY);
              break;
            case 5:
              ctx.moveTo(px, leftY);
              ctx.lineTo(topX, py);
              ctx.moveTo(bottomX, ny);
              ctx.lineTo(nx, rightY);
              break;
            case 6:
            case 9:
              ctx.moveTo(topX, py);
              ctx.lineTo(bottomX, ny);
              break;
            case 7:
            case 8:
              ctx.moveTo(px, leftY);
              ctx.lineTo(topX, py);
              break;
            case 10:
              ctx.moveTo(topX, py);
              ctx.lineTo(nx, rightY);
              ctx.moveTo(px, leftY);
              ctx.lineTo(bottomX, ny);
              break;
          }
        }
      }
      ctx.stroke();
    }

    // Softly fade outer edges into the page background
    ctx.save();
    ctx.globalCompositeOperation = "destination-in";
    var edgeGrad = ctx.createRadialGradient(
      this.width * 0.5,
      this.height * 0.45,
      Math.min(this.width, this.height) * 0.16,
      this.width * 0.5,
      this.height * 0.5,
      Math.max(this.width, this.height) * 0.72
    );
    edgeGrad.addColorStop(0, "rgba(24, 61, 50, 1)");
    edgeGrad.addColorStop(0.75, "rgba(24, 61, 50, 0.78)");
    edgeGrad.addColorStop(1, "rgba(24, 61, 50, 0)");
    ctx.fillStyle = edgeGrad;
    ctx.fillRect(0, 0, this.width, this.height);
    ctx.restore();
  };

  TopoLayer.prototype.drawFrame = function (dt) {
    this.time += dt * 0.00016;
    this.computeField();
    this.drawContours();
  };

  TopoLayer.prototype.start = function () {
    var self = this;
    if (this.rafId) {
      return;
    }

    function tick(ts) {
      if (!self.isVisible || document.hidden || self.reducedMotion) {
        self.rafId = null;
        return;
      }

      if (!self.lastFrameTs) {
        self.lastFrameTs = ts;
      }

      var dt = ts - self.lastFrameTs;
      if (dt >= 33) {
        self.lastFrameTs = ts;
        self.drawFrame(Math.min(dt, 100));
      }

      self.rafId = window.requestAnimationFrame(tick);
    }

    this.rafId = window.requestAnimationFrame(tick);
  };

  document.addEventListener("DOMContentLoaded", function () {
    var canvases = document.querySelectorAll("canvas.topo-canvas");
    if (!canvases.length) {
      return;
    }

    var layers = [];
    canvases.forEach(function (canvas) {
      layers.push(new TopoLayer(canvas));
    });

    var resizeTimer = null;
    window.addEventListener(
      "resize",
      function () {
        clearTimeout(resizeTimer);
        resizeTimer = setTimeout(function () {
          layers.forEach(function (layer) {
            layer.resize();
            layer.drawFrame(0);
          });
        }, 160);
      },
      { passive: true }
    );

    document.addEventListener("visibilitychange", function () {
      if (!document.hidden) {
        layers.forEach(function (layer) {
          if (layer.isVisible && !layer.reducedMotion && !layer.rafId) {
            layer.lastFrameTs = 0;
            layer.start();
          }
        });
      }
    });
  });
})();
