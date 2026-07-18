import { HandLandmarker, FilesetResolver } from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs";

/* ---------- tunable config (live-adjustable via settings panel) ---------- */

const CONFIG = {
  gap: 28,              // px between strings
  beadCount: 16,         // beads per string
  gravity: 0.55,         // downward pull
  reach: 1.0,            // multiplier on the hand's collision cushion
  volume: 0.4,           // master chime volume
  primaryColor: "#1A1816",
  accentColor: "#C4622D",
  accentAmount: 0.14,
  shapeMode: "mixed",    // 'circle' | 'square' | 'mixed' | 'glitter'
  scaleName: "pentatonic",
  tone: "chime",         // 'chime' | 'piano'
};

const SCALE_STEPS = {
  pentatonic: [0, 2, 4, 7, 9],
  major: [0, 2, 4, 5, 7, 9, 11],
  minor: [0, 2, 3, 5, 7, 8, 10],
};

const DAMPING = 0.985;
const CONSTRAINT_ITERATIONS = 4;
const HAND_PULL_STRENGTH = 0.14;
const HAND_EASE_SPEED = 0.22;
const CHIME_COOLDOWN_MS = 200;
const CHIME_MOTION_THRESHOLD = 3.2;

/* ---------- dom ---------- */

const video = document.getElementById("video");
const canvas = document.getElementById("curtain-canvas");
const ctx = canvas.getContext("2d");
const statusEl = document.getElementById("status");
const titleBlock = document.getElementById("title-block");
const muteBtn = document.getElementById("mute-toggle");
const permissionScreen = document.getElementById("permission-screen");
const startButton = document.getElementById("start-button");
const errorCopy = document.getElementById("error-copy");
const settingsToggle = document.getElementById("settings-toggle");
const settingsPanel = document.getElementById("settings-panel");
const gapSlider = document.getElementById("gap-slider");
const beadSlider = document.getElementById("bead-slider");
const gravitySlider = document.getElementById("gravity-slider");
const reachSlider = document.getElementById("reach-slider");
const volumeSlider = document.getElementById("volume-slider");
const primaryColorInput = document.getElementById("primary-color");
const accentColorInput = document.getElementById("accent-color");
const accentAmountSlider = document.getElementById("accent-amount-slider");
const shapeSelect = document.getElementById("shape-select");
const scaleSelect = document.getElementById("scale-select");
const toneSelect = document.getElementById("tone-select");

/* ---------- state ---------- */

let handLandmarker = null;
let strings = [];
let latestHands = [];
let running = false;
let handsPresentPrev = false;
let lastVideoTime = -1;
let statusTimeout = null;
let frameNow = 0;

let audioCtx = null;
let masterGain = null;
let muted = false;
let SCALE = [];

const pinchState = [
  { grabbedString: null, grabbedPoint: null, pinchAmount: 0, pos: null },
  { grabbedString: null, grabbedPoint: null, pinchAmount: 0, pos: null },
];

/* ---------- utils ---------- */

const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
const pick = (arr) => arr[(Math.random() * arr.length) | 0];

function shade(hex, amt) {
  const num = parseInt(hex.slice(1), 16);
  let r = (num >> 16) & 255, g = (num >> 8) & 255, b = num & 255;
  const t = amt < 0 ? 0 : 255;
  const p = Math.abs(amt);
  r = Math.round((t - r) * p + r);
  g = Math.round((t - g) * p + g);
  b = Math.round((t - b) * p + b);
  return `rgb(${r}, ${g}, ${b})`;
}

function convexHull(points) {
  if (points.length < 3) return points.slice();
  const pts = points.slice().sort((a, b) => a.x - b.x || a.y - b.y);
  const cross = (o, a, b) => (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);
  const lower = [];
  for (const p of pts) {
    while (lower.length >= 2 && cross(lower[lower.length - 2], lower[lower.length - 1], p) <= 0) lower.pop();
    lower.push(p);
  }
  const upper = [];
  for (let i = pts.length - 1; i >= 0; i--) {
    const p = pts[i];
    while (upper.length >= 2 && cross(upper[upper.length - 2], upper[upper.length - 1], p) <= 0) upper.pop();
    upper.push(p);
  }
  upper.pop();
  lower.pop();
  return lower.concat(upper);
}

function nearestPointOnSegment(a, b, p) {
  const abx = b.x - a.x;
  const aby = b.y - a.y;
  const len2 = abx * abx + aby * aby || 0.0001;
  let t = ((p.x - a.x) * abx + (p.y - a.y) * aby) / len2;
  t = clamp(t, 0, 1);
  return { x: a.x + abx * t, y: a.y + aby * t };
}

function nearestPointOnPolygon(hull, p) {
  let best = null;
  let bestDist = Infinity;
  let bestTangent = { x: 0, y: 0 };
  for (let i = 0; i < hull.length; i++) {
    const a = hull[i];
    const b = hull[(i + 1) % hull.length];
    const pt = nearestPointOnSegment(a, b, p);
    const d = Math.hypot(pt.x - p.x, pt.y - p.y);
    if (d < bestDist) {
      bestDist = d;
      best = pt;
      const ex = b.x - a.x;
      const ey = b.y - a.y;
      const elen = Math.hypot(ex, ey) || 1;
      bestTangent = { x: ex / elen, y: ey / elen };
    }
  }
  return { point: best, dist: bestDist, tangent: bestTangent };
}

function pointInPolygon(poly, p) {
  let inside = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const xi = poly[i].x, yi = poly[i].y, xj = poly[j].x, yj = poly[j].y;
    const intersect = yi > p.y !== yj > p.y && p.x < ((xj - xi) * (p.y - yi)) / (yj - yi) + xi;
    if (intersect) inside = !inside;
  }
  return inside;
}

function inflateHull(hull, centroid, amount) {
  return hull.map((pt) => {
    const dx = pt.x - centroid.x;
    const dy = pt.y - centroid.y;
    const len = Math.hypot(dx, dy) || 1;
    return { x: pt.x + (dx / len) * amount, y: pt.y + (dy / len) * amount };
  });
}

/* ---------- status ui ---------- */

function setStatus(text) {
  statusEl.textContent = text;
  statusEl.classList.add("visible");
  clearTimeout(statusTimeout);
  statusTimeout = setTimeout(() => statusEl.classList.remove("visible"), 3200);
}

function fadeTitleLater() {
  setTimeout(() => titleBlock.classList.add("faded"), 5000);
}

/* ---------- curtain construction ---------- */

function pickShape() {
  if (CONFIG.shapeMode === "circle") return "circle";
  if (CONFIG.shapeMode === "square") return "square";
  if (CONFIG.shapeMode === "glitter") return "glitter";
  return Math.random() < 0.35 ? "square" : "circle";
}

function pickColor() {
  const isAccent = Math.random() < CONFIG.accentAmount;
  const base = isAccent ? CONFIG.accentColor : CONFIG.primaryColor;
  return { color: shade(base, (Math.random() - 0.5) * 0.3), isAccent };
}

function buildCurtain(width, height) {
  if (!width || !height) return;
  strings = [];
  const beadCount = CONFIG.beadCount;
  const restLength = (height * 1.15) / (beadCount - 1);
  let x = CONFIG.gap / 2;
  let index = 0;
  while (x < width) {
    const depth = 0.65 + Math.random() * 0.55;
    const points = [];
    for (let i = 0; i < beadCount; i++) {
      const y = i * restLength;
      const { color } = pickColor();
      points.push({
        x, y, oldX: x, oldY: y,
        prevX: x, prevY: y,
        pinned: i === 0,
        grabbed: false,
        influence: 0,
        influenceGoal: 0,
        targetX: x, targetY: y,
        color,
        shape: pickShape(),
        size: 4.5 + Math.random() * 2.6,
        outwardOffset: 5 + Math.random() * 9,
        tangentJitter: (Math.random() - 0.5) * 20,
        shimmerPhase: Math.random() * Math.PI * 2,
        lastChimeAt: 0,
      });
    }
    strings.push({ anchorX: x, points, depth, restLength, index });
    x += CONFIG.gap;
    index++;
  }
}

function rebuildCurtainPreserveSize() {
  if (canvas.width > 0 && canvas.height > 0) buildCurtain(canvas.width, canvas.height);
}

function restyleExistingBeads() {
  for (const str of strings) {
    for (const p of str.points) {
      const { color } = pickColor();
      p.color = color;
      p.shape = pickShape();
    }
  }
}

/* ---------- hand geometry ---------- */

function buildHands(result) {
  const landmarkSets = (result && result.landmarks) || [];
  return landmarkSets.slice(0, 2).map((lm) => {
    const pts = lm.map((pt) => ({ x: pt.x * video.videoWidth, y: pt.y * video.videoHeight }));
    const hull = convexHull(pts);
    const centroid = pts.reduce(
      (acc, p) => ({ x: acc.x + p.x / pts.length, y: acc.y + p.y / pts.length }),
      { x: 0, y: 0 }
    );
    let radius = 0;
    for (const h of hull) radius = Math.max(radius, Math.hypot(h.x - centroid.x, h.y - centroid.y));

    // hand scale (wrist -> middle-finger knuckle) normalizes thresholds across
    // camera distance/resolution instead of using fixed pixel constants
    const handScale = Math.hypot(pts[0].x - pts[9].x, pts[0].y - pts[9].y) || 60;
    const cushion = clamp(handScale * 0.24 * CONFIG.reach, 10, 55);

    return {
      hull,
      inflatedHull: inflateHull(hull, centroid, cushion),
      centroid,
      radius,
      cushion,
      handScale,
      pinchThreshold: clamp(handScale * 0.32, 20, 70),
      releaseThreshold: clamp(handScale * 0.45, 28, 95),
      thumbTip: pts[4],
      indexTip: pts[8],
    };
  });
}

// beads only move when the hand's silhouette actually overlaps them — like a
// real curtain being parted, not a magnet pulling strands in from a distance
function computeHandInfluence(hands) {
  for (const str of strings) {
    for (let i = 1; i < str.points.length; i++) {
      const p = str.points[i];
      if (p.grabbed) {
        p.influenceGoal = 0;
        p.influence += (p.influenceGoal - p.influence) * HAND_EASE_SPEED;
        continue;
      }

      let touching = false;
      let bestPoint = null;
      let bestTangent = null;

      for (const h of hands) {
        const dCentroid = Math.hypot(p.x - h.centroid.x, p.y - h.centroid.y);
        if (dCentroid > h.radius + h.cushion + 25) continue;
        if (!pointInPolygon(h.inflatedHull, p)) continue;
        const { point, tangent } = nearestPointOnPolygon(h.hull, p);
        touching = true;
        bestPoint = point;
        bestTangent = tangent;
        break;
      }

      if (touching) {
        const nx = bestPoint.x - p.x;
        const ny = bestPoint.y - p.y;
        const len = Math.hypot(nx, ny) || 1;
        p.targetX = bestPoint.x + (nx / len) * p.outwardOffset + bestTangent.x * p.tangentJitter;
        p.targetY = bestPoint.y + (ny / len) * p.outwardOffset + bestTangent.y * p.tangentJitter;
      }
      p.influenceGoal = touching ? 1 : 0;
      p.influence += (p.influenceGoal - p.influence) * HAND_EASE_SPEED;
    }
  }
}

/* ---------- pinch / grab ---------- */

function updatePinch(hands, now) {
  for (let hi = 0; hi < 2; hi++) {
    const state = pinchState[hi];
    const hand = hands[hi];

    if (!hand) {
      if (state.grabbedString) releaseGrab(state);
      state.pinchAmount = 0;
      state.pos = null;
      continue;
    }

    const d = Math.hypot(hand.thumbTip.x - hand.indexTip.x, hand.thumbTip.y - hand.indexTip.y);
    const pinchPos = {
      x: (hand.thumbTip.x + hand.indexTip.x) / 2,
      y: (hand.thumbTip.y + hand.indexTip.y) / 2,
    };
    const threshold = state.grabbedString ? hand.releaseThreshold : hand.pinchThreshold;
    const isPinching = d < threshold;
    state.pos = pinchPos;
    state.pinchAmount = clamp(1 - d / (threshold * 1.6), 0, 1);

    if (isPinching && !state.grabbedString) {
      let nearestString = null;
      let nd = Infinity;
      for (const str of strings) {
        const dd = Math.abs(str.anchorX - pinchPos.x);
        if (dd < nd) {
          nd = dd;
          nearestString = str;
        }
      }
      if (nearestString) {
        let nearestPoint = null;
        let npd = Infinity;
        for (let i = 1; i < nearestString.points.length; i++) {
          const pt = nearestString.points[i];
          const dd = Math.hypot(pt.x - pinchPos.x, pt.y - pinchPos.y);
          if (dd < npd) {
            npd = dd;
            nearestPoint = pt;
          }
        }
        if (nearestPoint) {
          nearestPoint.grabbed = true;
          nearestPoint.oldX = nearestPoint.x;
          nearestPoint.oldY = nearestPoint.y;
          state.grabbedString = nearestString;
          state.grabbedPoint = nearestPoint;
          setStatus("string caught");
          playChime(nearestPoint, "pluck");
        }
      }
    } else if (isPinching && state.grabbedString) {
      const p = state.grabbedPoint;
      p.oldX = p.x;
      p.oldY = p.y;
      p.x = pinchPos.x;
      p.y = pinchPos.y;
    } else if (!isPinching && state.grabbedString) {
      releaseGrab(state);
    }
  }
}

function releaseGrab(state) {
  if (state.grabbedPoint) {
    state.grabbedPoint.grabbed = false;
    setStatus("released");
  }
  state.grabbedString = null;
  state.grabbedPoint = null;
}

/* ---------- physics ---------- */

function stepPhysics(t) {
  const now = performance.now();
  for (const str of strings) {
    const { points, depth, restLength } = str;

    for (let i = 1; i < points.length; i++) {
      const p = points[i];
      if (p.grabbed) continue;

      const sway = Math.sin(t * 0.0009 + str.index * 0.4 + i * 0.25) * 0.045 * depth;
      let ax = sway;
      let ay = CONFIG.gravity * depth;

      if (p.influence > 0.01) {
        ax += (p.targetX - p.x) * HAND_PULL_STRENGTH * p.influence;
        ay += (p.targetY - p.y) * HAND_PULL_STRENGTH * p.influence;
      }

      const vx = (p.x - p.oldX) * DAMPING;
      const vy = (p.y - p.oldY) * DAMPING;
      const nx = p.x + vx + ax;
      const ny = p.y + vy + ay;
      p.oldX = p.x;
      p.oldY = p.y;
      p.x = nx;
      p.y = ny;
    }

    for (let k = 0; k < CONSTRAINT_ITERATIONS; k++) {
      for (let i = 0; i < points.length - 1; i++) {
        const a = points[i];
        const b = points[i + 1];
        const dx = b.x - a.x;
        const dy = b.y - a.y;
        const dist = Math.hypot(dx, dy) || 0.0001;
        const diff = (restLength - dist) / dist;
        const moveA = a.pinned || a.grabbed ? 0 : 1;
        const moveB = b.pinned || b.grabbed ? 0 : 1;
        const sum = moveA + moveB;
        if (sum === 0) continue;
        a.x -= dx * diff * (moveA / sum);
        a.y -= dy * diff * (moveA / sum);
        b.x += dx * diff * (moveB / sum);
        b.y += dy * diff * (moveB / sum);
      }
      points[0].x = str.anchorX;
      points[0].y = 0;
    }

    for (let i = 1; i < points.length; i++) {
      const p = points[i];
      const moved = Math.hypot(p.x - p.prevX, p.y - p.prevY);
      if (moved > CHIME_MOTION_THRESHOLD && now - p.lastChimeAt > CHIME_COOLDOWN_MS) {
        if (p.grabbed) {
          playChime(p, "pluck");
          p.lastChimeAt = now;
        } else if (p.influence > 0.08) {
          playChime(p, "wrap");
          p.lastChimeAt = now;
        }
      }
      p.prevX = p.x;
      p.prevY = p.y;
    }
  }
}

/* ---------- render ---------- */

function drawSparkle(x, y, size, color, alpha) {
  ctx.save();
  ctx.translate(x, y);
  ctx.globalAlpha = alpha;
  ctx.fillStyle = color;
  ctx.beginPath();
  ctx.moveTo(0, -size);
  ctx.lineTo(size * 0.28, -size * 0.28);
  ctx.lineTo(size, 0);
  ctx.lineTo(size * 0.28, size * 0.28);
  ctx.lineTo(0, size);
  ctx.lineTo(-size * 0.28, size * 0.28);
  ctx.lineTo(-size, 0);
  ctx.lineTo(-size * 0.28, -size * 0.28);
  ctx.closePath();
  ctx.fill();
  ctx.restore();
}

function render(now) {
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  for (const str of strings) {
    const { points, depth } = str;

    ctx.beginPath();
    ctx.moveTo(points[0].x, points[0].y);
    for (let i = 1; i < points.length; i++) ctx.lineTo(points[i].x, points[i].y);
    ctx.strokeStyle = `rgba(26, 24, 22, ${0.22 * depth})`;
    ctx.lineWidth = 1.2;
    ctx.stroke();

    for (let i = 1; i < points.length; i++) {
      const p = points[i];
      const size = p.size * (0.85 + depth * 0.25);
      const baseAlpha = 0.6 * depth + 0.15;

      if (p.shape === "glitter") {
        const shimmer = 0.65 + 0.35 * Math.sin((now || 0) * 0.004 + p.shimmerPhase);
        drawSparkle(p.x, p.y, size * 1.5, p.color, baseAlpha * shimmer);
        continue;
      }

      ctx.globalAlpha = baseAlpha;
      ctx.fillStyle = p.color;
      if (p.shape === "circle") {
        ctx.beginPath();
        ctx.arc(p.x, p.y, size, 0, Math.PI * 2);
        ctx.fill();
      } else {
        ctx.fillRect(p.x - size, p.y - size, size * 2, size * 2);
      }
    }
  }
  ctx.globalAlpha = 1;

  for (const state of pinchState) {
    if (!state.pos || state.pinchAmount <= 0.02) continue;
    const r = 14 - state.pinchAmount * 7;
    ctx.beginPath();
    ctx.arc(state.pos.x, state.pos.y, r, 0, Math.PI * 2);
    ctx.strokeStyle = state.grabbedString ? "rgba(235, 70, 4, 0.85)" : "rgba(26, 24, 22, 0.4)";
    ctx.lineWidth = 2;
    ctx.stroke();
  }
}

/* ---------- audio ---------- */

function buildScale(baseFreq, octaves) {
  const steps = SCALE_STEPS[CONFIG.scaleName] || SCALE_STEPS.pentatonic;
  const notes = [];
  for (let o = 0; o < octaves; o++) {
    for (const step of steps) notes.push(baseFreq * Math.pow(2, o + step / 12));
  }
  return notes;
}

function initAudio() {
  if (audioCtx) return;
  audioCtx = new (window.AudioContext || window.webkitAudioContext)();
  masterGain = audioCtx.createGain();
  masterGain.gain.value = muted ? 0 : CONFIG.volume;
  masterGain.connect(audioCtx.destination);
  SCALE = buildScale(220, 3);

  // some browsers still leave the context suspended after a click (strict
  // autoplay policies, a "sound blocked" site setting, etc). fall back to
  // resuming on the next tap anywhere, and tell the user plainly.
  setTimeout(() => {
    if (audioCtx.state !== "running") {
      setStatus("tap anywhere for sound");
      const resumeOnce = () => {
        audioCtx.resume();
        document.removeEventListener("pointerdown", resumeOnce);
      };
      document.addEventListener("pointerdown", resumeOnce);
    }
  }, 900);
}

function playChime(bead, type) {
  if (!audioCtx || muted) return;
  if (audioCtx.state === "suspended") audioCtx.resume();
  const xNorm = clamp(bead.x / canvas.width, 0, 1);
  const idx = Math.floor(xNorm * (SCALE.length - 1));
  const yNorm = clamp(bead.y / canvas.height, 0, 1);
  const freq = SCALE[idx] * (1 + (0.5 - yNorm) * 0.02);

  const now = audioCtx.currentTime;
  const osc = audioCtx.createOscillator();
  const gain = audioCtx.createGain();

  const piano = CONFIG.tone === "piano";
  osc.type = piano ? "triangle" : type === "pluck" ? "triangle" : "sine";
  osc.frequency.setValueAtTime(freq, now);
  if (type === "pluck" || piano) osc.frequency.exponentialRampToValueAtTime(freq * 0.985, now + 0.3);

  const peak = type === "pluck" ? 0.55 : 0.4;
  const decay = piano ? 0.4 : type === "pluck" ? 0.55 : 0.85;
  gain.gain.setValueAtTime(0.0001, now);
  gain.gain.exponentialRampToValueAtTime(peak, now + (piano ? 0.006 : 0.012));
  gain.gain.exponentialRampToValueAtTime(0.0001, now + decay);

  osc.connect(gain);
  gain.connect(masterGain);
  osc.start(now);
  osc.stop(now + decay + 0.05);
}

muteBtn.addEventListener("click", () => {
  muted = !muted;
  muteBtn.setAttribute("aria-pressed", String(muted));
  muteBtn.querySelector(".label").textContent = muted ? "sound off" : "sound on";
  muteBtn.querySelector(".icon").textContent = muted ? "♮" : "♪";
  if (audioCtx && masterGain) {
    masterGain.gain.setTargetAtTime(muted ? 0 : CONFIG.volume, audioCtx.currentTime, 0.05);
    if (!muted) playChime({ x: canvas.width / 2, y: canvas.height / 2 }, "wrap");
  }
});

/* ---------- settings panel ---------- */

settingsToggle.addEventListener("click", () => {
  settingsPanel.classList.toggle("open");
});

gapSlider.addEventListener("input", () => {
  CONFIG.gap = Number(gapSlider.value);
  rebuildCurtainPreserveSize();
});

beadSlider.addEventListener("input", () => {
  CONFIG.beadCount = Number(beadSlider.value);
  rebuildCurtainPreserveSize();
});

gravitySlider.addEventListener("input", () => {
  CONFIG.gravity = Number(gravitySlider.value);
});

reachSlider.addEventListener("input", () => {
  CONFIG.reach = Number(reachSlider.value);
});

volumeSlider.addEventListener("input", () => {
  CONFIG.volume = Number(volumeSlider.value);
  if (audioCtx && masterGain && !muted) masterGain.gain.setTargetAtTime(CONFIG.volume, audioCtx.currentTime, 0.05);
});

primaryColorInput.addEventListener("input", () => {
  CONFIG.primaryColor = primaryColorInput.value;
  restyleExistingBeads();
});

accentColorInput.addEventListener("input", () => {
  CONFIG.accentColor = accentColorInput.value;
  restyleExistingBeads();
});

accentAmountSlider.addEventListener("input", () => {
  CONFIG.accentAmount = Number(accentAmountSlider.value);
  restyleExistingBeads();
});

shapeSelect.addEventListener("change", () => {
  CONFIG.shapeMode = shapeSelect.value;
  restyleExistingBeads();
});

scaleSelect.addEventListener("change", () => {
  CONFIG.scaleName = scaleSelect.value;
  if (audioCtx) SCALE = buildScale(220, 3);
});

toneSelect.addEventListener("change", () => {
  CONFIG.tone = toneSelect.value;
});

/* ---------- hand presence status ---------- */

function updateHandPresenceStatus(hands) {
  const present = hands.length > 0;
  if (present && !handsPresentPrev) setStatus("tracking your hand");
  if (!present && handsPresentPrev) setStatus("curtain settling");
  handsPresentPrev = present;
}

/* ---------- main loop ---------- */

function loop(now) {
  requestAnimationFrame(loop);
  if (!running) return;
  frameNow = now;

  if (video.readyState >= 2 && video.currentTime !== lastVideoTime) {
    lastVideoTime = video.currentTime;
    const result = handLandmarker.detectForVideo(video, now);
    latestHands = buildHands(result);
    updateHandPresenceStatus(latestHands);
  }

  updatePinch(latestHands, now);
  computeHandInfluence(latestHands);
  stepPhysics(now);
  render(now);
}

/* ---------- setup ---------- */

async function loadHandLandmarker() {
  const vision = await FilesetResolver.forVisionTasks(
    "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm"
  );
  return HandLandmarker.createFromOptions(vision, {
    baseOptions: {
      modelAssetPath:
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
      delegate: "GPU",
    },
    runningMode: "VIDEO",
    numHands: 2,
  });
}

function showError(err) {
  console.error(err);
  let msg = "something went wrong starting the camera.";
  if (err && err.name === "NotAllowedError") msg = "camera access was denied. allow camera permissions for this site and reload.";
  else if (err && err.name === "NotFoundError") msg = "no camera was found on this device.";
  else if (err && err.name === "NotReadableError") msg = "the camera is already in use by another application.";
  else if (err && err.message) msg = err.message.toLowerCase();
  errorCopy.textContent = msg;
}

async function start() {
  errorCopy.textContent = "";

  // create + resume the AudioContext synchronously, inside the click handler,
  // before any awaits — otherwise the browser can drop the "user gesture" link
  // (e.g. during the camera permission prompt) and the context stays suspended
  initAudio();
  audioCtx.resume();

  try {
    const modelPromise = loadHandLandmarker();

    const stream = await navigator.mediaDevices.getUserMedia({
      video: {
        width: { ideal: window.innerWidth },
        height: { ideal: window.innerHeight },
        facingMode: "user",
      },
      audio: false,
    });

    video.srcObject = stream;
    await video.play();
    await new Promise((resolve) => {
      if (video.videoWidth > 0) resolve();
      else video.onloadedmetadata = () => resolve();
    });

    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    buildCurtain(canvas.width, canvas.height);

    handLandmarker = await modelPromise;
    audioCtx.resume();

    permissionScreen.classList.add("hidden");
    running = true;
    setStatus("curtain ready, reach in");
    fadeTitleLater();
    playChime({ x: canvas.width * 0.5, y: canvas.height * 0.3 }, "wrap");
  } catch (err) {
    showError(err);
  }
}

startButton.addEventListener("click", start);
requestAnimationFrame(loop);
