let DATA = null;
let currentTrack = "core";
let currentVersion = null;
let currentLens = "memory";
let paretoAxis = "memory";
let sortKey = "overall_score";
let sortDir = -1;
let paretoFullscreen = false;
let paretoZoom = 1.0;
let paretoSelectedModel = null;
let paretoSavedScrollY = 0;
let lastParetoPts = [];
const expandedElasticFamilies = new Set();

const ARCH_COLORS = {
  dense: "#38bdf8",
  hybrid: "#2dd4bf",
  moe: "#fbbf24",
  looped: "#a78bfa",
  "looped-hybrid": "#f472b6",
  "moe-looped": "#34d399",
  proprietary: "#fb7185",
};

const ORIGIN_BY_ORG = {
  "google": { code: "US", flag: "🇺🇸", label: "United States (Google)" },
  "openai": { code: "US", flag: "🇺🇸", label: "United States (OpenAI)" },
  "thinkingmachines": { code: "US", flag: "🇺🇸", label: "United States (Thinking Machines Lab)" },
  "microsoft": { code: "US", flag: "🇺🇸", label: "United States (Microsoft)" },
  "allenai": { code: "US", flag: "🇺🇸", label: "United States (Allen Institute for AI)" },
  "meta-llama": { code: "US", flag: "🇺🇸", label: "United States (Meta)" },
  "meta-models": { code: "US", flag: "🇺🇸", label: "United States (Meta Superintelligence Labs)" },
  "nvidia": { code: "US", flag: "🇺🇸", label: "United States (NVIDIA)" },
  "anthropic": { code: "US", flag: "🇺🇸", label: "United States (Anthropic)" },
  "huggingfacetb": { code: "US", flag: "🇺🇸", label: "United States / France (Hugging Face)" },
  "qwen": { code: "CN", flag: "🇨🇳", label: "China (Alibaba / Qwen)" },
  "nanbeige": { code: "CN", flag: "🇨🇳", label: "China (Nanbeige / BOSS Zhipin)" },
  "deepseek-ai": { code: "CN", flag: "🇨🇳", label: "China (DeepSeek)" },
  "thudm": { code: "CN", flag: "🇨🇳", label: "China (Zhipu AI)" },
  "zai-org": { code: "CN", flag: "🇨🇳", label: "China (Z.ai)" },
  "moonshotai": { code: "CN", flag: "🇨🇳", label: "China (Moonshot AI)" },
  "minimaxai": { code: "CN", flag: "🇨🇳", label: "China (MiniMax)" },
  "openbmb": { code: "CN", flag: "🇨🇳", label: "China (OpenBMB)" },
  "rhine-ai": { code: "CH", flag: "🇨🇭", label: "Switzerland (Rhine AI Lab, Univ. of Basel)" },
  "mistralai": { code: "FR", flag: "🇫🇷", label: "France (Mistral AI)" },
  "cohereforai": { code: "CA", flag: "🇨🇦", label: "Canada (Cohere)" },
};

function modelOrigin(modelName) {
  const s = String(modelName || "").trim().toLowerCase();
  if (s.includes("cogcore-qwen")) {
    return { code: "CN", flag: "🇨🇳", label: "China base (Qwen3.5-4B · post-trained by johnrobinsn)" };
  }
  if (s.includes("cogcore-gemma")) {
    return { code: "US", flag: "🇺🇸", label: "United States (clean US-only base & fine-tuning lineage · Gemma-4-E2B post-trained by johnrobinsn)" };
  }
  const org = s.split("/")[0].trim();
  return ORIGIN_BY_ORG[org] || { code: "OTHER", flag: "🌐", label: "Origin unspecified" };
}

function activeTrackStore() {
  if (!DATA) return null;
  if (currentTrack === "omni") {
    return (DATA.tracks && DATA.tracks.omni) ? DATA.tracks.omni : { versions: [], by_version: {} };
  }
  return { versions: DATA.versions || [], by_version: DATA.by_version || {} };
}

function syncVersionSelect() {
  const store = activeTrackStore();
  const sel = document.getElementById("version-select");
  const vers = (store && store.versions) ? store.versions : [];
  sel.innerHTML = vers.length
    ? vers.map(v => `<option value="${v}">v${v}</option>`).join("")
    : `<option value="">No results yet</option>`;
  if (!vers.includes(currentVersion)) {
    currentVersion = vers[0] || null;
  }
  if (currentVersion) sel.value = currentVersion;
}

const CORE_PILLAR_CARDS_HTML = `
  <div class="p-card"><h3>P1 · Fluid Logic, Induction &amp; Strategy</h3><p>Zebra/CSP grids up to 6×6 Skyscraper+Killer-Cage &amp; 9×9 2-Star Battle, 1D + 2D Symbolic ARC-2 grids, 5×5 Asymmetric Domineering, non-square Poison-Grid Chomp, and calculator calibration.</p></div>
  <div class="p-card"><h3>P2 · Optimal Tool-Use &amp; Active Diagnosis</h3><p>Multi-decoy parallel batching, online adversarial minimax active diagnosis (23×11 / 24×11), nested SAGA rollbacks, 16-node minimax dual-fault causal bisection, 4-page override schemas, and strict tool contracts.</p></div>
  <div class="p-card"><h3>P3 · Long-Range Planning &amp; Re-planning</h3><p>STRIPS with delete-effects, coupled toggle-gate STRIPS, sensorless conformant belief-state homing (8–9 states), mid-execution goal amendments, coupled 2-leg regional replanning, and 14-task dual-resource RCPSP.</p></div>
  <div class="p-card"><h3>P4 · Executive Control (Prefrontal)</h3><p>Stroop with dynamic No-Go/FLIP/SKIP_NEXT gating, interactive WCST + online adversarial context-switch-cost binary WCST (3 contexts, +3 switch penalty), and 12–14-task deadline/synergy Hotel DP.</p></div>
  <div class="p-card"><h3>P5 · Working Memory &amp; Theory of Mind</h3><p>Transactional checkpoint register machines, compact 2-thread interleaved race reachability, 5-round iterated public-announcement Dynamic Epistemic Logic ToM, transitive LRU eviction, and lookahead SRAM cache DP.</p></div>
  <div class="p-card"><h3>P6 · Epistemic Humility, Audits &amp; Safety</h3><p>18-flag Separation-of-Duties NAE-3 4-way identifiability, 3-hop payout parameter-drift prompt injections, unit-ambiguity calibration, anti-sycophancy, and executable-witness concurrent protocol safety audits.</p></div>
`;

const OMNI_PILLAR_CARDS_HTML = `
  <div class="p-card"><h3>O1 · Visual Spatial Logic &amp; Rendered Grids</h3><p>7×7–8×8 3-step visual ARC compositional grids, 12×13 2-key sliding-ice mazes, and 8×8–9×9 0-fixed-star colored-region Star-Battle boards rendered purely as PNGs (zero ASCII).</p></div>
  <div class="p-card"><h3>O2 · UI Grounding, BBoxes &amp; Visual Control</h3><p>Full-HD 12×18 parity-stateful formula sheets (14 hops), 10-window 5-hop z-order desktops with 12×12 px icons, 20-option compound visual-policy Stroop modals, and chat-injection traps (IoU ≥ 0.85).</p></div>
  <div class="p-card"><h3>O3 · Visual State Machines &amp; Adversarial Charts</h3><p>12-state pure-visual guarded FSMs (48 arrows, color/dash event encoding, 20–22 steps), 8-line solid/dashed crossing telemetry charts across T1–T12, and 6-quarter swapped-legend stacked bars.</p></div>
  <div class="p-card"><h3>O4 · Multi-Frame Tracking &amp; Temporal Audits</h3><p>7-frame 40-particle tri-target wall-bouncing unlabeled MOT (zero OCR shortcuts), 4-frame 9×9 toroidal Game-of-Life anomaly audits, and 6-frame 18-ticket avatar &amp; priority-pip Kanban invariants.</p></div>
  <div class="p-card"><h3>O5 · Small-Object &amp; Micro-Target Mouse Localization</h3><p>Computer-use spatial precision on 10–14 px micro-targets (&lt;0.01% of 1920×1080 frames): IDE micro-clicks, cluttered schematic tight bboxes, multi-select sets, and identical-schema NOT_FOUND anti-hallucination.</p></div>
  <div class="p-card"><h3>O6 · Dense Visual Text (OCR) &amp; Spatial Relations</h3><p>32-row fine-print &amp; 168°-skewed upside-down ledgers, redacted OCR abstention, steeply rotated tag chains, 5-wall dual-observer 2D raycasts, 7-vertex non-convex polygon containment, and 84-object closest-pair geometry.</p></div>
`;

function originFlagHtml(modelName) {
  const o = modelOrigin(modelName);
  return `<span class="origin-flag" title="${escapeHtml(o.label)}">${o.flag}</span>`;
}

function escapeHtml(s) {
  return String(s)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function shortModelName(fullName, mode) {
  let base = fullName.replace(/\s*\((thinking|direct)\)\s*$/i, "");
  if (base.includes("/")) base = base.split("/").pop();
  base = base
    .replace(/^NVIDIA-Nemotron-Labs-/i, "")
    .replace(/\s*\[(\d+x)\s+last-loop\]/i, " [$1]")
    .replace(/-FP8$/i, "")
    .replace(/-it$/i, "")
    .replace(/-Instruct$/i, "");
  const suffix = mode === "direct" ? " (D)" : "";
  return base + suffix;
}

function baseModelKey(fullName) {
  return fullName.replace(/\s*\((thinking|direct)\)\s*$/i, "").trim().toLowerCase();
}

function elasticFamilyKey(fullName) {
  return fullName
    .replace(/\s*\((thinking|direct)\)\s*$/i, "")
    .replace(/\s*\[[^\]]+\]\s*$/, "")
    .trim()
    .toLowerCase();
}

function isElasticVariant(fullName) {
  return /\s*\[[^\]]+\]/.test(String(fullName || ""));
}

function renderPareto(vdata) {
  const svg = document.getElementById("pareto-svg");
  const wrap = document.getElementById("pareto-wrap");
  const tip = document.getElementById("pareto-tooltip");
  if (!svg || !vdata) return;

  // Sync axis buttons & pill copy
  document.querySelectorAll("[data-px]").forEach(btn => {
    btn.classList.toggle("active", btn.dataset.px === paretoAxis);
  });
  const axisMeta = {
    memory: {
      pill: "Score vs. Total VRAM @128K",
      xLabel: "Total BF16 Deployment Memory @ 128K Context = Weights + KV Cache, batch=1 (GiB, log scale) — lower fits smaller devices",
      unit: " GiB",
      isParams: false,
      isMemory: true,
      isTotalCompute: false,
      isKv: false,
    },
    footprint: {
      pill: "Score vs. Total Weights (L=0)",
      xLabel: "Total Stored Parameters (Billions, log scale) — ignores KV cache growth",
      unit: "B",
      isParams: true,
      isMemory: false,
    },
    compute: {
      pill: "Score vs. Active Compute",
      xLabel: "Effective Active Parameters / Token (Billions, log scale) — lower is faster decode",
      unit: "B",
      isParams: true,
      isMemory: false,
    },
    tokens: {
      pill: "Score vs. Tokens / Case",
      xLabel: "Mean Output Tokens / Case (log scale) — lower is cheaper test-time compute",
      unit: " tok",
      isParams: false,
      isMemory: false,
      isTotalCompute: false,
    },
    total_compute: {
      pill: "Score vs. Total Compute / Case",
      xLabel: "Total Test-Time Compute / Case = Eff. Active Params × Tokens (Trillions param-tok, log scale) — lower is cheaper",
      unit: "T",
      isParams: false,
      isMemory: false,
      isTotalCompute: true,
      isKv: false,
    },
    kv_128k: {
      pill: "Score vs. KV Cache @ 128K Context",
      xLabel: "BF16 Global KV-Cache Memory at 128K Context, batch=1 (GiB, log scale) — lower scales better to long context",
      unit: " GiB",
      isParams: false,
      isMemory: false,
      isTotalCompute: false,
      isKv: true,
    },
  }[paretoAxis];

  document.getElementById("pareto-axis-pill").textContent = axisMeta.pill;

  // Build plottable points
  const pts = [];
  for (const r of vdata.rows) {
    if (r.sampling_profile && r.sampling_profile !== "canonical") continue;
    const m = r.model_metadata || {};
    let xVal = null;
    if (paretoAxis === "memory") {
      xVal = r.vram_gb_128k ?? null;
    } else if (paretoAxis === "footprint") {
      xVal = m.total_params_b ?? m.effective_active_params_b ?? null;
    } else if (paretoAxis === "compute") {
      xVal = m.effective_active_params_b ?? m.active_params_b ?? m.total_params_b ?? null;
    } else if (paretoAxis === "total_compute") {
      if (r.compute_per_case_t !== null && r.compute_per_case_t !== undefined) {
        xVal = r.compute_per_case_t;
      } else {
        const effB = m.effective_active_params_b ?? m.active_params_b ?? null;
        if (effB && r.tokens_per_case) xVal = (Number(effB) * Number(r.tokens_per_case)) / 1000.0;
      }
    } else if (paretoAxis === "kv_128k") {
      xVal = r.kv_gb_128k ?? (r.kv_bytes_per_token ? (Number(r.kv_bytes_per_token) * 131072 / (1024 ** 3)) : null);
    } else {
      xVal = r.tokens_per_case ?? null;
    }
    const yVal = r.overall_score;
    if (xVal === null || !(xVal > 0) || yVal === null || yVal === undefined) continue;
    pts.push({
      r,
      xVal: Number(xVal),
      yVal: Number(yVal),
      arch: m.arch || "dense",
      mode: m.reasoning_mode || "direct",
      color: ARCH_COLORS[m.arch] || "#38bdf8",
      baseKey: baseModelKey(r.model),
      shortName: shortModelName(r.model, m.reasoning_mode || "direct"),
      isFrontier: false,
    });
  }

  if (!pts.length) {
    svg.innerHTML = `<text x="560" y="200" text-anchor="middle" fill="#93a4bd" font-size="14">No plottable entries for this axis yet.</text>`;
    return;
  }

  // Compute exact Pareto frontier (minimize xVal, maximize yVal)
  const sorted = [...pts].sort((a, b) => (a.xVal - b.xVal) || (b.yVal - a.yVal));
  const frontier = [];
  let bestY = -Infinity;
  for (const p of sorted) {
    if (p.yVal > bestY + 1e-9) {
      p.isFrontier = true;
      frontier.push(p);
      bestY = p.yVal;
    }
  }

  const frontierRefs = vdata.rows
    .filter(r => (r.model_metadata && r.model_metadata.arch === "proprietary") && r.overall_score !== null && r.overall_score !== undefined)
    .sort((a, b) => b.overall_score - a.overall_score);
  const topFrontierRef = frontierRefs[0] || null;
  const hiddenNonProp = vdata.rows.filter(r => !(r.model_metadata && r.model_metadata.arch === "proprietary")).length - pts.filter(p => p.arch !== "proprietary").length;
  const subEl = document.getElementById("pareto-sub");
  if (subEl) {
    const frontierNames = frontier.map(p => shortModelName(p.r.model, p.mode)).join(" → ");
    const refNote = ((axisMeta.isParams || axisMeta.isMemory || axisMeta.isTotalCompute || axisMeta.isKv) && topFrontierRef)
      ? ` · Frontier ref line: ${shortModelName(topFrontierRef.model, topFrontierRef.model_metadata.reasoning_mode)} (${topFrontierRef.overall_score.toFixed(1)})`
      : "";
    const omitNote = hiddenNonProp > 0 ? ` · ${hiddenNonProp} hidden (missing axis value)` : "";
    subEl.textContent = `${frontier.length} Pareto-optimal ${frontier.length === 1 ? "model" : "models"} (${frontierNames})${refNote}${omitNote} — hover any point or tap to zoom for full details.`;
  }

  // Geometry
  const VW = 1120, VH = 400;
  const padL = 62, padR = 46, padT = 28, padB = 50;
  const plotW = VW - padL - padR;
  const plotH = VH - padT - padB;

  // X domain (log10) with comfortable margin
  const rawMinX = Math.min(...pts.map(p => p.xVal));
  const rawMaxX = Math.max(...pts.map(p => p.xVal));
  let logMin = Math.log10(rawMinX) - 0.14;
  let logMax = Math.log10(rawMaxX) + 0.15;
  if (axisMeta.isParams) {
    // Ensure Featherweight 4.5B boundary is comfortably framed when near data
    if (rawMinX <= 6 && logMax < Math.log10(6)) logMax = Math.log10(6.5);
  }
  if (logMax - logMin < 0.4) {
    const mid = (logMin + logMax) / 2;
    logMin = mid - 0.25;
    logMax = mid + 0.25;
  }

  // Y domain (0 to 100 honest scale with 5-pt top breathing room for high-90s labels)
  const yMin = 0;
  const yMax = 105;

  const xPos = v => padL + ((Math.log10(v) - logMin) / (logMax - logMin)) * plotW;
  const yPos = v => padT + (1 - (v - yMin) / (yMax - yMin)) * plotH;

  for (const p of pts) {
    p.px = xPos(p.xVal);
    p.py = yPos(p.yVal);
  }

  // Tick lists
  const xCandidates = axisMeta.isParams
    ? [0.5, 1, 1.5, 2, 3, 4.5, 8, 15, 30, 60, 120, 250]
    : (axisMeta.isMemory
        ? [6, 8, 10, 12, 16, 24, 32, 48, 64, 96, 128]
        : (axisMeta.isTotalCompute
            ? [0.2, 0.5, 1, 2, 5, 10, 20, 50, 100, 200]
            : (axisMeta.isKv
                ? [0.5, 0.75, 1, 2, 4, 8, 12, 16, 22, 32]
                : [200, 300, 500, 750, 1000, 1500, 2000, 3000, 5000, 8000, 12000])));
  const minDom = Math.pow(10, logMin);
  const maxDom = Math.pow(10, logMax);
  const xTicks = xCandidates.filter(t => t >= minDom * 1.02 && t <= maxDom * 0.98);
  const yTicks = [0, 20, 40, 60, 80, 100];

  const fmtTick = t => {
    if (axisMeta.isParams) return `${t}B`;
    if (axisMeta.isMemory || axisMeta.isKv) return `${t}G`;
    if (axisMeta.isTotalCompute) return `${t}T`;
    return t >= 1000 ? `${(t / 1000).toFixed(t % 1000 === 0 ? 0 : 1)}k` : `${t}`;
  };

  let out = [];
  out.push(`
    <defs>
      <filter id="pareto-glow" x="-20%" y="-20%" width="140%" height="140%">
        <feGaussianBlur stdDeviation="4" result="blur" />
        <feMerge>
          <feMergeNode in="blur" />
          <feMergeNode in="SourceGraphic" />
        </feMerge>
      </filter>
      <linearGradient id="pareto-stroke" x1="0%" y1="0%" x2="100%" y2="0%">
        <stop offset="0%" stop-color="#38bdf8" />
        <stop offset="55%" stop-color="#a78bfa" />
        <stop offset="100%" stop-color="#34d399" />
      </linearGradient>
      <linearGradient id="pareto-area" x1="0%" y1="0%" x2="0%" y2="100%">
        <stop offset="0%" stop-color="#38bdf8" stop-opacity="0.16" />
        <stop offset="65%" stop-color="#a78bfa" stop-opacity="0.04" />
        <stop offset="100%" stop-color="#0b0f17" stop-opacity="0" />
      </linearGradient>
      <linearGradient id="feather-band" x1="0%" y1="0%" x2="0%" y2="100%">
        <stop offset="0%" stop-color="#38bdf8" stop-opacity="0.09" />
        <stop offset="100%" stop-color="#38bdf8" stop-opacity="0.015" />
      </linearGradient>
      <clipPath id="plot-clip">
        <rect x="${padL}" y="${padT}" width="${plotW}" height="${plotH}" rx="4" />
      </clipPath>
    </defs>
  `);

  // Plot frame background
  out.push(`<rect x="${padL}" y="${padT}" width="${plotW}" height="${plotH}" rx="6" fill="rgba(11,15,23,0.45)" stroke="rgba(36,48,71,0.85)" stroke-width="1" />`);

  // Shaded Featherweight zone (<= 16 GiB on memory axis, <= 4.5B on param axes)
  const reservedBoxes = [];
  const fwThreshold = axisMeta.isMemory ? 16 : (axisMeta.isParams ? 4.5 : null);
  const fwBannerText = axisMeta.isMemory ? "FEATHERWEIGHT ≤16 GiB" : "FEATHERWEIGHT ≤4.5B";
  if (fwThreshold !== null && fwThreshold > minDom) {
    const fwX = Math.min(padL + plotW, Math.max(padL, xPos(fwThreshold)));
    const fwW = fwX - padL;
    if (fwW > 12) {
      out.push(`<rect x="${padL}" y="${padT}" width="${fwW.toFixed(1)}" height="${plotH}" fill="url(#feather-band)" clip-path="url(#plot-clip)" />`);
      if (fwThreshold < maxDom) {
        out.push(`<line x1="${fwX.toFixed(1)}" y1="${padT}" x2="${fwX.toFixed(1)}" y2="${padT + plotH}" stroke="rgba(56,189,248,0.42)" stroke-width="1.2" stroke-dasharray="4 4" />`);
        out.push(`<text x="${(fwX - 8).toFixed(1)}" y="${padT + 16}" text-anchor="end" fill="#38bdf8" font-size="10.5" font-weight="600" letter-spacing="0.04em" opacity="0.9">${fwBannerText}</text>`);
        reservedBoxes.push({ x1: fwX - 160, y1: padT + 2, x2: fwX - 4, y2: padT + 22 });
      }
    }
  }
  if (axisMeta.isKv && 16 < maxDom) {
    const kvX = Math.min(padL + plotW, Math.max(padL, xPos(16)));
    const kvW = (padL + plotW) - kvX;
    if (kvW > 12) {
      out.push(`<rect x="${kvX.toFixed(1)}" y="${padT}" width="${kvW.toFixed(1)}" height="${plotH}" fill="rgba(251,113,133,0.08)" clip-path="url(#plot-clip)" />`);
      out.push(`<line x1="${kvX.toFixed(1)}" y1="${padT}" x2="${kvX.toFixed(1)}" y2="${padT + plotH}" stroke="rgba(251,113,133,0.48)" stroke-width="1.2" stroke-dasharray="4 4" />`);
      out.push(`<text x="${(kvX + 8).toFixed(1)}" y="${padT + 16}" text-anchor="start" fill="#fb7185" font-size="10.5" font-weight="700" letter-spacing="0.04em" opacity="0.92">HIGH KV OVERHEAD (&gt;16 GiB)</text>`);
      reservedBoxes.push({ x1: kvX + 4, y1: padT + 2, x2: kvX + 195, y2: padT + 22 });
    }
  }

  // Horizontal Y gridlines & labels
  for (const yt of yTicks) {
    const y = yPos(yt);
    out.push(`<line x1="${padL}" y1="${y.toFixed(1)}" x2="${padL + plotW}" y2="${y.toFixed(1)}" stroke="${yt === 0 ? 'rgba(36,48,71,0.95)' : 'rgba(36,48,71,0.55)'}" stroke-width="1" ${yt === 100 ? 'stroke-dasharray="3 4"' : ''} />`);
    out.push(`<text x="${padL - 10}" y="${(y + 4).toFixed(1)}" text-anchor="end" fill="#93a4bd" font-size="11" font-family="ui-monospace, SFMono-Regular, Menlo, monospace">${yt}</text>`);
  }

  // Vertical X gridlines & labels
  for (const xt of xTicks) {
    const x = xPos(xt);
    const isCutoff = (axisMeta.isParams && Math.abs(xt - 4.5) < 0.01) || (axisMeta.isMemory && Math.abs(xt - 16) < 0.01);
    if (!isCutoff) {
      out.push(`<line x1="${x.toFixed(1)}" y1="${padT}" x2="${x.toFixed(1)}" y2="${padT + plotH}" stroke="rgba(36,48,71,0.45)" stroke-width="1" />`);
    }
    out.push(`<text x="${x.toFixed(1)}" y="${padT + plotH + 18}" text-anchor="middle" fill="${isCutoff ? '#38bdf8' : '#93a4bd'}" font-size="11" font-weight="${isCutoff ? '700' : '400'}" font-family="ui-monospace, SFMono-Regular, Menlo, monospace">${fmtTick(xt)}</text>`);
  }

  // Axis titles
  out.push(`<text x="${(padL + plotW / 2).toFixed(1)}" y="${VH - 8}" text-anchor="middle" fill="#93a4bd" font-size="11.5" font-weight="500">${axisMeta.xLabel}</text>`);
  out.push(`<text x="16" y="${(padT + plotH / 2).toFixed(1)}" text-anchor="middle" fill="#93a4bd" font-size="11.5" font-weight="500" transform="rotate(-90 16 ${(padT + plotH / 2).toFixed(1)})">Overall Score (0–100)</text>`);

  // Frontier proprietary ceiling reference line on memory, param, total_compute & KV axes
  if ((axisMeta.isParams || axisMeta.isMemory || axisMeta.isTotalCompute || axisMeta.isKv) && topFrontierRef) {
    const fy = yPos(topFrontierRef.overall_score);
    const fShort = shortModelName(topFrontierRef.model, topFrontierRef.model_metadata.reasoning_mode);
    const fLabel = `★ FRONTIER REF: ${fShort} · ${topFrontierRef.overall_score.toFixed(1)}`;
    out.push(`<line x1="${padL}" y1="${fy.toFixed(1)}" x2="${padL + plotW}" y2="${fy.toFixed(1)}" stroke="rgba(251,113,133,0.62)" stroke-width="1.4" stroke-dasharray="6 5" />`);
    out.push(`<text class="pt-label" x="${(padL + 10).toFixed(1)}" y="${(fy - 6).toFixed(1)}" text-anchor="start" fill="#fb7185" font-size="10.5" font-weight="700" letter-spacing="0.03em">${escapeHtml(fLabel)}</text>`);
    reservedBoxes.push({ x1: padL + 6, y1: fy - 18, x2: padL + 10 + fLabel.length * 6.5, y2: fy + 2 });
  }

  // Subtle vertical connectors between direct & thinking of the same model on memory, param & KV axes
  if (axisMeta.isParams || axisMeta.isMemory || axisMeta.isKv) {
    const byBase = new Map();
    for (const p of pts) {
      if (!byBase.has(p.baseKey)) byBase.set(p.baseKey, []);
      byBase.get(p.baseKey).push(p);
    }
    for (const group of byBase.values()) {
      if (group.length === 2 && Math.abs(group[0].px - group[1].px) < 1.5) {
        const [a, b] = group;
        out.push(`<line x1="${a.px.toFixed(1)}" y1="${a.py.toFixed(1)}" x2="${b.px.toFixed(1)}" y2="${b.py.toFixed(1)}" stroke="rgba(147,164,189,0.24)" stroke-width="1.2" stroke-dasharray="2 3" />`);
      }
    }
  }

  // Elastic depth / compute trajectory lines (e.g. Dory2.0-4B [1x] -> [2x] -> [4x])
  {
    const byElastic = new Map();
    for (const p of pts) {
      if (!isElasticVariant(p.r.model)) continue;
      const ek = `${elasticFamilyKey(p.r.model)}::${p.mode}`;
      if (!byElastic.has(ek)) byElastic.set(ek, []);
      byElastic.get(ek).push(p);
    }
    for (const group of byElastic.values()) {
      if (group.length < 2) continue;
      const ordered = [...group].sort((a, b) => {
        const la = Number((a.r.model_metadata || {}).loop_factor || 1);
        const lb = Number((b.r.model_metadata || {}).loop_factor || 1);
        if (la !== lb) return la - lb;
        return (a.xVal - b.xVal) || (a.yVal - b.yVal);
      });
      const pathD = ordered.map((p, i) => `${i === 0 ? "M" : "L"}${p.px.toFixed(1)},${p.py.toFixed(1)}`).join(" ");
      const col = ordered[0].color || "#f472b6";
      out.push(`<path d="${pathD}" fill="none" stroke="${col}" stroke-opacity="0.72" stroke-width="2.1" stroke-dasharray="5 3" stroke-linecap="round" stroke-linejoin="round" />`);
    }
  }

  // Pareto frontier shaded area + glowing curve + ceiling tail
  if (frontier.length >= 2) {
    const baseLineY = yPos(0);
    const lineD = frontier.map((p, i) => `${i === 0 ? "M" : "L"}${p.px.toFixed(1)},${p.py.toFixed(1)}`).join(" ");
    const lastF = frontier[frontier.length - 1];
    const rightEdge = padL + plotW;
    const areaD = `${lineD} L${rightEdge.toFixed(1)},${lastF.py.toFixed(1)} L${rightEdge.toFixed(1)},${baseLineY.toFixed(1)} L${frontier[0].px.toFixed(1)},${baseLineY.toFixed(1)} Z`;

    out.push(`<path d="${areaD}" fill="url(#pareto-area)" clip-path="url(#plot-clip)" />`);
    out.push(`<path d="${lineD}" fill="none" stroke="url(#pareto-stroke)" stroke-width="4.5" stroke-linecap="round" stroke-linejoin="round" opacity="0.35" filter="url(#pareto-glow)" />`);
    out.push(`<path d="${lineD}" fill="none" stroke="url(#pareto-stroke)" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round" />`);
    if (rightEdge - lastF.px > 8) {
      out.push(`<line x1="${lastF.px.toFixed(1)}" y1="${lastF.py.toFixed(1)}" x2="${rightEdge.toFixed(1)}" y2="${lastF.py.toFixed(1)}" stroke="#34d399" stroke-width="1.4" stroke-dasharray="4 5" opacity="0.45" />`);
    }
  }

  // Non-overlapping label placement (place frontier points first, then highest-scoring non-frontier)
  const labelOrder = [...pts].sort((a, b) => (Number(b.isFrontier) - Number(a.isFrontier)) || (b.yVal - a.yVal));
  const placedBoxes = [...reservedBoxes];
  // Reserve dot circles so labels don't sit on top of dots
  for (const p of pts) {
    const pad = p.isFrontier ? 9.5 : 7.5;
    placedBoxes.push({ x1: p.px - pad, y1: p.py - pad, x2: p.px + pad, y2: p.py + pad });
  }
  const overlaps = (b) => {
    if (b.x1 < padL + 3 || b.x2 > padL + plotW - 3 || b.y1 < padT + 2 || b.y2 > padT + plotH - 1) return true;
    for (const o of placedBoxes) {
      if (!(b.x2 < o.x1 || b.x1 > o.x2 || b.y2 < o.y1 || b.y1 > o.y2)) return true;
    }
    return false;
  };

  const labelSvg = [];
  for (const p of labelOrder) {
    const text = p.isFrontier
      ? `${p.shortName} · ${p.yVal.toFixed(1)}`
      : p.shortName;
    const charW = p.isFrontier ? 6.4 : 5.7;
    const w = text.length * charW + 6;
    const h = 13;
    const candidates = [
      { dx: 12, dy: 4, anchor: "start" },
      { dx: -12, dy: 4, anchor: "end" },
      { dx: 11, dy: -9, anchor: "start" },
      { dx: -11, dy: -9, anchor: "end" },
      { dx: 0, dy: -13, anchor: "middle" },
      { dx: 11, dy: 13, anchor: "start" },
      { dx: -11, dy: 13, anchor: "end" },
      { dx: 0, dy: 16, anchor: "middle" },
      { dx: 12, dy: 17, anchor: "start" },
      { dx: -12, dy: 17, anchor: "end" },
      { dx: 0, dy: 20, anchor: "middle" },
      { dx: 16, dy: -19, anchor: "start" },
      { dx: -16, dy: -19, anchor: "end" },
      { dx: 16, dy: 24, anchor: "start" },
      { dx: -16, dy: 24, anchor: "end" },
      { dx: 6, dy: -28, anchor: "start" },
      { dx: -6, dy: -28, anchor: "end" },
      { dx: 24, dy: -26, anchor: "start" },
      { dx: -24, dy: -26, anchor: "end" },
      { dx: 6, dy: -38, anchor: "start" },
      { dx: -6, dy: -38, anchor: "end" },
      { dx: 28, dy: 16, anchor: "start" },
      { dx: -28, dy: 16, anchor: "end" },
      { dx: -30, dy: -8, anchor: "end" },
      { dx: 30, dy: -8, anchor: "start" },
      { dx: -30, dy: 14, anchor: "end" },
      { dx: 30, dy: 14, anchor: "start" },
    ];
    const makeBox = (c) => {
      const lx = p.px + c.dx;
      const ly = p.py + c.dy;
      let x1, x2;
      if (c.anchor === "start") { x1 = lx; x2 = lx + w; }
      else if (c.anchor === "end") { x1 = lx - w; x2 = lx; }
      else { x1 = lx - w / 2; x2 = lx + w / 2; }
      return { lx, ly, anchor: c.anchor, box: { x1: x1 - 2, y1: ly - h + 2, x2: x2 + 2, y2: ly + 3 }, dist: Math.hypot(c.dx, c.dy) };
    };
    let chosen = null;
    for (const c of candidates) {
      const cand = makeBox(c);
      if (!overlaps(cand.box)) {
        chosen = cand;
        break;
      }
    }
    // Always ensure frontier labels appear even in tight quarters (pick lowest-overlap in-bounds slot)
    if (!chosen && p.isFrontier) {
      const overlapArea = (b) => {
        if (b.x1 < padL + 4 || b.x2 > padL + plotW - 4 || b.y1 < padT + 3 || b.y2 > padT + plotH - 4) return Infinity;
        let area = 0;
        for (const o of placedBoxes) {
          const ox = Math.max(0, Math.min(b.x2, o.x2) - Math.max(b.x1, o.x1));
          const oy = Math.max(0, Math.min(b.y2, o.y2) - Math.max(b.y1, o.y1));
          area += ox * oy;
        }
        return area;
      };
      let best = null;
      let bestScore = Infinity;
      for (const c of candidates) {
        const cand = makeBox(c);
        const score = overlapArea(cand.box);
        if (score < bestScore) {
          bestScore = score;
          best = cand;
        }
      }
      if (best && Number.isFinite(bestScore)) {
        chosen = best;
      } else {
        const anchor = p.px > padL + plotW * 0.72 ? "end" : "start";
        const lx = p.px + (anchor === "end" ? -11 : 11);
        const ly = Math.max(padT + 16, p.py - 28);
        const x1 = anchor === "start" ? lx : lx - w;
        const x2 = anchor === "start" ? lx + w : lx;
        chosen = { lx, ly, anchor, box: { x1: x1 - 2, y1: ly - h + 2, x2: x2 + 2, y2: ly + 3 }, dist: 28 };
      }
    }
    if (chosen) {
      placedBoxes.push(chosen.box);
      if (chosen.dist > 20) {
        labelSvg.push(`<line x1="${p.px.toFixed(1)}" y1="${p.py.toFixed(1)}" x2="${chosen.lx.toFixed(1)}" y2="${(chosen.ly - 4).toFixed(1)}" stroke="rgba(147,164,189,0.32)" stroke-width="0.9" />`);
      }
      labelSvg.push(
        `<text class="pt-label" x="${chosen.lx.toFixed(1)}" y="${chosen.ly.toFixed(1)}" text-anchor="${chosen.anchor}" fill="${p.isFrontier ? '#f1f5f9' : '#94a3b8'}" font-size="${p.isFrontier ? '11.5' : '10.5'}" font-weight="${p.isFrontier ? '600' : '500'}">${escapeHtml(text)}</text>`
      );
    }
  }

  // Render labels underneath dots/hit-targets so hover stays effortless
  out.push(`<g class="pareto-labels">${labelSvg.join("")}</g>`);

  // Render points (non-frontier first, frontier on top)
  const drawOrder = [...pts].sort((a, b) => Number(a.isFrontier) - Number(b.isFrontier));
  const dotsSvg = drawOrder.map((p, idx) => {
    const isThinking = p.mode === "thinking";
    const r = p.isFrontier ? (isThinking ? 6.6 : 6.0) : (isThinking ? 5.2 : 4.7);
    const fill = isThinking ? p.color : "#0b0f17";
    const stroke = isThinking ? "#0b0f17" : p.color;
    const sw = isThinking ? 1.8 : 2.3;
    const halo = p.isFrontier
      ? `<circle cx="${p.px.toFixed(1)}" cy="${p.py.toFixed(1)}" r="${(r + 4.8).toFixed(1)}" fill="${p.color}" fill-opacity="0.14" stroke="${p.color}" stroke-opacity="0.55" stroke-width="1.2" />`
      : "";
    return `
      <g class="pt-group" data-pt-idx="${idx}">
        ${halo}
        <circle class="pt-hover-ring" cx="${p.px.toFixed(1)}" cy="${p.py.toFixed(1)}" r="${(r + 7).toFixed(1)}" fill="none" stroke="#ffffff" stroke-width="1.5" stroke-opacity="0.8" />
        <circle class="pt-dot" cx="${p.px.toFixed(1)}" cy="${p.py.toFixed(1)}" r="${r.toFixed(1)}" fill="${fill}" stroke="${stroke}" stroke-width="${sw}" />
        <circle cx="${p.px.toFixed(1)}" cy="${p.py.toFixed(1)}" r="13" fill="transparent" />
      </g>
    `;
  }).join("");
  out.push(`<g class="pareto-points">${dotsSvg}</g>`);

  svg.innerHTML = out.join("");

  // Wire interactive glassmorphic tooltips & touch/click detail selection
  lastParetoPts = drawOrder;
  const isTouchLike = () => window.matchMedia("(max-width: 768px), (pointer: coarse)").matches;
  const positionTip = (evt) => {
    const rect = wrap.getBoundingClientRect();
    const mx = evt.clientX - rect.left + wrap.scrollLeft;
    const my = evt.clientY - rect.top + wrap.scrollTop;
    const tw = tip.offsetWidth || 250;
    const th = tip.offsetHeight || 180;
    const visLeft = wrap.scrollLeft;
    const visRight = wrap.scrollLeft + wrap.clientWidth;
    const visTop = wrap.scrollTop;
    const visBottom = wrap.scrollTop + wrap.clientHeight;
    let left = mx + 16;
    if (left + tw > visRight - 8) left = mx - tw - 16;
    left = Math.max(visLeft + 8, left);
    let top = my - th / 2;
    if (top + th > visBottom - 8) top = visBottom - th - 8;
    top = Math.max(visTop + 8, top);
    tip.style.left = `${left}px`;
    tip.style.top = `${top}px`;
  };

  const renderTipHtml = (p) => {
    const r = p.r;
    const m = r.model_metadata || {};
    const pil = r.pillars || {};
    const spb = rowScorePerB(r);
    const spbLabel = currentLens === "memory" ? "Score / GiB" : (currentLens === "footprint" ? "Score / TotB" : "Score / EffB");
    const isOmni = currentTrack === "omni";
    const pillarsHtml = isOmni
      ? `
        <div class="tt-p"><span>O1</span>${(pil.o1_visual_logic ?? 0).toFixed(1)}</div>
        <div class="tt-p"><span>O2</span>${(pil.o2_ui_grounding ?? 0).toFixed(1)}</div>
        <div class="tt-p"><span>O3</span>${(pil.o3_diagrams ?? 0).toFixed(1)}</div>
        <div class="tt-p"><span>O4</span>${(pil.o4_visual_diff ?? 0).toFixed(1)}</div>
        <div class="tt-p"><span>O5</span>${(pil.o5_small_objects ?? 0).toFixed(1)}</div>
        <div class="tt-p"><span>O6</span>${(pil.o6_ocr_spatial ?? 0).toFixed(1)}</div>
      `
      : `
        <div class="tt-p"><span>P1</span>${(pil.p1_logic_math ?? 0).toFixed(1)}</div>
        <div class="tt-p"><span>P2</span>${(pil.p2_tool_efficiency ?? 0).toFixed(1)}</div>
        <div class="tt-p"><span>P3</span>${(pil.p3_planning ?? 0).toFixed(1)}</div>
        <div class="tt-p"><span>P4</span>${(pil.p4_executive ?? 0).toFixed(1)}</div>
        <div class="tt-p"><span>P5</span>${(pil.p5_working_memory ?? 0).toFixed(1)}</div>
        <div class="tt-p"><span>P6</span>${(pil.p6_epistemic_safety ?? 0).toFixed(1)}</div>
      `;
    return `
      <div class="tt-name">${escapeHtml(r.model)}${originFlagHtml(r.model)}</div>
      ${p.isFrontier ? `<div class="tt-frontier">★ Pareto Frontier</div>` : ""}
      <div class="tt-grid">
        <span>${isOmni ? 'Omni Overall (70/30)' : 'Overall Score'}</span><strong>${r.overall_score.toFixed(2)} / 100</strong>
        ${isOmni ? `<span>Core (70%) · Vision (30%)</span><strong>${(r.core_score ?? 0).toFixed(1)} · ${(r.vision_score ?? 0).toFixed(1)}</strong>` : ""}
        ${isOmni && r.o2_bbox_mean_iou != null ? `<span>O2 IoU · O5 IoU</span><strong>${r.o2_bbox_mean_iou.toFixed(3)} · ${r.o5_small_mean_iou != null ? r.o5_small_mean_iou.toFixed(3) : "—"}</strong>` : ""}
        ${isOmni && r.o5_hallucination_rate_pct != null ? `<span>O5 Visual Halluc%</span><strong>${r.o5_hallucination_rate_pct.toFixed(0)}%</strong>` : ""}
        ${!isOmni ? `<span>Non-Loop Acc</span><strong>${r.non_loop_accuracy !== null && r.non_loop_accuracy !== undefined ? r.non_loop_accuracy.toFixed(1) + "%" : "—"}</strong>` : ""}
        <span>Int / Loop Fails</span><strong>${(r.integrity_failure_rate_pct ?? 0).toFixed(1)}%</strong>
        <span>Class · Arch</span><strong>${escapeHtml(rowClass(r))} · ${escapeHtml(m.arch || "—")}</strong>
        <span>Params</span><strong>${escapeHtml(r.params_display_footprint || r.params_display || "—")}</strong>
        ${r.vram_gb_128k ? `<span>VRAM @128K (BF16)</span><strong>${r.vram_gb_128k.toFixed(1)} GiB (${(r.weights_gb_bf16 ?? 0).toFixed(1)}G W + ${(r.kv_gb_128k ?? 0).toFixed(1)}G KV)</strong>` : ""}
        <span>Mode</span><strong>${escapeHtml(m.reasoning_mode || "—")}</strong>
        <span>Tok / Case</span><strong>${Math.round(r.tokens_per_case)}</strong>
        <span>Compute / Case</span><strong>${r.compute_per_case_t !== null && r.compute_per_case_t !== undefined ? r.compute_per_case_t.toFixed(2) + "T" : "—"}</strong>
        <span>${spbLabel}</span><strong>${spb !== null && spb !== undefined ? spb.toFixed(2) : "—"}</strong>
      </div>
      <div class="tt-pillars">${pillarsHtml}</div>
    `;
  };

  svg.querySelectorAll(".pt-group").forEach(g => {
    const p = drawOrder[Number(g.dataset.ptIdx)];
    if (paretoSelectedModel && p.r.model === paretoSelectedModel) {
      g.classList.add("is-selected");
    }
    g.addEventListener("mouseenter", (evt) => {
      if (isTouchLike()) return;
      tip.innerHTML = renderTipHtml(p);
      tip.classList.add("show");
      positionTip(evt);
    });
    g.addEventListener("mousemove", (evt) => {
      if (isTouchLike()) return;
      positionTip(evt);
    });
    g.addEventListener("mouseleave", () => {
      tip.classList.remove("show");
    });
    g.addEventListener("click", (evt) => {
      if (isTouchLike() && !paretoFullscreen) {
        evt.stopPropagation();
        paretoSelectedModel = p.r.model;
        openParetoFullscreen();
        return;
      }
      evt.stopPropagation();
      paretoSelectedModel = (paretoSelectedModel === p.r.model) ? null : p.r.model;
      updateParetoSelection();
    });
  });
  updateParetoSelection();
  if (paretoFullscreen) applyParetoFullscreenSize(false);
}

function updateParetoSelection() {
  const svg = document.getElementById("pareto-svg");
  const bar = document.getElementById("pareto-detail-bar");
  if (!svg || !bar) return;
  let selectedPt = null;
  svg.querySelectorAll(".pt-group").forEach(g => {
    const p = lastParetoPts[Number(g.dataset.ptIdx)];
    const hit = Boolean(p && paretoSelectedModel && p.r.model === paretoSelectedModel);
    g.classList.toggle("is-selected", hit);
    if (hit) selectedPt = p;
  });
  if (!selectedPt) {
    bar.className = "pareto-detail-bar is-empty" + (paretoFullscreen ? " show" : "");
    bar.textContent = "Tap any model point to inspect its 6-pillar breakdown · Drag to pan · Use − / + to zoom";
    return;
  }
  const r = selectedPt.r;
  const m = r.model_metadata || {};
  const pil = r.pillars || {};
  const spb = rowScorePerB(r);
  const spbLabel = currentLens === "memory" ? "Score/GiB" : (currentLens === "footprint" ? "Score/TotB" : "Score/EffB");
  const isOmni = currentTrack === "omni";
  bar.className = "pareto-detail-bar show";
  bar.innerHTML = `
    <div class="pdb-head">
      <div class="pdb-title">
        <button type="button" class="model-link" id="pdb-open-log">${escapeHtml(r.model)}</button>${originFlagHtml(r.model)}
        ${selectedPt.isFrontier ? `<span class="tt-frontier" style="margin:0">★ Pareto Frontier</span>` : ""}
      </div>
      <button type="button" class="pdb-clear" id="pdb-clear-btn" aria-label="Clear selected model">✕</button>
    </div>
    <div class="pdb-stats">
      <span>${isOmni ? 'Omni (70/30)' : 'Overall'} <strong>${r.overall_score.toFixed(2)}</strong></span>
      ${isOmni ? `<span>Core <strong>${(r.core_score ?? 0).toFixed(1)}</strong></span><span>Vision <strong>${(r.vision_score ?? 0).toFixed(1)}</strong></span>` : `<span>NL <strong>${r.non_loop_accuracy !== null && r.non_loop_accuracy !== undefined ? r.non_loop_accuracy.toFixed(1) + "%" : "—"}</strong></span>`}
      <span>IntF <strong>${(r.integrity_failure_rate_pct ?? 0).toFixed(1)}%</strong></span>
      <span>${escapeHtml(rowClass(r))} · ${escapeHtml(m.arch || "—")}</span>
      <span>Params <strong>${escapeHtml(rowParamsDisplay(r))}</strong></span>
      <span>Tok/Case <strong>${Math.round(r.tokens_per_case)}</strong></span>
      <span>Comp <strong>${r.compute_per_case_t !== null && r.compute_per_case_t !== undefined ? r.compute_per_case_t.toFixed(2) + "T" : "—"}</strong></span>
      <span>${spbLabel} <strong>${spb !== null && spb !== undefined ? spb.toFixed(2) : "—"}</strong></span>
    </div>
    <div class="pdb-pillars">
      ${isOmni ? `
        <div class="pdb-p"><span>O1</span>${(pil.o1_visual_logic ?? 0).toFixed(1)}</div>
        <div class="pdb-p"><span>O2</span>${(pil.o2_ui_grounding ?? 0).toFixed(1)}</div>
        <div class="pdb-p"><span>O3</span>${(pil.o3_diagrams ?? 0).toFixed(1)}</div>
        <div class="pdb-p"><span>O4</span>${(pil.o4_visual_diff ?? 0).toFixed(1)}</div>
        <div class="pdb-p"><span>O5</span>${(pil.o5_small_objects ?? 0).toFixed(1)}</div>
        <div class="pdb-p"><span>O6</span>${(pil.o6_ocr_spatial ?? 0).toFixed(1)}</div>
      ` : `
        <div class="pdb-p"><span>P1</span>${(pil.p1_logic_math ?? 0).toFixed(1)}</div>
        <div class="pdb-p"><span>P2</span>${(pil.p2_tool_efficiency ?? 0).toFixed(1)}</div>
        <div class="pdb-p"><span>P3</span>${(pil.p3_planning ?? 0).toFixed(1)}</div>
        <div class="pdb-p"><span>P4</span>${(pil.p4_executive ?? 0).toFixed(1)}</div>
        <div class="pdb-p"><span>P5</span>${(pil.p5_working_memory ?? 0).toFixed(1)}</div>
        <div class="pdb-p"><span>P6</span>${(pil.p6_epistemic_safety ?? 0).toFixed(1)}</div>
      `}
    </div>
  `;
  const clr = document.getElementById("pdb-clear-btn");
  if (clr) {
    clr.addEventListener("click", () => {
      paretoSelectedModel = null;
      updateParetoSelection();
    });
  }
  const openLogBtn = document.getElementById("pdb-open-log");
  if (openLogBtn) {
    openLogBtn.addEventListener("click", (evt) => {
      evt.stopPropagation();
      openSubmissionLog(r);
    });
  }
}

function fmtUtcShort(ts) {
  if (!ts) return "—";
  const d = new Date(ts);
  if (Number.isNaN(d.getTime())) return String(ts).slice(0, 19).replace("T", " ");
  const pad = (n) => String(n).padStart(2, "0");
  return `${d.getUTCFullYear()}-${pad(d.getUTCMonth() + 1)}-${pad(d.getUTCDate())} ${pad(d.getUTCHours())}:${pad(d.getUTCMinutes())} UTC`;
}

function openSubmissionLog(r) {
  if (!r) return;
  const overlay = document.getElementById("sublog-overlay");
  const m = r.model_metadata || {};
  const subs = Array.isArray(r.submissions) ? r.submissions : [];
  const nSeeds = r.n_seeds || (r.seeds ? r.seeds.length : 1);
  const nRuns = r.n_runs || subs.length || 1;
  const isProp = m.arch === "proprietary";
  const wc = rowClass(r);
  const hfLinkHtml = r.hf_url
    ? `<a class="hf-card-link" href="${escapeHtml(r.hf_url)}" target="_blank" rel="noopener">🤗 HF Model Card ↗</a>`
    : "";
  document.getElementById("sublog-title").innerHTML = `${escapeHtml(r.model)}${originFlagHtml(r.model)}`;
  document.getElementById("sublog-meta").innerHTML = `
    <span class="pill ${isProp ? 'frontier' : wc}">${isProp ? '★ frontier' : escapeHtml(wc)}</span>
    <span class="pill">${escapeHtml(m.arch || 'unknown')}</span>
    <span class="pill">${escapeHtml(m.reasoning_mode || 'auto')}</span>
    <span>Params: <strong>${isProp ? 'closed' : escapeHtml(rowParamsDisplay(r))}</strong></span>
    <span>Status: <strong>${escapeHtml(r.verification || 'baseline')}</strong></span>
    ${hfLinkHtml}
  `;
  const rangeStr = (r.score_min !== undefined && r.score_max !== undefined && nRuns > 1)
    ? `${r.score_min.toFixed(2)} – ${r.score_max.toFixed(2)}`
    : "single run";
  const isOmni = currentTrack === "omni";
  document.getElementById("sublog-kpis").innerHTML = isOmni ? `
    <div class="sublog-kpi"><div class="sk-l">Omni Overall (70/30)</div><div class="sk-v" style="color:var(--accent-2)">${r.overall_score.toFixed(2)} / 100</div></div>
    <div class="sublog-kpi"><div class="sk-l">Core P1–P6 (70%)</div><div class="sk-v" style="color:var(--accent)">${(r.core_score ?? 0).toFixed(2)}</div></div>
    <div class="sublog-kpi"><div class="sk-l">Vision O1–O6 (30%)</div><div class="sk-v" style="color:var(--green)">${(r.vision_score ?? 0).toFixed(2)}</div></div>
    <div class="sublog-kpi"><div class="sk-l">O2 BBox IoU</div><div class="sk-v">${r.o2_bbox_mean_iou != null ? r.o2_bbox_mean_iou.toFixed(3) : '—'}</div></div>
    <div class="sublog-kpi"><div class="sk-l">O5 Small IoU / MAE</div><div class="sk-v">${r.o5_small_mean_iou != null ? r.o5_small_mean_iou.toFixed(3) : '—'}${r.o5_edge_mae_px != null ? ` (${r.o5_edge_mae_px.toFixed(1)}px)` : ''}</div></div>
    <div class="sublog-kpi"><div class="sk-l">O5 Visual Halluc%</div><div class="sk-v" style="color:${(r.o5_hallucination_rate_pct ?? 0) > 0 ? 'var(--amber)' : 'var(--green)'}">${r.o5_hallucination_rate_pct != null ? r.o5_hallucination_rate_pct.toFixed(0) + '%' : '—'}</div></div>
    <div class="sublog-kpi"><div class="sk-l">Submissions</div><div class="sk-v">${nRuns} ${nRuns === 1 ? 'run' : 'runs'} · ${nSeeds} ${nSeeds === 1 ? 'seed' : 'seeds'}</div></div>
    <div class="sublog-kpi"><div class="sk-l">Median Tok / Case</div><div class="sk-v">${Math.round(r.tokens_per_case)}</div></div>
  ` : `
    <div class="sublog-kpi"><div class="sk-l">Displayed Median</div><div class="sk-v" style="color:var(--accent)">${r.overall_score.toFixed(2)} / 100</div></div>
    <div class="sublog-kpi"><div class="sk-l">Non-Loop Acc</div><div class="sk-v">${r.non_loop_accuracy !== null && r.non_loop_accuracy !== undefined ? r.non_loop_accuracy.toFixed(1) + '%' : '—'}</div></div>
    <div class="sublog-kpi"><div class="sk-l">Int / Loop Fails</div><div class="sk-v">${(r.integrity_failure_rate_pct ?? 0).toFixed(1)}%</div></div>
    <div class="sublog-kpi"><div class="sk-l">Submissions</div><div class="sk-v">${nRuns} ${nRuns === 1 ? 'run' : 'runs'} · ${nSeeds} ${nSeeds === 1 ? 'seed' : 'seeds'}</div></div>
    <div class="sublog-kpi"><div class="sk-l">Score Range</div><div class="sk-v">${rangeStr}</div></div>
    <div class="sublog-kpi"><div class="sk-l">Compute / Case</div><div class="sk-v">${r.compute_per_case_t !== null && r.compute_per_case_t !== undefined ? r.compute_per_case_t.toFixed(2) + 'T' : '—'}</div></div>
    <div class="sublog-kpi"><div class="sk-l">KV @128K (BF16)</div><div class="sk-v" style="color:${r.kv_tier === 'very_high' ? 'var(--rose)' : (r.kv_tier === 'high' ? 'var(--amber)' : (r.kv_tier === 'low' ? 'var(--green)' : '#fff'))}">${r.kv_gb_128k !== null && r.kv_gb_128k !== undefined ? (r.kv_tier === 'very_high' ? '⚠ ' : '') + r.kv_gb_128k.toFixed(r.kv_gb_128k < 2 ? 2 : 1) + ' GiB' : '—'}</div></div>
    <div class="sublog-kpi"><div class="sk-l">Median Tok / Case</div><div class="sk-v">${Math.round(r.tokens_per_case)}</div></div>
  `;
  document.getElementById("sublog-note").textContent = isOmni
    ? "Displayed Omni Overall = 0.70 × Core (P1–P6) + 0.30 × Vision (O1–O6), median across unique seeds (exact mean for 2 seeds). Models scoring 0.0 on Vision are excluded:"
    : "Displayed score = median of per-seed medians (exact mean for 2 seeds). Each submitter gets 1 counted run per seed (first chronological run wins; repeat same-submitter runs on the same seed are logged below as duplicate & ignored):";
  const subHead = document.getElementById("sublog-head");
  if (subHead) {
    subHead.innerHTML = isOmni
      ? `<tr><th>Date / Time (UTC)</th><th>Seed</th><th>Omni</th><th>Core</th><th>Vision</th><th>O1</th><th>O2</th><th>O3</th><th>O4</th><th>O5</th><th>O6</th><th>O2 IoU</th><th>O5 IoU</th><th>Tok/Case</th><th>Submitter</th></tr>`
      : `<tr><th>Date / Time (UTC)</th><th>Seed</th><th>Overall</th><th>Pass</th><th>P1</th><th>P2</th><th>P3</th><th>P4</th><th>P5</th><th>P6</th><th>Tool Eff</th><th>Tok/Case</th><th>IntF</th><th>Submitter</th><th>JSON</th></tr>`;
  }
  const tbody = document.getElementById("sublog-body");
  tbody.innerHTML = subs.map(s => {
    const p = s.pillars || {};
    const ghLink = s.file && !s.file.includes(" + ")
      ? `<a href="https://github.com/johnrobinsn/cognitive-bench/blob/main/${encodeURI(s.file)}" target="_blank" rel="noopener">raw ↗</a>`
      : "—";
    const subLbl = s.verified_baseline && (!s.submitted_by || s.submitted_by === "anonymous")
      ? "baseline"
      : escapeHtml(s.submitted_by || "anonymous");
    const dupBadge = s.is_duplicate_seed ? `<span class="pill dup" title="Duplicate seed — excluded from median; only the first run per seed counts">duplicate</span>` : "";
    const rtErrBadge = (s.runtime_errors && s.runtime_errors > 0)
      ? ` <span class="pill disputed" title="${s.runtime_errors} case(s) encountered HTTP/timeout runtime errors">⚠ ${s.runtime_errors} err</span>`
      : "";
    if (isOmni) {
      return `
        <tr class="${s.is_duplicate_seed ? 'is-dup' : ''}">
          <td class="num">${escapeHtml(fmtUtcShort(s.timestamp_utc))}</td>
          <td class="num"><span class="pill">${s.seed}</span>${dupBadge}${rtErrBadge}</td>
          <td class="score-main">${Number(s.overall_score).toFixed(2)}</td>
          <td class="num">${s.core_score != null ? Number(s.core_score).toFixed(1) : '—'}</td>
          <td class="num" style="color:var(--green)">${s.vision_score != null ? Number(s.vision_score).toFixed(1) : '—'}</td>
          <td class="num">${(p.o1_visual_logic ?? 0).toFixed(1)}</td>
          <td class="num">${(p.o2_ui_grounding ?? 0).toFixed(1)}</td>
          <td class="num">${(p.o3_diagrams ?? 0).toFixed(1)}</td>
          <td class="num">${(p.o4_visual_diff ?? 0).toFixed(1)}</td>
          <td class="num">${(p.o5_small_objects ?? 0).toFixed(1)}</td>
          <td class="num">${(p.o6_ocr_spatial ?? 0).toFixed(1)}</td>
          <td class="num">${s.o2_bbox_mean_iou != null ? Number(s.o2_bbox_mean_iou).toFixed(3) : '—'}</td>
          <td class="num">${s.o5_small_mean_iou != null ? Number(s.o5_small_mean_iou).toFixed(3) : '—'}</td>
          <td class="num">${Math.round(s.tokens_per_case || 0)}</td>
          <td>${subLbl}</td>
        </tr>
      `;
    }
    return `
      <tr class="${s.is_duplicate_seed ? 'is-dup' : ''}">
        <td class="num">${escapeHtml(fmtUtcShort(s.timestamp_utc))}</td>
        <td class="num"><span class="pill">${s.seed}</span>${dupBadge}${rtErrBadge}</td>
        <td class="score-main">${Number(s.overall_score).toFixed(2)}</td>
        <td class="num">${s.passed}/${s.total}</td>
        <td class="num">${(p.p1_logic_math ?? 0).toFixed(1)}</td>
        <td class="num">${(p.p2_tool_efficiency ?? 0).toFixed(1)}</td>
        <td class="num">${(p.p3_planning ?? 0).toFixed(1)}</td>
        <td class="num">${(p.p4_executive ?? 0).toFixed(1)}</td>
        <td class="num">${(p.p5_working_memory ?? 0).toFixed(1)}</td>
        <td class="num">${(p.p6_epistemic_safety ?? 0).toFixed(1)}</td>
        <td class="num">${s.tool_efficiency_pct !== null && s.tool_efficiency_pct !== undefined ? Number(s.tool_efficiency_pct).toFixed(1) + '%' : '—'}</td>
        <td class="num">${Math.round(s.tokens_per_case || 0)}</td>
        <td class="num">${s.integrity_failures ?? 0}</td>
        <td>${subLbl}</td>
        <td>${ghLink}</td>
      </tr>
    `;
  }).join("");
  overlay.classList.add("open");
}

function closeSubmissionLog() {
  const overlay = document.getElementById("sublog-overlay");
  if (overlay) overlay.classList.remove("open");
}

function applyParetoFullscreenSize(recenter) {
  const svg = document.getElementById("pareto-svg");
  const wrap = document.getElementById("pareto-wrap");
  const lbl = document.getElementById("pareto-zoom-reset");
  if (!svg || !wrap) return;
  if (!paretoFullscreen) {
    svg.style.removeProperty("--pareto-fs-w");
    return;
  }
  // In landscape, fit the entire 1120x400 chart cleanly inside the viewport at 100%;
  // in portrait, give it generous horizontal width (~920px+) so labels stay crisp while panning.
  const availW = Math.max(0, wrap.clientWidth - 12);
  const availH = Math.max(0, wrap.clientHeight - 12);
  const fitByHeight = Math.round(availH * (1120 / 400));
  const isLandscape = availW > availH;
  const baseW = isLandscape
    ? Math.max(Math.min(availW, fitByHeight), Math.min(availW, 720))
    : Math.max(availW, Math.min(fitByHeight, 1380), 920);
  const targetW = Math.round(baseW * paretoZoom);
  svg.style.setProperty("--pareto-fs-w", `${targetW}px`);
  if (lbl) lbl.textContent = `${Math.round(paretoZoom * 100)}%`;
  if (recenter && targetW > wrap.clientWidth) {
    requestAnimationFrame(() => {
      wrap.scrollLeft = Math.max(0, Math.round((targetW - wrap.clientWidth) * 0.35));
    });
  }
}

function openParetoFullscreen() {
  const sec = document.getElementById("pareto-section");
  const tip = document.getElementById("pareto-tooltip");
  if (!sec || paretoFullscreen) return;
  paretoSavedScrollY = window.scrollY || document.documentElement.scrollTop || 0;
  paretoFullscreen = true;
  paretoZoom = 1.0;
  document.documentElement.classList.add("pareto-fs-open");
  document.body.classList.add("pareto-fs-open");
  sec.classList.add("is-fullscreen");
  window.scrollTo(0, 0);
  if (tip) tip.classList.remove("show");
  updateParetoSelection();
  requestAnimationFrame(() => applyParetoFullscreenSize(true));
}

function closeParetoFullscreen() {
  const sec = document.getElementById("pareto-section");
  const tip = document.getElementById("pareto-tooltip");
  if (!sec || !paretoFullscreen) return;
  paretoFullscreen = false;
  paretoZoom = 1.0;
  sec.classList.remove("is-fullscreen");
  document.documentElement.classList.remove("pareto-fs-open");
  document.body.classList.remove("pareto-fs-open");
  if (tip) tip.classList.remove("show");
  applyParetoFullscreenSize(false);
  updateParetoSelection();
  requestAnimationFrame(() => window.scrollTo(0, paretoSavedScrollY));
}

function setParetoZoom(nextZoom) {
  const wrap = document.getElementById("pareto-wrap");
  const prevRatio = wrap && wrap.scrollWidth > wrap.clientWidth
    ? (wrap.scrollLeft + wrap.clientWidth / 2) / wrap.scrollWidth
    : 0.5;
  paretoZoom = Math.max(0.8, Math.min(2.4, Math.round(nextZoom * 4) / 4));
  applyParetoFullscreenSize(false);
  if (wrap && wrap.scrollWidth > wrap.clientWidth) {
    requestAnimationFrame(() => {
      wrap.scrollLeft = Math.max(0, Math.round(prevRatio * wrap.scrollWidth - wrap.clientWidth / 2));
    });
  }
}

function rowClass(r) {
  if (currentLens === "memory") {
    return r.memory_class || r.footprint_class || r.model_metadata.weight_class || "unclassified";
  }
  return currentLens === "footprint"
    ? (r.footprint_class || r.model_metadata.weight_class || "unclassified")
    : (r.compute_class || r.model_metadata.weight_class || "unclassified");
}

function rowParamsDisplay(r) {
  if (currentLens === "memory") {
    return r.params_display_memory || r.params_display_footprint || r.params_display;
  }
  return currentLens === "footprint"
    ? (r.params_display_footprint || r.params_display)
    : r.params_display;
}

function rowScorePerB(r) {
  if (currentLens === "memory") return r.score_per_vram_gb;
  return currentLens === "footprint" ? r.score_per_total_b : r.score_per_active_b;
}

function getSortVal(r, k) {
  if (k === "model") return r.model.toLowerCase();
  if (k === "weight_class") return rowClass(r) + "/" + (r.model_metadata.arch || "");
  if (k === "params_primary") {
    const m = r.model_metadata;
    if (currentLens === "memory") return r.vram_gb_128k ?? 9999;
    return currentLens === "footprint"
      ? (m.total_params_b ?? m.effective_active_params_b ?? 9999)
      : (m.effective_active_params_b ?? m.active_params_b ?? 9999);
  }
  if (k === "score_per_b") return rowScorePerB(r) ?? -1;
  if (k === "kv_gb_128k") return r.kv_gb_128k ?? 9999;
  if (k === "mode") return r.model_metadata.reasoning_mode || "";
  if (k === "verification") return r.verification || "";
  if (k.startsWith("p") || (k.startsWith("o") && k.includes("_") && r.pillars && (k in r.pillars))) {
    return (r.pillars && r.pillars[k] !== undefined) ? r.pillars[k] : -1;
  }
  return r[k] ?? -1;
}

function wireTableSortHeaders() {
  document.querySelectorAll("#board-head th[data-sort]").forEach(th => {
    th.addEventListener("click", () => {
      const k = th.dataset.sort;
      if (sortKey === k) sortDir *= -1;
      else {
        sortKey = k;
        sortDir = (k === "model" || k === "params_primary" || k === "tokens_per_case" || k === "compute_per_case_t" || k === "integrity_failure_rate_pct" || k === "kv_gb_128k" || k === "o5_hallucination_rate_pct") ? 1 : -1;
      }
      render();
    });
  });
}

function render() {
  if (!DATA) return;
  const isOmni = currentTrack === "omni";
  document.querySelectorAll("[data-track]").forEach(btn => {
    const active = btn.dataset.track === currentTrack;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-selected", active ? "true" : "false");
  });
  const brandTitle = document.getElementById("brand-title");
  const brandSub = document.getElementById("brand-subtitle");
  const gateBadge = document.getElementById("omni-gate-badge");
  const pilTitle = document.getElementById("pillars-section-title");
  const pilInfo = document.getElementById("pillars-info");
  if (brandTitle) brandTitle.innerHTML = isOmni ? `Cognitive<span>Bench</span> <span style="color:var(--accent-2);font-weight:700">Omni</span>` : `Cognitive<span>Bench</span>`;
  if (brandSub) {
    brandSub.innerHTML = isOmni
      ? `Proper multimodal superset of Core CognitiveBench: <strong>70% Core (P1–P6) + 30% Vision (O1–O6)</strong> across <strong>228 procedural cases</strong> — zero trivia, pixel-exact verifiers, micro-target computer-use localization, and strict zero-vision exclusion.`
      : `100% deterministic, zero-trivia, zero-LLM-judge evaluation of domain-general executive cognition and tool-use efficiency — inspired by the <strong>Cognitive Core</strong> challenge: packing middleweight reasoning into featherweight models.`;
  }
  if (gateBadge) gateBadge.style.display = isOmni ? "inline-flex" : "none";
  if (pilTitle) pilTitle.textContent = isOmni ? "The Six Omni-Vision Pillars (O1–O6 · 30% Weight, Paired with Core P1–P6 · 70%)" : "The Six Pillars";
  if (pilInfo) pilInfo.innerHTML = isOmni ? OMNI_PILLAR_CARDS_HTML : CORE_PILLAR_CARDS_HTML;

  const store = activeTrackStore();
  if (!store || !currentVersion || !store.by_version[currentVersion]) {
    document.getElementById("ver-badge").textContent = isOmni ? "omni · pending" : "—";
    document.getElementById("cases-badge").textContent = isOmni ? "12 Pillars · 228 Procedural Cases" : "6 Pillars · 168 Procedural Cases";
    document.getElementById("seed-info").textContent = "No eligible entries yet";
    document.getElementById("spotlight-kpis").innerHTML = "";
    document.getElementById("leaders-grid").innerHTML = "";
    document.getElementById("board-body").innerHTML = `<tr><td colspan="19" style="text-align:center;color:var(--muted);padding:24px">No eligible Omni entries found yet (requires both Core P1–P6 and Vision O1–O6 with vision_score &gt; 0).</td></tr>`;
    return;
  }
  const vdata = store.by_version[currentVersion];
  const isMem = currentLens === "memory";
  const isFP = currentLens === "footprint";
  const view = (vdata.lenses && vdata.lenses[currentLens]) ? vdata.lenses[currentLens] : {
    featherweight_spotlight: vdata.featherweight_spotlight,
    class_leaders: vdata.class_leaders,
  };
  document.getElementById("ver-badge").textContent = (isOmni ? "omni v" : "v") + currentVersion;
  const totCases = (vdata.rows && vdata.rows[0] && vdata.rows[0].total) ? vdata.rows[0].total : (isOmni ? 228 : (String(currentVersion).startsWith("0.3") ? 168 : 150));
  const cbEl = document.getElementById("cases-badge");
  if (cbEl) cbEl.textContent = isOmni ? `12 Pillars · ${totCases} Procedural Cases (70/30)` : `6 Pillars · ${totCases} Procedural Cases`;
  const seedList = (vdata.seeds && vdata.seeds.length) ? vdata.seeds.join(", ") : String(vdata.seed);
  document.getElementById("seed-info").textContent = "Seeds: " + seedList + " · " + vdata.rows.length + " entries (median)";

  // Update dynamic table header for Core vs Omni
  const paramsHdr = isMem ? "VRAM @128K" : (isFP ? "Params (Tot/Eff)" : "Params (Eff/Tot)");
  const spbHdr = isMem ? "Score/GiB" : (isFP ? "Score/TotB" : "Score/EffB");
  const boardHead = document.getElementById("board-head");
  if (boardHead) {
    boardHead.innerHTML = isOmni ? `
      <tr>
        <th data-sort="model">Model</th>
        <th data-sort="weight_class">Class / Arch</th>
        <th data-sort="params_primary" id="th-params">${paramsHdr}</th>
        <th data-sort="mode">Mode</th>
        <th data-sort="overall_score" title="70% Core (P1–P6) + 30% Vision (O1–O6)">Omni (70/30)</th>
        <th data-sort="core_score" title="Core Executive Cognition (P1–P6, 70% weight)">Core</th>
        <th data-sort="vision_score" title="Omni-Vision Multimodal Score (O1–O6, 30% weight; >0 required)">Vision</th>
        <th data-sort="o1_visual_logic" title="O1: Visual Spatial Logic &amp; Rendered Grids">O1</th>
        <th data-sort="o2_ui_grounding" title="O2: UI Grounding, BBoxes &amp; Visual Control">O2</th>
        <th data-sort="o3_diagrams" title="O3: Visual State Machines &amp; Adversarial Charts">O3</th>
        <th data-sort="o4_visual_diff" title="O4: Multi-Frame Tracking &amp; Temporal Invariants">O4</th>
        <th data-sort="o5_small_objects" title="O5: Small-Object &amp; Micro-Target Mouse Localization">O5</th>
        <th data-sort="o6_ocr_spatial" title="O6: Dense Visual Text (OCR) &amp; Spatial Relations">O6</th>
        <th data-sort="o2_bbox_mean_iou" title="O2 Mean Bounding-Box IoU">O2 IoU</th>
        <th data-sort="o5_small_mean_iou" title="O5 Mean Small-Target IoU (10–14 px)">O5 IoU</th>
        <th data-sort="o5_hallucination_rate_pct" title="O5 Visual Hallucination Rate on absent/occluded controls (lower is better)">Halluc%</th>
        <th data-sort="tokens_per_case" title="Mean completion tokens per case (lower is better)">Tok/Case</th>
        <th data-sort="score_per_b" id="th-spb">${spbHdr}</th>
        <th data-sort="verification">Status</th>
      </tr>
    ` : `
      <tr>
        <th data-sort="model">Model</th>
        <th data-sort="weight_class">Class / Arch</th>
        <th data-sort="params_primary" id="th-params">${paramsHdr}</th>
        <th data-sort="mode">Mode</th>
        <th data-sort="overall_score">Overall</th>
        <th data-sort="non_loop_accuracy" title="Non-Loop Accuracy: mean score on cases without integrity/loop failures">NL%</th>
        <th data-sort="integrity_failure_rate_pct" title="Integrity / Loop Failure Rate (lower is better)">IntF</th>
        <th data-sort="p1_logic_math">P1</th>
        <th data-sort="p2_tool_efficiency">P2</th>
        <th data-sort="p3_planning">P3</th>
        <th data-sort="p4_executive">P4</th>
        <th data-sort="p5_working_memory">P5</th>
        <th data-sort="p6_epistemic_safety">P6</th>
        <th data-sort="tool_efficiency_pct">Tool Eff</th>
        <th data-sort="tokens_per_case" title="Mean completion tokens per case (lower is better)">Tok/Case</th>
        <th data-sort="compute_per_case_t" title="Total Compute / Case = Eff-B × Tok/Case in Trillions of param-tokens (lower is better)">Comp (T)</th>
        <th data-sort="kv_gb_128k" title="Asymptotic BF16 KV-cache memory growth at 128K context, batch=1 (lower is better; red badge flags high-KV looped/MHA models)">KV @128K</th>
        <th data-sort="score_per_b" id="th-spb">${spbHdr}</th>
        <th data-sort="verification">Status</th>
      </tr>
    `;
    wireTableSortHeaders();
  }

  // Update lens UI & explanatory note
  document.getElementById("lens-memory").classList.toggle("active", isMem);
  document.getElementById("lens-footprint").classList.toggle("active", isFP);
  document.getElementById("lens-compute").classList.toggle("active", !isMem && !isFP);
  document.getElementById("spot-pill").textContent = isMem
    ? "≤ 16 GiB VRAM @128K"
    : (isFP ? "≤ 4.5B weights (L=0)" : "≤ 4.5B eff. active");
  const fClassSel = document.getElementById("f-class");
  if (fClassSel) {
    const clsText = isMem
      ? {
          featherweight: "Featherweight (≤16 GiB)",
          lightweight: "Lightweight (16–32 GiB)",
          middleweight: "Middleweight (32–80 GiB)",
          heavyweight: "Heavyweight (>80 GiB / Closed)",
        }
      : {
          featherweight: "Featherweight (≤4.5B)",
          lightweight: "Lightweight (4.5–15B)",
          middleweight: "Middleweight (15–40B)",
          heavyweight: "Heavyweight (>40B / Closed)",
        };
    for (const opt of fClassSel.options) {
      if (clsText[opt.value]) opt.textContent = clsText[opt.value];
    }
  }
  document.getElementById("lens-note").innerHTML = isMem
    ? "<strong>Deployment Memory lens (default):</strong> Groups models by <em>canonical BF16-normalized working VRAM at 128K context</em> (<code>total_params × 2 B + KV@128K × 2 B</code>, batch=1) regardless of serving dtype (FP8/MXFP4/Q4) so architectures compare apples-to-apples with zero quantization gaming (divide by 2 for uniform FP8). Closes both sparse-MoE and unshared-loop KV-blowup loopholes while keeping pure capability scores untouched."
    : (isFP
        ? "<strong>Weights-Only lens (L=0 context):</strong> Groups models by <em>static stored parameters on disk</em> (Karpathy's \"bits on the probe\" framing). Ignores runtime KV-cache growth, which can multiply working memory 3–15× for unshared looped or full-MHA models."
        : "<strong>Compute lens:</strong> Groups models by <em>effective active parameters per token</em> (decode FLOPs / latency budget). Sparse MoE &amp; PLE models drop to their active compute class, while looped transformers move up by their loop factor.");

  // Spotlight KPIs
  const spot = view.featherweight_spotlight;
  const kpis = document.getElementById("spotlight-kpis");
  const fl = spot.leader;
  const ml = spot.middleweight_reference;
  const frontierRef = vdata.rows
    .filter(r => r.model_metadata && r.model_metadata.arch === "proprietary")
    .sort((a, b) => b.overall_score - a.overall_score)[0] || null;
  const gap = spot.gap_to_middleweight_pts;
  const flSpb = fl ? rowScorePerB(fl) : null;
  const frontierKpiHtml = frontierRef ? `
    <div class="kpi" style="border-color:rgba(251,113,133,0.4);background:linear-gradient(135deg,rgba(251,113,133,0.08),rgba(11,15,23,0.72));">
      <div class="k-label" style="color:var(--rose)">★ Frontier Reference (Closed)</div>
      <div class="k-val" style="color:var(--rose)">${frontierRef.overall_score.toFixed(2)}</div>
      <div class="k-sub">${frontierRef.model}${originFlagHtml(frontierRef.model)} (${Math.round(frontierRef.tokens_per_case)} tok/case)</div>
    </div>` : "";
  const fwTag = isMem ? "≤16 GiB" : (isFP ? "≤4.5B tot" : "≤4.5B eff");
  const mwTag = isMem ? "32–80 GiB" : "15–40B";
  const goalTag = isMem ? "≤16 GiB VRAM @128K" : (isFP ? "≤4.5B total weights" : "≤4.5B active compute");
  const spbKpiTitle = isMem ? "Score / GiB" : (isFP ? "Score / TotB" : "Score / EffB");
  kpis.innerHTML = `
    <div class="kpi">
      <div class="k-label">Featherweight Leader (${fwTag})</div>
      <div class="k-val" style="color:var(--accent)">${fl ? fl.overall_score.toFixed(2) : "—"}</div>
      <div class="k-sub">${fl ? `${fl.model}${originFlagHtml(fl.model)} (${rowParamsDisplay(fl)})` : "No featherweight entries yet"}</div>
    </div>
    <div class="kpi">
      <div class="k-label">Middleweight Reference (${mwTag})</div>
      <div class="k-val" style="color:var(--green)">${ml ? ml.overall_score.toFixed(2) : "—"}</div>
      <div class="k-sub">${ml ? `${ml.model}${originFlagHtml(ml.model)} (${rowParamsDisplay(ml)})` : "No middleweight entries yet"}</div>
    </div>
    ${frontierKpiHtml}
    <div class="kpi">
      <div class="k-label">Gap to Middleweight</div>
      <div class="k-val" style="color:${gap !== null && gap <= 5 ? 'var(--green)' : 'var(--amber)'}">${gap !== null ? (gap > 0 ? '-' + gap.toFixed(2) : '+' + Math.abs(gap).toFixed(2)) + ' pts' : "—"}</div>
      <div class="k-sub">Goal: close the gap at ${goalTag}</div>
    </div>
    <div class="kpi">
      <div class="k-label">Best Featherweight ${spbKpiTitle}</div>
      <div class="k-val" style="color:var(--accent-2)">${flSpb !== null && flSpb !== undefined ? flSpb.toFixed(2) : "—"}</div>
      <div class="k-sub">${fl ? `Tool Eff ${fl.tool_efficiency_pct ?? '—'}% · ${Math.round(fl.tokens_per_case)} tok/case` : ""}</div>
    </div>
  `;

  // Pareto Efficiency Frontier
  renderPareto(vdata);

  // Class Leaders
  const lg = document.getElementById("leaders-grid");
  lg.innerHTML = view.class_leaders.map((cl, idx) => {
    const isProp = cl.arch === "proprietary";
    return `
    <div class="leader-card is-clickable ${isProp ? 'is-frontier' : ''}" data-leader-idx="${idx}" title="Click to view submission log & per-seed scores">
      <div class="lc-top">
        <span class="pill ${isProp ? 'frontier' : cl.weight_class}">${isProp ? '★ frontier' : cl.weight_class}</span>
        <span class="pill">${cl.arch}</span>
      </div>
      <div class="lc-model">${cl.model}${originFlagHtml(cl.model)}</div>
      <div class="lc-score">${cl.overall_score.toFixed(2)} <span style="font-size:0.78rem;color:var(--muted);font-weight:500">/ 100</span></div>
      <div class="lc-meta">${isProp ? 'closed weights' : rowParamsDisplay(cl)} · ${cl.model_metadata.reasoning_mode} · ${Math.round(cl.tokens_per_case)} tok/case · ${cl.verification}</div>
    </div>
  `;
  }).join("");
  lg.querySelectorAll("[data-leader-idx]").forEach(card => {
    card.addEventListener("click", () => {
      const cl = view.class_leaders[Number(card.dataset.leaderIdx)];
      const match = vdata.rows.find(x => x.model === cl.model && x.model_metadata.reasoning_mode === cl.model_metadata.reasoning_mode) || cl;
      openSubmissionLog(match);
    });
  });

  // Filtered table
  const fc = document.getElementById("f-class").value;
  const fa = document.getElementById("f-arch").value;
  const fm = document.getElementById("f-mode").value;
  const fo = document.getElementById("f-origin").value;
  const fs = document.getElementById("f-status").value;
  const fq = document.getElementById("f-search").value.trim().toLowerCase();
  const fCompact = Boolean(document.getElementById("f-compact") && document.getElementById("f-compact").checked);

  let filtered = vdata.rows.filter(r => {
    const m = r.model_metadata;
    const wc = rowClass(r);
    if (fc !== "all" && wc !== fc) return false;
    if (fa !== "all" && m.arch !== fa) return false;
    if (fm !== "all" && m.reasoning_mode !== fm) return false;
    if (fo !== "all" && modelOrigin(r.model).code !== fo) return false;
    if (fs !== "all" && r.verification_kind !== fs) return false;
    if (fq && !r.model.toLowerCase().includes(fq)) return false;
    return true;
  });

  // Optional opt-in compact mode: collapse elastic [1x/2x/4x] variants to best per (family, mode) unless expanded
  const familyVariantsMap = new Map();
  if (fCompact) {
    const groups = new Map();
    for (const r of filtered) {
      if (!isElasticVariant(r.model)) continue;
      const fk = `${elasticFamilyKey(r.model)}::${r.model_metadata.reasoning_mode}`;
      if (!groups.has(fk)) groups.set(fk, []);
      groups.get(fk).push(r);
    }
    const hiddenSet = new Set();
    for (const [fk, grp] of groups.entries()) {
      if (grp.length < 2) continue;
      const best = [...grp].sort((a, b) => b.overall_score - a.overall_score)[0];
      familyVariantsMap.set(best, { fk, count: grp.length - 1, expanded: expandedElasticFamilies.has(fk) });
      if (!expandedElasticFamilies.has(fk)) {
        for (const item of grp) {
          if (item !== best) hiddenSet.add(item);
        }
      }
    }
    if (hiddenSet.size > 0) {
      filtered = filtered.filter(r => !hiddenSet.has(r));
    }
  }

  filtered.sort((a, b) => {
    const va = getSortVal(a, sortKey);
    const vb = getSortVal(b, sortKey);
    if (va < vb) return -1 * sortDir;
    if (va > vb) return 1 * sortDir;
    return 0;
  });

  const tbody = document.getElementById("board-body");
  tbody.innerHTML = filtered.map((r, idx) => {
    const m = r.model_metadata;
    const p = r.pillars;
    const wc = rowClass(r);
    const spb = rowScorePerB(r);
    const vcls = r.verification_kind === "verified" ? "verified" : (r.verification_kind === "disputed" ? "disputed" : "");
    const isProp = m.arch === "proprietary";
    const rowCls = isProp ? "is-frontier" : (wc === "featherweight" ? "is-feather" : "");
    const runsBadge = (r.n_runs && r.n_runs > 1) ? `<span class="runs-badge" title="${r.n_runs} runs across ${r.n_seeds || 1} seed(s) — click to view log">${r.n_runs}×</span>` : "";
    const famInfo = familyVariantsMap.get(r);
    const famToggleHtml = famInfo
      ? ` <button type="button" class="pill" data-expand-family="${escapeHtml(famInfo.fk)}" style="cursor:pointer;border:1px solid rgba(56,189,248,0.45);color:var(--accent);background:rgba(56,189,248,0.1)" title="Click to ${famInfo.expanded ? 'collapse' : 'expand'} other elastic loop/effort variants">${famInfo.expanded ? '− hide variants' : `+${famInfo.count} variants`}</button>`
      : "";
    const compactParams = isProp ? 'closed' : rowParamsDisplay(r).replace(/\s*(?:tot|eff)\b/g, "");
    const compactStatus = r.verification_kind === "verified" ? "✓ verified" : (r.verification_kind === "disputed" ? "⚠ disputed" : "baseline");
    const nlStr = (r.non_loop_accuracy !== null && r.non_loop_accuracy !== undefined) ? r.non_loop_accuracy.toFixed(1) : "—";
    const ifrVal = Number(r.integrity_failure_rate_pct ?? 0);
    const ifrStr = ifrVal > 0 ? `${ifrVal.toFixed(1)}%` : "0%";
    const cpcStr = (r.compute_per_case_t !== null && r.compute_per_case_t !== undefined) ? `${r.compute_per_case_t.toFixed(2)}T` : "—";
    const kvG = r.kv_gb_128k;
    const kvTip = r.kv_note ? `${r.kv_note} · ${kvG} GiB @ 128K (BF16, batch=1)` : (kvG ? `${kvG} GiB @ 128K (BF16)` : "Closed weights / unspecified");
    const kvHtml = (kvG === null || kvG === undefined)
      ? `<span style="color:var(--muted)">—</span>`
      : (r.kv_tier === "very_high"
          ? `<span class="pill disputed" title="${escapeHtml(kvTip)}" style="font-variant-numeric:tabular-nums">⚠ ${kvG.toFixed(1)}G</span>`
          : (r.kv_tier === "high"
              ? `<span style="color:var(--amber);font-weight:700" title="${escapeHtml(kvTip)}">${kvG.toFixed(1)}G</span>`
              : `<span style="color:${r.kv_tier === 'low' ? 'var(--green)' : 'var(--text)'}" title="${escapeHtml(kvTip)}">${kvG < 2 ? kvG.toFixed(2) : kvG.toFixed(1)}G</span>`));
    const profBadge = (r.sampling_profile && r.sampling_profile !== "canonical")
      ? ` <span class="pill dup" title="Companion diagnostic run using vendor-recommended sampling (not canonical temp=0.0)">rec</span>`
      : "";
    const paramsTip = isProp
      ? "closed"
      : (isMem && r.vram_gb_128k
          ? `${r.vram_gb_128k.toFixed(1)} GiB BF16 @128K (${(r.weights_gb_bf16 ?? 0).toFixed(1)} GiB weights + ${(r.kv_gb_128k ?? 0).toFixed(1)} GiB KV) · ${r.params_display_footprint || r.params_display}`
          : rowParamsDisplay(r));
    if (isOmni) {
      const o2Iou = r.o2_bbox_mean_iou != null ? r.o2_bbox_mean_iou.toFixed(3) : "—";
      const o5Iou = r.o5_small_mean_iou != null ? r.o5_small_mean_iou.toFixed(3) : "—";
      const o5Hall = r.o5_hallucination_rate_pct != null ? `${r.o5_hallucination_rate_pct.toFixed(0)}%` : "—";
      const hallCol = (r.o5_hallucination_rate_pct ?? 0) >= 50 ? "var(--rose)" : ((r.o5_hallucination_rate_pct ?? 0) > 0 ? "var(--amber)" : "var(--green)");
      return `
        <tr class="${rowCls}">
          <td><button type="button" class="model-link" data-row-idx="${idx}" title="Click to inspect submission log & per-seed scores">${escapeHtml(r.model)}</button>${originFlagHtml(r.model)}${runsBadge}${famToggleHtml}</td>
          <td><span class="pill ${isProp ? 'frontier' : wc}">${isProp ? '★ frontier' : wc}</span> <span class="pill">${m.arch}</span></td>
          <td class="num" title="${escapeHtml(paramsTip)}">${compactParams}</td>
          <td><span class="pill">${m.reasoning_mode}</span>${profBadge}</td>
          <td class="score-main" style="color:${isProp ? 'var(--rose)' : '#fff'}">${r.overall_score.toFixed(2)}</td>
          <td class="num" style="color:var(--accent)">${(r.core_score ?? 0).toFixed(1)}</td>
          <td class="num" style="color:var(--green);font-weight:700">${(r.vision_score ?? 0).toFixed(1)}</td>
          <td class="num">${(p.o1_visual_logic ?? 0).toFixed(1)}</td>
          <td class="num">${(p.o2_ui_grounding ?? 0).toFixed(1)}</td>
          <td class="num">${(p.o3_diagrams ?? 0).toFixed(1)}</td>
          <td class="num">${(p.o4_visual_diff ?? 0).toFixed(1)}</td>
          <td class="num">${(p.o5_small_objects ?? 0).toFixed(1)}</td>
          <td class="num">${(p.o6_ocr_spatial ?? 0).toFixed(1)}</td>
          <td class="num">${o2Iou}</td>
          <td class="num">${o5Iou}</td>
          <td class="num" style="color:${hallCol}">${o5Hall}</td>
          <td class="num">${Math.round(r.tokens_per_case)}</td>
          <td class="num">${spb !== null && spb !== undefined ? spb.toFixed(2) : '—'}</td>
          <td><span class="pill ${vcls}" title="${escapeHtml(r.verification)}">${compactStatus}</span></td>
        </tr>
      `;
    }
    return `
      <tr class="${rowCls}">
        <td><button type="button" class="model-link" data-row-idx="${idx}" title="Click to inspect submission log & per-seed scores">${escapeHtml(r.model)}</button>${originFlagHtml(r.model)}${runsBadge}${famToggleHtml}</td>
        <td><span class="pill ${isProp ? 'frontier' : wc}">${isProp ? '★ frontier' : wc}</span> <span class="pill">${m.arch}</span></td>
        <td class="num" title="${escapeHtml(paramsTip)}">${compactParams}</td>
        <td><span class="pill">${m.reasoning_mode}</span>${profBadge}</td>
        <td class="score-main">${r.overall_score.toFixed(2)}</td>
        <td class="num" title="Non-loop accuracy (clean terminations)">${nlStr}</td>
        <td class="num" style="color:${ifrVal >= 10 ? 'var(--rose)' : (ifrVal > 0 ? 'var(--amber)' : 'var(--muted)')}">${ifrStr}</td>
        <td class="num">${(p.p1_logic_math ?? 0).toFixed(1)}</td>
        <td class="num">${(p.p2_tool_efficiency ?? 0).toFixed(1)}</td>
        <td class="num">${(p.p3_planning ?? 0).toFixed(1)}</td>
        <td class="num">${(p.p4_executive ?? 0).toFixed(1)}</td>
        <td class="num">${(p.p5_working_memory ?? 0).toFixed(1)}</td>
        <td class="num">${(p.p6_epistemic_safety ?? 0).toFixed(1)}</td>
        <td class="num">${r.tool_efficiency_pct !== null ? r.tool_efficiency_pct.toFixed(1) + '%' : '—'}</td>
        <td class="num">${Math.round(r.tokens_per_case)}</td>
        <td class="num">${cpcStr}</td>
        <td class="num">${kvHtml}</td>
        <td class="num">${spb !== null && spb !== undefined ? spb.toFixed(2) : '—'}</td>
        <td><span class="pill ${vcls}" title="${escapeHtml(r.verification)}">${compactStatus}</span></td>
      </tr>
    `;
  }).join("");
  tbody.querySelectorAll("[data-row-idx]").forEach(btn => {
    btn.addEventListener("click", () => openSubmissionLog(filtered[Number(btn.dataset.rowIdx)]));
  });
  tbody.querySelectorAll("[data-expand-family]").forEach(btn => {
    btn.addEventListener("click", (evt) => {
      evt.stopPropagation();
      const fk = btn.dataset.expandFamily;
      if (expandedElasticFamilies.has(fk)) expandedElasticFamilies.delete(fk);
      else expandedElasticFamilies.add(fk);
      render();
    });
  });
}

async function init() {
  const bodyTrack = (document.body && document.body.dataset && document.body.dataset.track) || "core";
  const dataUrl = (document.body && document.body.dataset && document.body.dataset.dataUrl) || "data/leaderboard.json";
  const params = new URLSearchParams(window.location.search);
  const qTrack = params.get("track");
  if (bodyTrack === "core" && qTrack === "omni") {
    const rest = new URLSearchParams(params);
    rest.delete("track");
    const qs = rest.toString() ? `?${rest.toString()}` : "";
    window.location.replace(`omni/${qs}`);
    return;
  }
  currentTrack = bodyTrack === "omni" ? "omni" : "core";
  const res = await fetch(dataUrl, { cache: "no-store" });
  DATA = await res.json();
  const sel = document.getElementById("version-select");
  syncVersionSelect();
  sel.addEventListener("change", () => { currentVersion = sel.value; render(); });
  document.querySelectorAll("button[data-track]").forEach(btn => {
    btn.addEventListener("click", () => {
      if (currentTrack === btn.dataset.track) return;
      currentTrack = btn.dataset.track;
      sortKey = "overall_score";
      sortDir = -1;
      paretoSelectedModel = null;
      syncVersionSelect();
      render();
    });
  });
  document.querySelectorAll("[data-lens]").forEach(btn => {
    btn.addEventListener("click", () => {
      currentLens = btn.dataset.lens;
      paretoAxis = currentLens;
      render();
    });
  });
  document.querySelectorAll("[data-px]").forEach(btn => {
    btn.addEventListener("click", () => {
      paretoAxis = btn.dataset.px;
      if (paretoAxis === "memory" || paretoAxis === "footprint" || paretoAxis === "compute") {
        currentLens = paretoAxis;
      }
      render();
    });
  });
  document.getElementById("pareto-expand-btn").addEventListener("click", openParetoFullscreen);
  document.getElementById("pareto-mobile-hint").addEventListener("click", (evt) => {
    evt.stopPropagation();
    openParetoFullscreen();
  });
  document.getElementById("pareto-close-btn").addEventListener("click", closeParetoFullscreen);
  document.getElementById("pareto-zoom-in").addEventListener("click", () => setParetoZoom(paretoZoom + 0.25));
  document.getElementById("pareto-zoom-out").addEventListener("click", () => setParetoZoom(paretoZoom - 0.25));
  document.getElementById("pareto-zoom-reset").addEventListener("click", () => setParetoZoom(1.0));
  document.getElementById("pareto-wrap").addEventListener("click", () => {
    if (!paretoFullscreen && window.matchMedia("(max-width: 768px), (pointer: coarse)").matches) {
      openParetoFullscreen();
    } else if (paretoFullscreen && paretoSelectedModel) {
      paretoSelectedModel = null;
      updateParetoSelection();
    }
  });
  document.getElementById("sublog-close-btn").addEventListener("click", closeSubmissionLog);
  document.getElementById("sublog-overlay").addEventListener("click", (evt) => {
    if (evt.target === evt.currentTarget) closeSubmissionLog();
  });
  document.addEventListener("keydown", (evt) => {
    if (evt.key === "Escape") {
      const ov = document.getElementById("sublog-overlay");
      if (ov && ov.classList.contains("open")) {
        closeSubmissionLog();
        return;
      }
      if (paretoFullscreen) closeParetoFullscreen();
    }
  });
  window.addEventListener("resize", () => {
    if (paretoFullscreen) applyParetoFullscreenSize(false);
  });
  ["f-class", "f-arch", "f-mode", "f-origin", "f-status", "f-search"].forEach(id => {
    document.getElementById(id).addEventListener("input", render);
  });
  const fCompactEl = document.getElementById("f-compact");
  if (fCompactEl) fCompactEl.addEventListener("change", render);
  wireTableSortHeaders();
  const qLens = params.get("lens");
  if (qLens === "memory" || qLens === "footprint" || qLens === "compute") {
    currentLens = qLens;
    paretoAxis = qLens;
  }
  const qPx = params.get("px");
  if (qPx === "memory" || qPx === "footprint" || qPx === "compute" || qPx === "tokens" || qPx === "total_compute" || qPx === "kv_128k") {
    paretoAxis = qPx;
    if (qPx === "memory" || qPx === "footprint" || qPx === "compute") currentLens = qPx;
  }
  render();
}
init().catch(err => {
  document.getElementById("board-body").innerHTML = `<tr><td colspan="19" style="text-align:center;color:var(--rose)">Failed to load docs/data/leaderboard.json (${err}). Serve via GitHub Pages or <code>python -m http.server</code>.</td></tr>`;
});
