# Cell 2: Self-contained HTML/JS live dashboard with Bearer API key support

DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>mini-engine Dashboard</title>
  <style>
    :root {
      --bg: #0f172a;
      --card: #1e293b;
      --border: #334155;
      --text: #f8fafc;
      --muted: #94a3b8;
      --accent: #38bdf8;
      --green: #34d399;
      --amber: #fbbf24;
      --purple: #a78bfa;
    }
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, monospace;
      background: var(--bg);
      color: var(--text);
      padding: 24px;
    }
    header {
      display: flex;
      justify-content: space-between;
      align-items: center;
      margin-bottom: 20px;
      border-bottom: 1px solid var(--border);
      padding-bottom: 14px;
      gap: 12px;
      flex-wrap: wrap;
    }
    h1 { font-size: 1.35rem; font-weight: 600; }
    .right-tools { display: flex; align-items: center; gap: 10px; }
    .right-tools input {
      width: 190px; padding: 5px 8px; border-radius: 6px;
      border: 1px solid var(--border); background: var(--card); color: var(--text);
      font-size: 0.82rem;
    }
    .badge {
      font-size: 0.8rem;
      padding: 4px 10px;
      border-radius: 999px;
      background: #064e3b;
      color: var(--green);
      border: 1px solid #059669;
    }
    .badge.warn {
      background: #451a03;
      color: var(--amber);
      border-color: #d97706;
    }
    .grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
      gap: 16px;
      margin-bottom: 20px;
    }
    .card {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 16px;
    }
    .label { font-size: 0.78rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.05em; }
    .value { font-size: 1.8rem; font-weight: 700; margin-top: 6px; }
    .sub { font-size: 0.82rem; color: var(--muted); margin-top: 6px; }
    .bar-bg {
      height: 8px;
      background: #0f172a;
      border-radius: 999px;
      margin-top: 10px;
      overflow: hidden;
    }
    .bar-fill { height: 100%; border-radius: 999px; transition: width 0.3s ease; }
    .charts {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(340px, 1fr));
      gap: 16px;
    }
    svg { width: 100%; height: 110px; margin-top: 10px; background: #0f172a; border-radius: 6px; }
  </style>
</head>
<body>
  <header>
    <div>
      <h1>mini-engine Live Dashboard</h1>
      <div class="sub" id="model-meta">Loading model metadata...</div>
    </div>
    <div class="right-tools">
      <input id="api-key" type="password" placeholder="API Key (if auth ON)" />
      <span class="badge" id="status-badge">CONNECTING</span>
    </div>
  </header>

  <section class="grid">
    <div class="card">
      <div class="label">Active Requests</div>
      <div class="value" id="active-req">0</div>
      <div class="sub" id="queue-sub">Waiting: 0 | Completed: 0</div>
    </div>

    <div class="card">
      <div class="label">Speed (Throughput)</div>
      <div class="value" style="color: var(--accent);" id="decode-tps">0.0 tok/s</div>
      <div class="sub" id="total-tps-sub">Total (prefill+decode): 0.0 tok/s</div>
    </div>

    <div class="card">
      <div class="label">Prefix Cache Hit Rate</div>
      <div class="value" style="color: var(--green);" id="hit-rate">0.0%</div>
      <div class="bar-bg"><div class="bar-fill" id="hit-bar" style="width:0%; background:var(--green);"></div></div>
      <div class="sub" id="evict-sub">Evictions: 0 | Policy: -</div>
    </div>

    <div class="card">
      <div class="label">KV Cache Blocks</div>
      <div class="value" style="color: var(--purple);" id="kv-occ">0.0%</div>
      <div class="bar-bg"><div class="bar-fill" id="kv-bar" style="width:0%; background:var(--purple);"></div></div>
      <div class="sub" id="kv-sub">Active: 0 | Cached: 0 | Total: 0</div>
    </div>

    <div class="card">
      <div class="label">GPU VRAM</div>
      <div class="value" style="color: var(--amber);" id="gpu-vram">0 MB</div>
      <div class="bar-bg"><div class="bar-fill" id="gpu-bar" style="width:0%; background:var(--amber);"></div></div>
      <div class="sub" id="gpu-sub">KV Pool: 0 MB</div>
    </div>
  </section>

  <section class="charts">
    <div class="card">
      <div class="label">Decode Throughput History (tok/s)</div>
      <svg id="chart-tps" viewBox="0 0 360 110" preserveAspectRatio="none"></svg>
    </div>
    <div class="card">
      <div class="label">Prefix Cache Hit Rate History (%)</div>
      <svg id="chart-hit" viewBox="0 0 360 110" preserveAspectRatio="none"></svg>
    </div>
  </section>

  <script>
    const apiKeyInput = document.getElementById("api-key");
    const badgeEl = document.getElementById("status-badge");
    let authPaused = false;

    apiKeyInput.value = localStorage.getItem("mini_engine_api_key") || "";
    apiKeyInput.addEventListener("input", () => {
      localStorage.setItem("mini_engine_api_key", apiKeyInput.value.trim());
      authPaused = false;
      refresh();
    });

    function renderSparkline(svgId, values, color, fixedMax) {
      const svg = document.getElementById(svgId);
      if (!values.length) { svg.innerHTML = ""; return; }
      const w = 360, h = 110, pad = 8;
      const maxVal = fixedMax || Math.max(1, ...values);
      const pts = values.map((v, i) => {
        const x = values.length === 1 ? w / 2 : pad + (i / (values.length - 1)) * (w - 2 * pad);
        const y = h - pad - (Math.min(v, maxVal) / maxVal) * (h - 2 * pad);
        return `${x.toFixed(1)},${y.toFixed(1)}`;
      }).join(" ");
      svg.innerHTML = `<polyline fill="none" stroke="${color}" stroke-width="2.5" points="${pts}" />`;
    }

    async function refresh() {
      if (authPaused) return;
      try {
        const headers = {};
        const key = apiKeyInput.value.trim();
        if (key) headers["Authorization"] = `Bearer ${key}`;

        const res = await fetch("/metrics", { headers });
        if (res.status === 401) {
          authPaused = true;
          badgeEl.textContent = "ENTER API KEY";
          badgeEl.classList.add("warn");
          document.getElementById("model-meta").textContent =
            "Server requires Bearer API key — paste your MINI_ENGINE_API_KEY in the box at top-right.";
          return;
        }
        if (!res.ok) throw new Error("HTTP " + res.status);
        const m = await res.json();

        badgeEl.textContent = "LIVE";
        badgeEl.classList.remove("warn");
        document.getElementById("model-meta").textContent =
          `Model: ${m.model} | Policy: ${m.eviction_policy.toUpperCase()} | Chunked Prefill: ${m.chunked_prefill_size ?? "off"} | Uptime: ${m.uptime_s}s`;

        document.getElementById("active-req").textContent = m.active_requests;
        document.getElementById("queue-sub").textContent =
          `Waiting: ${m.waiting_requests} | Completed: ${m.completed_requests}`;

        document.getElementById("decode-tps").textContent = `${m.decode_tok_per_s.toFixed(1)} tok/s`;
        document.getElementById("total-tps-sub").textContent =
          `Total (prefill+decode): ${m.total_tok_per_s.toFixed(1)} tok/s`;

        document.getElementById("hit-rate").textContent = `${m.prefix_cache_hit_rate_pct.toFixed(1)}%`;
        document.getElementById("hit-bar").style.width = `${m.prefix_cache_hit_rate_pct}%`;
        document.getElementById("evict-sub").textContent =
          `Hits: ${m.prefix_cache_hit_tokens}/${m.prefix_cache_total_prompt_tokens} tok | Evictions: ${m.kv_evictions}`;

        document.getElementById("kv-occ").textContent = `${m.kv_cache_occupancy_pct.toFixed(1)}%`;
        document.getElementById("kv-bar").style.width = `${m.kv_cache_occupancy_pct}%`;
        document.getElementById("kv-sub").textContent =
          `Active: ${m.kv_blocks_used} | Cached: ${m.kv_blocks_cached} | Total: ${m.kv_blocks_total}`;

        const gpuPct = m.gpu_total_mb > 0 ? Math.min(100, (100 * m.gpu_allocated_mb / m.gpu_total_mb)) : 0;
        document.getElementById("gpu-vram").textContent = `${(m.gpu_allocated_mb / 1024).toFixed(2)} GB`;
        document.getElementById("gpu-bar").style.width = `${gpuPct.toFixed(1)}%`;
        document.getElementById("gpu-sub").textContent =
          `Reserved: ${(m.gpu_reserved_mb / 1024).toFixed(2)} / ${(m.gpu_total_mb / 1024).toFixed(2)} GB | KV Pool: ${m.kv_pool_mb} MB`;

        const hist = m.history || [];
        renderSparkline("chart-tps", hist.map(p => p.decode_tok_per_s), "#38bdf8", null);
        renderSparkline("chart-hit", hist.map(p => p.prefix_cache_hit_rate_pct), "#34d399", 100);
      } catch (err) {
        badgeEl.textContent = "OFFLINE";
        badgeEl.classList.add("warn");
      }
    }

    refresh();
    setInterval(refresh, 1000);
  </script>
</body>
</html>
"""
