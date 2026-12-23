# Cell 1: Built-in interactive streaming web chat UI with Bearer API key support

CHAT_UI_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>mini-engine Chat</title>
  <style>
    :root {
      --bg: #0f172a;
      --panel: #1e293b;
      --border: #334155;
      --text: #f8fafc;
      --muted: #94a3b8;
      --user: #1d4ed8;
      --bot: #1e293b;
      --accent: #38bdf8;
      --green: #34d399;
    }
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      height: 100vh;
      display: flex;
      flex-direction: column;
    }
    header {
      background: var(--panel);
      border-bottom: 1px solid var(--border);
      padding: 12px 20px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      flex-wrap: wrap;
    }
    .title-group h1 { font-size: 1.05rem; font-weight: 600; }
    .title-group .sub { font-size: 0.78rem; color: var(--muted); }
    .controls { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; font-size: 0.82rem; }
    .controls label { color: var(--muted); display: flex; align-items: center; gap: 5px; }
    .controls input[type="number"] {
      width: 64px; padding: 4px 6px; border-radius: 6px;
      border: 1px solid var(--border); background: var(--bg); color: var(--text);
    }
    .controls input[type="password"] {
      width: 170px; padding: 4px 8px; border-radius: 6px;
      border: 1px solid var(--border); background: var(--bg); color: var(--text);
    }
    .btn {
      padding: 6px 12px; border-radius: 6px; border: 1px solid var(--border);
      background: #0f172a; color: var(--text); cursor: pointer; text-decoration: none;
      font-size: 0.82rem;
    }
    .btn:hover { border-color: var(--accent); color: var(--accent); }
    .sys-bar {
      background: #162033; border-bottom: 1px solid var(--border);
      padding: 8px 20px; display: flex; align-items: center; gap: 10px;
    }
    .sys-bar span { font-size: 0.78rem; color: var(--muted); white-space: nowrap; }
    .sys-bar input {
      flex: 1; padding: 5px 10px; border-radius: 6px; border: 1px solid var(--border);
      background: var(--bg); color: var(--text); font-size: 0.82rem;
    }
    #messages {
      flex: 1; overflow-y: auto; padding: 20px;
      display: flex; flex-direction: column; gap: 14px;
      max-width: 880px; width: 100%; margin: 0 auto;
    }
    .msg {
      padding: 12px 15px; border-radius: 10px; max-width: 85%;
      line-height: 1.5; white-space: pre-wrap; word-wrap: break-word; font-size: 0.94rem;
    }
    .msg.user { align-self: flex-end; background: var(--user); }
    .msg.assistant { align-self: flex-start; background: var(--bot); border: 1px solid var(--border); }
    .meta {
      font-size: 0.72rem; color: var(--green); margin-top: 8px;
      font-family: monospace;
    }
    footer {
      border-top: 1px solid var(--border); background: var(--panel); padding: 12px 20px;
    }
    .input-wrap {
      max-width: 880px; margin: 0 auto; display: flex; gap: 10px;
    }
    textarea {
      flex: 1; resize: none; padding: 10px 12px; border-radius: 8px;
      border: 1px solid var(--border); background: var(--bg); color: var(--text);
      font-size: 0.95rem; font-family: inherit; min-height: 44px; max-height: 140px;
    }
    #send-btn {
      padding: 0 18px; border-radius: 8px; border: none;
      background: var(--accent); color: #0f172a; font-weight: 600; cursor: pointer;
    }
    #send-btn:disabled { opacity: 0.5; cursor: not-allowed; }
  </style>
</head>
<body>
  <header>
    <div class="title-group">
      <h1>mini-engine Interactive Chat</h1>
      <div class="sub" id="model-info">Connecting to engine...</div>
    </div>
    <div class="controls">
      <label>API Key <input id="api-key" type="password" placeholder="Bearer token..." /></label>
      <label>Temp <input id="temp" type="number" step="0.1" min="0" max="2" value="0.7" /></label>
      <label>Max tokens <input id="max-tok" type="number" step="16" min="16" max="1024" value="256" /></label>
      <button class="btn" id="reset-btn" type="button">New Chat</button>
      <a class="btn" href="/dashboard" target="_blank">Dashboard</a>
    </div>
  </header>

  <div class="sys-bar">
    <span>System prompt:</span>
    <input id="sys-prompt" type="text" value="You are a helpful, concise assistant." />
  </div>

  <main id="messages"></main>

  <footer>
    <div class="input-wrap">
      <textarea id="prompt-input" rows="1" placeholder="Type a message and press Enter..."></textarea>
      <button id="send-btn" type="button">Send</button>
    </div>
  </footer>

  <script>
    const messagesEl = document.getElementById("messages");
    const inputEl = document.getElementById("prompt-input");
    const sendBtn = document.getElementById("send-btn");
    const resetBtn = document.getElementById("reset-btn");
    const sysInput = document.getElementById("sys-prompt");
    const apiKeyInput = document.getElementById("api-key");
    let history = [];
    let busy = false;

    // Load & persist API key in browser localStorage (shared with /dashboard)
    apiKeyInput.value = localStorage.getItem("mini_engine_api_key") || "";
    apiKeyInput.addEventListener("input", () => {
      localStorage.setItem("mini_engine_api_key", apiKeyInput.value.trim());
    });

    async function loadModelInfo() {
      try {
        const res = await fetch("/health");
        const h = await res.json();
        const authTxt = h.auth_required ? "Auth: ON" : "Auth: OFF";
        document.getElementById("model-info").textContent =
          `Model: ${h.model} | Policy: ${(h.eviction_policy || "lru").toUpperCase()} | KV Blocks: ${h.kv_blocks_total} | ${authTxt}`;
      } catch {
        document.getElementById("model-info").textContent = "Server unreachable";
      }
    }

    function appendBubble(role, text) {
      const div = document.createElement("div");
      div.className = `msg ${role}`;
      div.textContent = text;
      messagesEl.appendChild(div);
      messagesEl.scrollTop = messagesEl.scrollHeight;
      return div;
    }

    async function sendMessage() {
      const text = inputEl.value.trim();
      if (!text || busy) return;

      busy = true;
      sendBtn.disabled = true;
      inputEl.value = "";

      if (history.length === 0 && sysInput.value.trim()) {
        history.push({ role: "system", content: sysInput.value.trim() });
      }
      history.push({ role: "user", content: text });
      appendBubble("user", text);

      const botDiv = appendBubble("assistant", "");
      const bodySpan = document.createElement("span");
      const metaDiv = document.createElement("div");
      metaDiv.className = "meta";
      botDiv.appendChild(bodySpan);
      botDiv.appendChild(metaDiv);

      const t0 = performance.now();
      let reply = "";
      let usage = null;

      try {
        const headers = { "Content-Type": "application/json" };
        const key = apiKeyInput.value.trim();
        if (key) headers["Authorization"] = `Bearer ${key}`;

        const res = await fetch("/v1/chat/completions", {
          method: "POST",
          headers,
          body: JSON.stringify({
            messages: history,
            temperature: parseFloat(document.getElementById("temp").value) || 0.0,
            max_tokens: parseInt(document.getElementById("max-tok").value, 10) || 256,
            stream: true,
          }),
        });

        if (!res.ok) {
          const err = await res.json().catch(() => ({}));
          throw new Error(err?.error?.message || `HTTP ${res.status}`);
        }

        const reader = res.body.getReader();
        const decoder = new TextDecoder();
        let buffer = "";

        while (true) {
          const { done, value } = await reader.read();
          if (done) break;
          buffer += decoder.decode(value, { stream: true });
          const lines = buffer.split("\n");
          buffer = lines.pop() || "";

          for (const line of lines) {
            if (!line.startsWith("data: ")) continue;
            const payload = line.slice(6).trim();
            if (payload === "[DONE]") continue;
            const data = JSON.parse(payload);
            if (data.error) throw new Error(data.error.message);
            const delta = data.choices?.[0]?.delta?.content;
            if (delta) {
              reply += delta;
              bodySpan.textContent = reply;
              messagesEl.scrollTop = messagesEl.scrollHeight;
            }
            if (data.usage) usage = data.usage;
          }
        }

        history.push({ role: "assistant", content: reply });
        const dt = ((performance.now() - t0) / 1000).toFixed(2);
        if (usage) {
          const pct = usage.prompt_tokens > 0
            ? ((100 * (usage.cached_prefix_tokens || 0)) / usage.prompt_tokens).toFixed(1)
            : "0.0";
          metaDiv.textContent =
            `${dt}s · gen ${usage.completion_tokens} tok · prefix cache hit ${usage.cached_prefix_tokens || 0}/${usage.prompt_tokens} (${pct}%)`;
        }
      } catch (err) {
        bodySpan.textContent = `Error: ${err.message}`;
        history.pop();
      } finally {
        busy = false;
        sendBtn.disabled = false;
        inputEl.focus();
      }
    }

    sendBtn.addEventListener("click", sendMessage);
    inputEl.addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        sendMessage();
      }
    });
    resetBtn.addEventListener("click", () => {
      history = [];
      messagesEl.innerHTML = "";
    });

    loadModelInfo();
  </script>
</body>
</html>
"""
