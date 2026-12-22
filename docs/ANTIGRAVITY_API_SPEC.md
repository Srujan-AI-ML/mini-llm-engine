# Antigravity Frontend -> mini-engine Backend API Spec

Use this contract when building your web UI in Antigravity to connect to `mini-engine` on demand.

## 1. Configuration Values in Your Frontend
- **`API_BASE_URL`**: Your fixed ngrok HTTPS URL (e.g., `https://your-name.ngrok-free.app`) or `http://127.0.0.1:8000` locally.
- **`API_KEY`**: The secret token you created and stored in `MINI_ENGINE_API_KEY`.
- Include header `ngrok-skip-browser-warning: true` on fetch calls when using a free ngrok tunnel so ngrok never returns an interstitial HTML page to `fetch()`.

## 2. Endpoints

### A. Online / Offline Status Badge (Public — No Auth Required)
- **`GET {API_BASE_URL}/health`**
- **200 OK JSON:**
```json
{
  "status": "ok",
  "model": "Qwen/Qwen2.5-3B-Instruct",
  "auth_required": true,
  "active_requests": 0,
  "waiting_requests": 0,
  "triton_enabled": true,
  "prefix_cache_hit_rate_pct": 65.8,
  "kv_blocks_used": 0,
  "kv_blocks_total": 512
}
```
- If the request times out or fails -> display **Server Offline (GPU Sleeping)**.

### B. Streaming Chat Completion (Protected — Bearer Auth)
- **`POST {API_BASE_URL}/v1/chat/completions`**
- **Headers:**
  - `Content-Type: application/json`
  - `Authorization: Bearer <YOUR_API_KEY>`
  - `ngrok-skip-browser-warning: true`
- **Body:**
```json
{
  "messages": [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "Explain paged KV caching briefly."}
  ],
  "max_tokens": 256,
  "temperature": 0.7,
  "top_p": 0.9,
  "stream": true
}
```
- **Response (`text/event-stream`):**
  - Each line starts with `data: `.
  - Token chunks have `choices[0].delta.content`.
  - Final chunk includes `choices[0].finish_reason` (`"stop"` or `"length"`) and `usage`:
    `{ "prompt_tokens", "completion_tokens", "total_tokens", "cached_prefix_tokens" }`.
  - Stream terminates with `data: [DONE]`.
  - Error codes: `401` (bad API key), `400` (invalid request/limit), `429` (queue full), `503` (KV cache OOM).

### C. Live Telemetry for Embedded Dashboard Widget (Protected)
- **`GET {API_BASE_URL}/metrics`**
- **Headers:** `Authorization: Bearer <YOUR_API_KEY>`, `ngrok-skip-browser-warning: true`
- Returns `decode_tok_per_s`, `total_tok_per_s`, `prefix_cache_hit_rate_pct`, `kv_evictions`, `gpu_allocated_mb`, `gpu_total_mb`, `kv_pool_mb`, and `history` (60-point rolling series).

### D. Mid-Stream Stop Button (Protected)
- Aborting the browser `AbortController` automatically cancels the request and frees GPU KV blocks on disconnect.
- You can also call `POST {API_BASE_URL}/v1/requests/{completion_id}/cancel`.

## 3. Minimal Browser Streaming Snippet (JavaScript / TypeScript)
```javascript
async function streamFromMiniEngine(baseUrl, apiKey, messages, onToken, onUsage, signal) {
  const res = await fetch(`${baseUrl}/v1/chat/completions`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      "Authorization": `Bearer ${apiKey}`,
      "ngrok-skip-browser-warning": "true",
    },
    body: JSON.stringify({ messages, max_tokens: 256, temperature: 0.7, stream: true }),
    signal,
  });
  if (!res.ok) throw new Error(`HTTP ${res.status}: ${await res.text()}`);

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
      if (payload === "[DONE]") return;
      const data = JSON.parse(payload);
      if (data.error) throw new Error(data.error.message);
      const token = data.choices?.[0]?.delta?.content;
      if (token) onToken(token);
      if (data.usage && onUsage) onUsage(data.usage);
    }
  }
}
```
