export const DEVELOPER_UI_HTML = `<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>An-Ra</title>
  <meta name="description" content="An-Ra developer console, HEXCORE GitHub push automation, runtime telemetry, and evaluation gates.">
  <meta property="og:title" content="An-Ra">
  <meta property="og:description" content="An-Ra developer console, HEXCORE GitHub push automation, runtime telemetry, and evaluation gates.">
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap" rel="stylesheet">
  <style>
    :root {
      --bg: #07090e;
      --surface: #0d121a;
      --surface-2: #121925;
      --border: #1e293b;
      --border-strong: #334155;
      --text: #f1f5f9;
      --muted: #94a3b8;
      --accent: #0ea5e9;
      --accent-hover: #38bdf8;
      --success: #16a34a;
      --warning: #d97706;
      --danger: #dc2626;
      --font-sans: "Plus Jakarta Sans", ui-sans-serif, system-ui, -apple-system, sans-serif;
      --font-mono: "JetBrains Mono", ui-monospace, SFMono-Regular, Consolas, monospace;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      min-height: 100vh;
      background: var(--bg);
      color: var(--text);
      font-family: var(--font-sans);
      font-size: 14px;
      line-height: 1.5;
      -webkit-font-smoothing: antialiased;
    }
    button, input, textarea, select { font: inherit; }
    .tabular { font-family: var(--font-mono); font-variant-numeric: tabular-nums; }
    .app { min-height: 100vh; display: grid; grid-template-rows: 64px 1fr; }

    /* 3-Zone Top Bar */
    header {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 32px;
      padding: 0 24px;
      border-bottom: 1px solid var(--border);
      background: var(--surface);
      position: sticky;
      top: 0;
      z-index: 10;
    }
    .brand {
      font-size: 16px;
      font-weight: 700;
      letter-spacing: -0.01em;
      color: var(--text);
      white-space: nowrap;
      flex-shrink: 0;
      text-decoration: none;
    }
    nav {
      display: flex;
      align-items: center;
      gap: 24px;
    }
    nav button {
      background: transparent;
      border: none;
      border-bottom: 2px solid transparent;
      color: var(--muted);
      padding: 20px 2px 18px;
      font-size: 14px;
      font-weight: 500;
      cursor: pointer;
      white-space: nowrap;
      flex-shrink: 0;
      transition: color 150ms ease, border-color 150ms ease;
    }
    nav button:hover { color: var(--text); }
    nav button.active {
      color: var(--text);
      border-bottom-color: var(--accent);
      font-weight: 600;
    }
    .header-action {
      flex-shrink: 0;
    }

    /* Buttons & Inputs */
    .btn {
      display: inline-flex;
      align-items: center;
      justify-content: center;
      gap: 8px;
      padding: 9px 18px;
      border-radius: 8px;
      border: 1px solid var(--border-strong);
      background: var(--surface-2);
      color: var(--text);
      font-size: 13px;
      font-weight: 600;
      cursor: pointer;
      white-space: nowrap;
      flex-shrink: 0;
      transition: background 150ms ease, border-color 150ms ease, opacity 150ms ease;
    }
    .btn:hover:not(:disabled) {
      border-color: var(--accent);
      background: #172233;
    }
    .btn:disabled { opacity: 0.48; cursor: not-allowed; }
    .btn-primary {
      background: var(--accent);
      border-color: var(--accent);
      color: #04101a;
    }
    .btn-primary:hover:not(:disabled) {
      background: var(--accent-hover);
      border-color: var(--accent-hover);
    }
    .btn-sm { padding: 6px 12px; font-size: 12px; }
    .input {
      width: 100%;
      padding: 9px 12px;
      border-radius: 8px;
      border: 1px solid var(--border);
      background: var(--bg);
      color: var(--text);
      outline: none;
      transition: border-color 150ms ease;
    }
    .input:focus { border-color: var(--accent); }

    /* Main Workspace */
    main {
      padding: 24px;
      max-width: 1440px;
      width: 100%;
      margin: 0 auto;
    }
    .hidden { display: none !important; }

    /* Git Push Split Layout */
    .git-layout {
      display: grid;
      grid-template-columns: minmax(380px, 470px) minmax(0, 1fr);
      gap: 24px;
      align-items: start;
    }
    .panel {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 10px;
      overflow: hidden;
    }
    .panel-head {
      padding: 16px 20px;
      border-bottom: 1px solid var(--border);
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
    }
    .panel-head h2, .panel-head h3 {
      margin: 0;
      font-size: 15px;
      font-weight: 600;
      color: var(--text);
    }
    .panel-body { padding: 20px; }
    .stack { display: flex; flex-direction: column; gap: 20px; }
    .row { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
    .between { display: flex; align-items: center; justify-content: space-between; gap: 12px; }
    .meta-line {
      display: flex;
      align-items: center;
      gap: 8px;
      flex-wrap: wrap;
      font-size: 12px;
      color: var(--muted);
    }
    .divider {
      height: 1px;
      background: var(--border);
      margin: 16px 0;
    }

    /* Metric Grid */
    .stat-grid {
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 12px;
    }
    .stat-grid-2 {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 12px;
    }
    .stat {
      padding: 12px 14px;
      background: var(--bg);
      border: 1px solid var(--border);
      border-radius: 8px;
    }
    .stat-label {
      font-size: 12px;
      color: var(--muted);
      margin-bottom: 4px;
    }
    .stat-value {
      font-size: 15px;
      font-weight: 600;
      color: var(--text);
      overflow-wrap: anywhere;
    }
    .text-success { color: #4ade80; }
    .text-warning { color: #fbbf24; }
    .text-danger { color: #f87171; }
    .text-muted { color: var(--muted); }

    /* Field Group */
    .field { display: flex; flex-direction: column; gap: 6px; }
    .field label { font-size: 12px; font-weight: 600; color: var(--muted); }
    .checkbox-row {
      display: flex;
      align-items: center;
      gap: 10px;
      font-size: 13px;
      color: var(--text);
      cursor: pointer;
    }

    /* Status Notice */
    .notice {
      padding: 14px 16px;
      border-radius: 8px;
      border: 1px solid var(--border);
      background: var(--bg);
      font-size: 13px;
    }
    .notice-success { border-color: rgba(22, 163, 74, 0.5); }
    .notice-warning { border-color: rgba(217, 119, 6, 0.5); }
    .notice-danger { border-color: rgba(220, 38, 38, 0.55); }
    .notice-title { font-weight: 600; margin-bottom: 4px; }
    .notice a { color: var(--accent-hover); text-decoration: underline; }

    /* Transcript & Code */
    pre {
      margin: 0;
      padding: 14px;
      border-radius: 8px;
      background: var(--bg);
      border: 1px solid var(--border);
      color: #cbd5e1;
      font-family: var(--font-mono);
      font-size: 12px;
      line-height: 1.55;
      white-space: pre-wrap;
      word-break: break-word;
      max-height: 240px;
      overflow: auto;
    }

    /* Segmented Filter Controls */
    .seg {
      display: inline-flex;
      gap: 4px;
      padding: 3px;
      border-radius: 8px;
      background: var(--bg);
      border: 1px solid var(--border);
    }
    .seg button {
      border: none;
      background: transparent;
      color: var(--muted);
      padding: 6px 10px;
      border-radius: 6px;
      font-size: 12px;
      font-weight: 500;
      cursor: pointer;
      white-space: nowrap;
    }
    .seg button.active {
      background: var(--surface-2);
      color: var(--text);
      font-weight: 600;
    }

    /* File Manifest Table */
    .table-wrap {
      border: 1px solid var(--border);
      border-radius: 8px;
      overflow: auto;
      max-height: 430px;
      background: var(--bg);
    }
    table {
      width: 100%;
      border-collapse: collapse;
      font-size: 13px;
    }
    th {
      text-align: left;
      padding: 10px 14px;
      font-size: 12px;
      font-weight: 600;
      color: var(--muted);
      border-bottom: 1px solid var(--border);
      background: var(--surface);
      position: sticky;
      top: 0;
    }
    td {
      padding: 9px 14px;
      border-bottom: 1px solid rgba(30, 41, 59, 0.65);
      vertical-align: middle;
    }
    tr:last-child td { border-bottom: none; }
    tr:hover td { background: rgba(255, 255, 255, 0.02); }
    .num { text-align: right; white-space: nowrap; }

    /* Existing Dashboard & Matrix Views */
    .grid {
      display: grid;
      grid-template-columns: minmax(320px, 420px) 1fr;
      gap: 20px;
      min-height: 580px;
    }
    .matrix-grid {
      display: grid;
      grid-template-columns: 1.15fr 0.85fr;
      gap: 20px;
      min-height: 580px;
    }
    .chat { display: flex; flex-direction: column; height: 640px; }
    .messages {
      flex: 1;
      overflow: auto;
      padding: 18px;
      display: flex;
      flex-direction: column;
      gap: 12px;
    }
    .msg {
      max-width: 86%;
      padding: 12px 14px;
      border-radius: 8px;
      line-height: 1.5;
      white-space: pre-wrap;
      border: 1px solid var(--border);
      background: var(--surface-2);
    }
    .msg.user {
      align-self: flex-end;
      background: rgba(14, 165, 233, 0.14);
      border-color: rgba(14, 165, 233, 0.4);
    }
    .msg.assistant { align-self: flex-start; }
    .chat-form {
      display: flex;
      gap: 10px;
      padding: 14px;
      border-top: 1px solid var(--border);
      background: var(--bg);
    }
    .chat-form textarea {
      flex: 1;
      resize: none;
      min-height: 44px;
      max-height: 120px;
      border-radius: 8px;
      background: var(--surface);
      color: var(--text);
      border: 1px solid var(--border);
      padding: 10px 12px;
      outline: none;
    }
    .bars { display: flex; flex-direction: column; gap: 10px; }
    .bar-row { display: grid; gap: 4px; }
    .bar-top { display: flex; justify-content: space-between; color: var(--muted); font-size: 12px; }
    .bar { height: 6px; background: var(--bg); border-radius: 99px; overflow: hidden; }
    .bar-fill { height: 100%; background: var(--accent); }
    .url-copy {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      padding: 8px 10px;
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 6px;
      font-size: 12px;
    }
    .url-copy code {
      font-family: var(--font-mono);
      font-size: 11px;
      color: var(--text);
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
    }

    @media (max-width: 1024px) {
      .git-layout, .grid, .matrix-grid { grid-template-columns: 1fr; }
      .stat-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
      header { padding: 0 16px; gap: 16px; }
      main { padding: 16px; }
    }
  </style>
</head>
<body>
  <div class="app">
    <header>
      <a href="/" class="brand">An-Ra</a>
      <nav aria-label="Primary navigation">
        <button id="tab-gitpush" class="active" type="button">Git Push</button>
        <button id="tab-dashboard" type="button">Dashboard</button>
        <button id="tab-matrix" type="button">Matrix</button>
      </nav>
      <div class="header-action">
        <button class="btn" id="refresh" type="button">Refresh</button>
      </div>
    </header>

    <main>
      <!-- Git Push Workspace -->
      <section id="gitpush" class="git-layout">
        <div class="stack">
          <div class="panel">
            <div class="panel-head">
              <h2>Repository Push Control</h2>
              <span class="meta-line tabular" id="git-repo-label">dhurv0045com-spec/An-Ra-the-new-AGI</span>
            </div>
            <div class="panel-body stack">
              <div class="stat-grid-2">
                <div class="stat">
                  <div class="stat-label">Ready Commit</div>
                  <div class="stat-value tabular" id="git-head-short">-</div>
                </div>
                <div class="stat">
                  <div class="stat-label">Branch Status</div>
                  <div class="stat-value tabular" id="git-ahead">-</div>
                </div>
                <div class="stat">
                  <div class="stat-label">Files Changed</div>
                  <div class="stat-value tabular" id="git-file-count">-</div>
                </div>
                <div class="stat">
                  <div class="stat-label">Diff Volume</div>
                  <div class="stat-value tabular" id="git-diff-stat">-</div>
                </div>
              </div>

              <div class="notice" id="git-auth-box">
                <div class="notice-title" id="git-auth-title">Checking server credentials...</div>
                <div class="text-muted" id="git-auth-detail">Inspecting server-side Secrets and GitHub OAuth configuration.</div>
              </div>

              <div class="field">
                <label for="git-branch-input">Target Branch</label>
                <input id="git-branch-input" class="input tabular" type="text" value="anra-hexcore" autocomplete="off">
              </div>

              <div class="field">
                <label for="git-commit-msg">Commit Message (used if new workspace edits exist)</label>
                <input id="git-commit-msg" class="input" type="text" value="C4-01..C4-08 & P0 Memoryless Retention: Causal Interventions, MST, Routing, 2x2x2 Factorial, Spectral Repair, N=128/L=64, Transfer & DSR">
              </div>

              <label class="checkbox-row">
                <input id="git-sync-workspace" type="checkbox" checked>
                <span>Sync latest workspace files before pushing</span>
              </label>

              <div class="row">
                <button class="btn btn-primary" id="btn-git-push" type="button">Run git push to anra-hexcore</button>
                <button class="btn" id="btn-git-verify" type="button">Verify Token Access</button>
              </div>

              <div class="row">
                <button class="btn btn-sm" id="btn-github-oauth" type="button">Connect GitHub OAuth</button>
                <button class="btn btn-sm hidden" id="btn-github-logout" type="button">Disconnect OAuth</button>
                <a class="btn btn-sm" id="btn-download-bundle" href="/api/git/bundle" download="anra_hexcore_cycle6.bundle">Download .bundle</a>
              </div>

              <div class="divider"></div>

              <div class="stack" style="gap: 10px;">
                <div style="font-size: 13px; font-weight: 600;">Secret &amp; OAuth Configuration</div>
                <div class="text-muted" style="font-size: 12px;">
                  Fastest path: save a fine-grained GitHub PAT (Repository access: Only select repositories -> An-Ra-the-new-AGI; Contents: Read and write) as <span class="tabular">githubtoken</span> in AI Studio Settings -> Secrets, then click Run git push.
                </div>
                <div class="text-muted" style="font-size: 12px;">
                  Or register a GitHub OAuth App with <span class="tabular">GITHUB_CLIENT_ID</span> and <span class="tabular">GITHUB_CLIENT_SECRET</span> using this callback URL:
                </div>
                <div class="url-copy">
                  <code id="git-callback-url">loading...</code>
                  <button class="btn btn-sm" id="btn-copy-callback" type="button">Copy</button>
                </div>
              </div>
            </div>
          </div>
        </div>

        <div class="stack">
          <div class="panel">
            <div class="panel-head">
              <h2>Push Result &amp; Transcript</h2>
              <span class="meta-line tabular" id="git-push-state">Ready</span>
            </div>
            <div class="panel-body stack" style="gap: 14px;">
              <div class="notice hidden" id="git-result-banner">
                <div class="notice-title" id="git-result-title"></div>
                <div id="git-result-body"></div>
              </div>
              <pre id="git-transcript">No push executed in this session yet. Click "Run git push to anra-hexcore" to push the latest C4 Priorities & P0 Retention commit.</pre>
            </div>
          </div>

          <div class="panel">
            <div class="panel-head">
              <h2>HEXCORE File Manifest</h2>
              <span class="meta-line tabular" id="git-manifest-summary">Loading...</span>
            </div>
            <div class="panel-body stack" style="gap: 14px;">
              <div class="between" style="flex-wrap: wrap;">
                <div class="seg" role="tablist" aria-label="Filter changed files">
                  <button class="active" type="button" data-cat="All">All</button>
                  <button type="button" data-cat="Production">Production</button>
                  <button type="button" data-cat="Tests">Tests</button>
                  <button type="button" data-cat="Research">Research</button>
                </div>
                <input id="git-file-search" class="input" style="max-width: 260px;" type="search" placeholder="Filter file paths...">
              </div>

              <div class="table-wrap">
                <table>
                  <thead>
                    <tr>
                      <th>Repository Path</th>
                      <th>Category</th>
                      <th class="num">Lines</th>
                    </tr>
                  </thead>
                  <tbody id="git-manifest-tbody">
                    <tr><td colspan="3" class="text-muted">Loading file manifest...</td></tr>
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        </div>
      </section>

      <!-- Existing An-Ra Runtime Dashboard -->
      <section id="dashboard" class="grid hidden">
        <div class="panel">
          <div class="panel-head">
            <h2>Runtime</h2>
            <span class="meta-line tabular" id="runtime-line">loading</span>
          </div>
          <div class="panel-body stack">
            <div class="stat-grid-2">
              <div class="stat"><div class="stat-label">Status</div><div class="stat-value tabular" id="status-status">-</div></div>
              <div class="stat"><div class="stat-label">Device</div><div class="stat-value tabular" id="status-device">-</div></div>
              <div class="stat"><div class="stat-label">Profile</div><div class="stat-value tabular" id="status-profile">-</div></div>
              <div class="stat"><div class="stat-label">Params</div><div class="stat-value tabular" id="status-params">-</div></div>
            </div>
            <div class="stat">
              <div class="stat-label">Checkpoint</div>
              <div class="stat-value tabular" id="status-checkpoint">-</div>
            </div>
          </div>
        </div>
        <div class="panel chat">
          <div class="panel-head">
            <h2>Neural Interface</h2>
            <span class="meta-line tabular" id="chat-status">ready</span>
          </div>
          <div class="messages" id="messages">
            <div class="msg assistant">Neural bridge established. Ask the model a task or run an experiment prompt.</div>
          </div>
          <form class="chat-form" id="chat-form">
            <textarea id="prompt" placeholder="Talk to An-Ra..." rows="2"></textarea>
            <select id="model-mode" class="btn" aria-label="Runtime mode">
              <option value="diagnostic">Diagnostic</option>
              <option value="native">Native</option>
              <option value="full_system">Full system</option>
            </select>
            <select id="response-tokens" class="btn" aria-label="Maximum response tokens">
              <option value="8">8 tokens</option>
              <option value="16" selected>16 tokens</option>
              <option value="32">32 tokens</option>
              <option value="64">64 tokens</option>
              <option value="128">128 tokens</option>
            </select>
            <button class="btn btn-primary" id="send" type="submit">Send</button>
          </form>
        </div>
      </section>

      <!-- Existing Developer Matrix -->
      <section id="matrix" class="matrix-grid hidden">
        <div class="panel">
          <div class="panel-head">
            <h2>Developer Matrix</h2>
            <span class="meta-line tabular" id="matrix-line">loading</span>
          </div>
          <div class="panel-body stack">
            <div class="row">
              <button class="btn btn-sm" id="run-rollback" type="button">Rollback drill</button>
              <button class="btn btn-sm" id="run-recovery" type="button">200-prompt gate</button>
              <button class="btn btn-sm" id="run-private" type="button">Full promotion eval</button>
              <button class="btn btn-sm" id="run-integration" type="button">Integration probe</button>
              <button class="btn btn-sm" id="open-review" type="button">Review outputs</button>
            </div>
            <div class="stat-grid">
              <div class="stat"><div class="stat-label">Train Step</div><div class="stat-value tabular" id="matrix-step">-</div></div>
              <div class="stat"><div class="stat-label">Best Loss</div><div class="stat-value tabular" id="matrix-loss">-</div></div>
              <div class="stat"><div class="stat-label">Context</div><div class="stat-value tabular" id="matrix-context">-</div></div>
              <div class="stat"><div class="stat-label">Sessions</div><div class="stat-value tabular" id="matrix-sessions">-</div></div>
            </div>
            <div>
              <div class="stat-label">Runtime Payload</div>
              <pre id="status-json">{}</pre>
            </div>
          </div>
        </div>
        <div class="panel">
          <div class="panel-head"><h2>Diagnostics &amp; State</h2></div>
          <div class="panel-body stack">
            <div class="bars" id="hal-bars"></div>
            <div><div class="stat-label">HAL Raw</div><pre id="hal-json">{}</pre></div>
            <div><div class="stat-label">Sessions</div><pre id="sessions-json">{}</pre></div>
            <div><div class="stat-label">Last Generation Trace</div><pre id="trace-json">No generation trace yet.</pre></div>
            <div><div class="stat-label">Ledger Trust Surface</div><pre id="trust-json">No trust evidence yet.</pre></div>
            <div><div class="stat-label">Evaluation Gates</div><pre id="evaluation-json">{}</pre></div>
            <div id="review-section" class="hidden stack">
              <div class="between">
                <h3>Blinded Coherence Review</h3>
                <span class="meta-line tabular" id="review-status">-</span>
              </div>
              <pre id="review-prompt"></pre>
              <pre id="review-response"></pre>
              <div class="row">
                <button class="btn btn-sm" id="review-reject" type="button">Reject</button>
                <button class="btn btn-primary btn-sm" id="review-accept" type="button">Coherent</button>
              </div>
            </div>
          </div>
        </div>
      </section>
    </main>
  </div>

  <script>
    const $ = (id) => document.getElementById(id);
    const fmt = (v) => v === null || v === undefined || v === "" ? "-" : (typeof v === "number" ? (Number.isInteger(v) ? String(v) : v.toFixed(4)) : String(v));

    let oauthSessionToken = null;
    let gitManifestFiles = [];
    let selectedCategory = "All";
    let reviewQueue = [];
    let reviewVotes = {};
    let reviewIndex = 0;

    function setTab(name) {
      ["gitpush", "dashboard", "matrix"].forEach((tab) => {
        $(tab).classList.toggle("hidden", tab !== name);
        $(\`tab-\${tab}\`).classList.toggle("active", tab === name);
      });
    }

    function gitHeaders(isJson = false) {
      const headers = { "X-Requested-With": "AnRaConsole" };
      if (isJson) headers["Content-Type"] = "application/json";
      if (oauthSessionToken) headers["Authorization"] = \`Bearer \${oauthSessionToken}\`;
      return headers;
    }

    async function getJson(path, headers = {}) {
      const res = await fetch(path, { headers });
      if (!res.ok) throw new Error(\`\${path} -> \${res.status} \${await res.text()}\`);
      return res.json();
    }

    function renderManifest() {
      const query = ($("git-file-search").value || "").trim().toLowerCase();
      const filtered = gitManifestFiles.filter((item) => {
        if (selectedCategory !== "All" && item.category !== selectedCategory) return false;
        if (query && !item.path.toLowerCase().includes(query)) return false;
        return true;
      });
      $("git-manifest-summary").textContent = \`Showing \${filtered.length} of \${gitManifestFiles.length} files\`;
      const tbody = $("git-manifest-tbody");
      tbody.textContent = "";
      if (filtered.length === 0) {
        const tr = document.createElement("tr");
        const td = document.createElement("td");
        td.colSpan = 3;
        td.className = "text-muted";
        td.textContent = "No matching files.";
        tr.appendChild(td);
        tbody.appendChild(tr);
        return;
      }
      for (const f of filtered) {
        const tr = document.createElement("tr");
        const tdPath = document.createElement("td");
        tdPath.className = "tabular";
        tdPath.textContent = f.path;
        const tdCat = document.createElement("td");
        tdCat.className = "text-muted";
        tdCat.textContent = f.category;
        const tdLines = document.createElement("td");
        tdLines.className = "num tabular";
        tdLines.textContent = \`+\${f.added} / -\${f.deleted}\`;
        tr.appendChild(tdPath);
        tr.appendChild(tdCat);
        tr.appendChild(tdLines);
        tbody.appendChild(tr);
      }
    }

    function showResultBanner(variant, title, bodyText, commitUrl) {
      const banner = $("git-result-banner");
      banner.className = \`notice \${variant === "success" ? "notice-success" : variant === "danger" ? "notice-danger" : "notice-warning"}\`;
      $("git-result-title").textContent = title;
      const body = $("git-result-body");
      body.textContent = "";
      const p = document.createElement("div");
      p.textContent = bodyText;
      body.appendChild(p);
      if (commitUrl && commitUrl.startsWith("https://github.com/")) {
        const linkWrap = document.createElement("div");
        linkWrap.style.marginTop = "6px";
        const a = document.createElement("a");
        a.href = commitUrl;
        a.target = "_blank";
        a.rel = "noopener noreferrer";
        a.textContent = commitUrl;
        linkWrap.appendChild(a);
        body.appendChild(linkWrap);
      }
    }

    async function refreshGitStatus() {
      try {
        const data = await getJson("/api/git/status", gitHeaders(false));
        $("git-repo-label").textContent = data.repo || "dhurv0045com-spec/An-Ra-the-new-AGI";
        $("git-head-short").textContent = data.head_short || "-";
        $("git-ahead").textContent = data.ahead_count > 0
          ? \`\${data.branch} (ahead \${data.ahead_count})\`
          : \`\${data.branch} (up to date)\`;
        $("git-file-count").textContent = String(data.stats?.file_count ?? 0);
        $("git-diff-stat").textContent = \`+\${data.stats?.added ?? 0} / -\${data.stats?.deleted ?? 0}\`;
        $("git-callback-url").textContent = data.auth?.callback_url || \`\${window.location.origin}/auth/callback\`;

        const auth = data.auth || {};
        const authBox = $("git-auth-box");
        const authTitle = $("git-auth-title");
        const authDetail = $("git-auth-detail");

        if (auth.active_mode === "oauth") {
          authBox.className = "notice notice-success";
          authTitle.textContent = \`Connected via GitHub OAuth (@\${auth.oauth_login})\`;
          authDetail.textContent = "Server-side OAuth session active. Ready to execute git push.";
        } else if (auth.active_mode === "server_secret") {
          authBox.className = "notice notice-success";
          authTitle.textContent = \`Server secret detected (\${auth.server_secret_key})\`;
          authDetail.textContent = "Credentials stay strictly on the server. Click Run git push to push to GitHub.";
        } else {
          authBox.className = "notice notice-warning";
          authTitle.textContent = "Waiting for GitHub secret or OAuth";
          authDetail.textContent = "No server-side 'githubtoken' secret or OAuth session detected yet. Save 'githubtoken' in AI Studio Settings -> Secrets, or configure GitHub OAuth.";
        }

        $("btn-github-oauth").disabled = !auth.oauth_configured;
        $("btn-github-oauth").textContent = auth.oauth_configured
          ? (auth.oauth_connected ? \`Reconnect (@\${auth.oauth_login})\` : "Connect GitHub OAuth")
          : "OAuth Not Configured";
        $("btn-github-logout").classList.toggle("hidden", !auth.oauth_connected);
        $("btn-download-bundle").classList.toggle("hidden", !data.bundle_available);

        gitManifestFiles = Array.isArray(data.files) ? data.files : [];
        renderManifest();

        if (data.last_push && !data.push_in_flight) {
          const lp = data.last_push;
          $("git-push-state").textContent = lp.status === "success" ? \`Pushed \${lp.commitSha.slice(0, 7)}\` : "Last push failed";
          $("git-transcript").textContent = lp.transcript || lp.message;
          showResultBanner(
            lp.status === "success" ? "success" : "danger",
            lp.message,
            lp.remediation || \`Authenticated via \${lp.authMode}\`,
            lp.commitUrl
          );
        }
      } catch (err) {
        $("git-push-state").textContent = "Status error";
        $("git-transcript").textContent = String(err);
      }
    }

    async function handleGitPush() {
      const btn = $("btn-git-push");
      const branch = $("git-branch-input").value.trim() || "anra-hexcore";
      const commitMessage = $("git-commit-msg").value.trim();
      const syncWorkspace = $("git-sync-workspace").checked;

      btn.disabled = true;
      btn.textContent = "Pushing to GitHub...";
      $("git-push-state").textContent = "Running git push...";
      $("git-transcript").textContent = \`Running server-side git push to origin/\${branch}...\`;

      try {
        const res = await fetch("/api/git/push", {
          method: "POST",
          headers: gitHeaders(true),
          body: JSON.stringify({
            branch,
            commit_message: commitMessage,
            sync_workspace: syncWorkspace,
          }),
        });
        const data = await res.json();
        $("git-transcript").textContent = data.transcript || data.message || JSON.stringify(data, null, 2);
        if (res.ok && data.status === "success") {
          $("git-push-state").textContent = \`Pushed \${(data.commitSha || "").slice(0, 7)}\`;
          showResultBanner(
            "success",
            data.message || "Push completed.",
            \`Authenticated via \${data.authMode}.\`,
            data.commitUrl
          );
        } else {
          $("git-push-state").textContent = "Push failed";
          showResultBanner(
            "danger",
            data.message || "Git push failed.",
            data.remediation || "Inspect the transcript below for details.",
            null
          );
        }
        await refreshGitStatus();
      } catch (err) {
        $("git-push-state").textContent = "Request error";
        $("git-transcript").textContent = String(err);
        showResultBanner("danger", "Push request failed", String(err), null);
      } finally {
        btn.disabled = false;
        btn.textContent = \`Run git push to \${$("git-branch-input").value.trim() || "anra-hexcore"}\`;
      }
    }

    async function handleVerifyToken() {
      const btn = $("btn-git-verify");
      btn.disabled = true;
      btn.textContent = "Verifying...";
      try {
        const res = await fetch("/api/git/verify", {
          method: "POST",
          headers: gitHeaders(true),
          body: JSON.stringify({}),
        });
        const data = await res.json();
        $("git-transcript").textContent = JSON.stringify(data, null, 2);
        if (data.ok) {
          showResultBanner(
            "success",
            \`Verified GitHub access as @\${data.login}\`,
            \`Auth mode: \${data.auth_mode} | Remote HEAD: \${data.remote_head || "-"} | Branch protected: \${data.branch_protected}\`,
            null
          );
        } else {
          showResultBanner(
            "warning",
            data.message || "Credential verification failed",
            data.remediation || "Check server Secrets configuration.",
            null
          );
        }
      } catch (err) {
        showResultBanner("danger", "Verification failed", String(err), null);
      } finally {
        btn.disabled = false;
        btn.textContent = "Verify Token Access";
      }
    }

    async function handleConnectOAuth() {
      try {
        const data = await getJson("/api/github/auth/url", gitHeaders(false));
        const popup = window.open(data.url, "github_oauth_popup", "width=620,height=720");
        if (!popup) {
          showResultBanner("warning", "Popup blocked", "Allow popups for this preview tab to sign in with GitHub.", null);
        }
      } catch (err) {
        showResultBanner("warning", "GitHub OAuth not configured", String(err), null);
      }
    }

    async function handleLogoutOAuth() {
      try {
        await fetch("/api/github/auth/logout", {
          method: "POST",
          headers: gitHeaders(true),
          body: JSON.stringify({}),
        });
      } finally {
        oauthSessionToken = null;
        await refreshGitStatus();
      }
    }

    window.addEventListener("message", (event) => {
      const origin = event.origin || "";
      if (!origin.endsWith(".run.app") && !origin.includes("localhost") && !origin.includes("127.0.0.1")) {
        return;
      }
      if (event.data?.type === "OAUTH_AUTH_SUCCESS" && event.data.sessionToken) {
        oauthSessionToken = String(event.data.sessionToken);
        showResultBanner(
          "success",
          \`Signed in to GitHub as @\${event.data.login || "user"}\`,
          "Click Run git push to push commit fa332a7 to anra-hexcore.",
          null
        );
        refreshGitStatus();
      } else if (event.data?.type === "OAUTH_AUTH_ERROR") {
        showResultBanner("danger", "GitHub OAuth failed", String(event.data.error || "Authorization failed"), null);
      }
    });

    async function postDiagnostic(path, buttonId, runningLabel) {
      const button = $(buttonId);
      button.disabled = true;
      $("matrix-line").textContent = runningLabel;
      try {
        const res = await fetch(path, { method: "POST" });
        const payload = await res.json();
        if (!res.ok) throw new Error(JSON.stringify(payload));
        $("evaluation-json").textContent = JSON.stringify(payload, null, 2);
        await getJson("/diagnostics/release-evidence");
        await refreshRuntime();
      } catch (error) {
        $("evaluation-json").textContent = \`Diagnostic failed: \${error}\`;
      } finally {
        button.disabled = false;
      }
    }

    async function refreshRuntime() {
      try {
        const [status, hal, sessions, evaluation] = await Promise.all([
          getJson("/status"),
          getJson("/hal/state"),
          getJson("/sessions"),
          getJson("/evaluations/current"),
        ]);
        const cp = status.checkpoint_state || {};
        const modelReady = status.readiness?.ready === true;
        const readinessLabel = modelReady
          ? \`ready · \${new Date().toLocaleTimeString()}\`
          : \`\${status.readiness?.stage || "starting"} · \${Math.round((status.readiness?.progress || 0) * 100)}%\`;
        $("runtime-line").textContent = readinessLabel;
        $("matrix-line").textContent = readinessLabel;
        $("send").disabled = !modelReady;
        $("prompt").disabled = !modelReady;
        ["run-rollback", "run-recovery", "run-private", "run-integration"].forEach((id) => {
          $(id).disabled = !modelReady;
        });
        $("status-status").textContent = fmt(status.status);
        $("status-device").textContent = fmt(status.device);
        $("status-profile").textContent = fmt(status.profile);
        $("status-params").textContent = fmt(status.param_count);
        $("status-checkpoint").textContent = fmt(status.checkpoint);
        $("matrix-step").textContent = fmt(cp.global_step);
        $("matrix-loss").textContent = fmt(cp.best_loss);
        $("matrix-context").textContent = status.block_size ? \`\${status.block_size} tokens\` : "-";
        $("matrix-sessions").textContent = fmt(status.sessions_active ?? sessions.count);
        $("status-json").textContent = JSON.stringify(status, null, 2);
        $("hal-json").textContent = JSON.stringify(hal, null, 2);
        $("sessions-json").textContent = JSON.stringify(sessions, null, 2);
        $("evaluation-json").textContent = JSON.stringify(evaluation, null, 2);

        const bars = $("hal-bars");
        bars.textContent = "";
        const hormones = Object.entries(hal.hormones || {}).sort();
        if (hormones.length === 0) {
          const empty = document.createElement("div");
          empty.className = "text-muted";
          empty.textContent = "No HAL state published yet.";
          bars.appendChild(empty);
        } else {
          for (const [name, raw] of hormones) {
            const value = Math.max(0, Math.min(1, Number(raw || 0)));
            const row = document.createElement("div");
            row.className = "bar-row";
            const top = document.createElement("div");
            top.className = "bar-top";
            const s1 = document.createElement("span");
            s1.textContent = name;
            const s2 = document.createElement("span");
            s2.className = "tabular";
            s2.textContent = value.toFixed(3);
            top.appendChild(s1);
            top.appendChild(s2);
            const track = document.createElement("div");
            track.className = "bar";
            const fill = document.createElement("div");
            fill.className = "bar-fill";
            fill.style.width = \`\${value * 100}%\`;
            track.appendChild(fill);
            row.appendChild(top);
            row.appendChild(track);
            bars.appendChild(row);
          }
        }
      } catch (err) {
        $("runtime-line").textContent = String(err);
      }
    }

    function addMessage(role, text) {
      const div = document.createElement("div");
      div.className = \`msg \${role}\`;
      div.textContent = text;
      $("messages").appendChild(div);
      $("messages").scrollTop = $("messages").scrollHeight;
    }

    function renderReview() {
      const item = reviewQueue[reviewIndex];
      $("review-section").classList.toggle("hidden", !item);
      if (!item) return;
      $("review-status").textContent = \`\${reviewIndex + 1} / \${reviewQueue.length}\`;
      $("review-prompt").textContent = item.prompt;
      $("review-response").textContent = item.response;
    }

    async function openReviewQueue() {
      try {
        const payload = await getJson("/evaluations/private-review-queue");
        reviewQueue = payload.queue || [];
        reviewVotes = {};
        reviewIndex = 0;
        renderReview();
      } catch (error) {
        $("evaluation-json").textContent = \`Review queue unavailable: \${error}\`;
      }
    }

    async function recordReview(coherent) {
      const item = reviewQueue[reviewIndex];
      if (!item) return;
      reviewVotes[item.review_id] = coherent;
      reviewIndex += 1;
      if (reviewIndex < reviewQueue.length) {
        renderReview();
        return;
      }
      const reviews = Object.entries(reviewVotes).map(([review_id, value]) => ({ review_id, coherent: value }));
      const response = await fetch("/evaluations/private-review", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ reviews }),
      });
      const payload = await response.json();
      if (!response.ok) throw new Error(JSON.stringify(payload));
      $("review-section").classList.add("hidden");
      $("evaluation-json").textContent = JSON.stringify(payload, null, 2);
      await getJson("/diagnostics/release-evidence");
      await refreshRuntime();
    }

    $("chat-form").addEventListener("submit", async (event) => {
      event.preventDefault();
      const message = $("prompt").value.trim();
      if (!message) return;
      $("prompt").value = "";
      addMessage("user", message);
      $("chat-status").textContent = "thinking";
      $("send").disabled = true;
      try {
        const res = await fetch("/chat", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            session_id: "colab_developer_ui",
            message,
            params: {
              strategy: "greedy",
              mode: $("model-mode").value,
              max_tokens: Number($("response-tokens").value),
              seed: 0,
              use_kv_cache: false,
            },
          }),
        });
        const data = await res.json();
        if (!res.ok) throw new Error(JSON.stringify(data));
        addMessage("assistant", data.response || JSON.stringify(data, null, 2));
        if (data.trace_id) {
          const trace = await getJson(\`/traces/\${data.trace_id}\`);
          $("trace-json").textContent = JSON.stringify(trace, null, 2);
          const trust = await getJson(\`/traces/\${data.trace_id}/trust\`);
          $("trust-json").textContent = JSON.stringify(trust, null, 2);
        }
        $("chat-status").textContent = \`\${data.quality_state || "unknown"} · \${data.generation?.stopped_by || "-"}\`;
        refreshRuntime();
      } catch (err) {
        addMessage("assistant", \`Error: \${err}\`);
        $("chat-status").textContent = "error";
      } finally {
        $("send").disabled = false;
      }
    });

    $("tab-gitpush").addEventListener("click", () => { setTab("gitpush"); refreshGitStatus(); });
    $("tab-dashboard").addEventListener("click", () => setTab("dashboard"));
    $("tab-matrix").addEventListener("click", () => setTab("matrix"));
    $("refresh").addEventListener("click", () => { refreshGitStatus(); refreshRuntime(); });
    $("btn-git-push").addEventListener("click", handleGitPush);
    $("btn-git-verify").addEventListener("click", handleVerifyToken);
    $("btn-github-oauth").addEventListener("click", handleConnectOAuth);
    $("btn-github-logout").addEventListener("click", handleLogoutOAuth);
    $("git-file-search").addEventListener("input", renderManifest);
    $("git-branch-input").addEventListener("input", () => {
      $("btn-git-push").textContent = \`Run git push to \${$("git-branch-input").value.trim() || "anra-hexcore"}\`;
    });
    $("btn-copy-callback").addEventListener("click", async () => {
      const url = $("git-callback-url").textContent || "";
      try {
        await navigator.clipboard.writeText(url);
        $("btn-copy-callback").textContent = "Copied";
        setTimeout(() => { $("btn-copy-callback").textContent = "Copy"; }, 1400);
      } catch {
        $("btn-copy-callback").textContent = "Select & Copy";
      }
    });
    document.querySelectorAll(".seg button").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll(".seg button").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        selectedCategory = btn.getAttribute("data-cat") || "All";
        renderManifest();
      });
    });

    $("run-rollback").addEventListener("click", () => postDiagnostic("/diagnostics/rollback-drill", "run-rollback", "running rollback drill"));
    $("run-recovery").addEventListener("click", () => postDiagnostic("/diagnostics/recovery-gate", "run-recovery", "running 200-prompt gate"));
    $("run-private").addEventListener("click", () => postDiagnostic("/evaluations/private-promotion", "run-private", "running promotion evaluation"));
    $("run-integration").addEventListener("click", () => postDiagnostic("/diagnostics/full-system-integration", "run-integration", "running integration probe"));
    $("open-review").addEventListener("click", openReviewQueue);
    $("review-reject").addEventListener("click", () => recordReview(false));
    $("review-accept").addEventListener("click", () => recordReview(true));

    refreshGitStatus();
    refreshRuntime();
    setInterval(refreshRuntime, 5000);
  </script>
</body>
</html>
`;
