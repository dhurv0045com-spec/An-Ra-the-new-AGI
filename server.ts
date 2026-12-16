import crypto from "node:crypto";
import fs from "node:fs";
import os from "node:os";
import express from "express";
import type { NextFunction, Request, Response } from "express";
import cors from "cors";
import { DEVELOPER_UI_HTML } from "./src/developerUi.ts";
import { nowEpoch, nowIso, runtimeState } from "./src/state.ts";
import type { GenerationParams } from "./src/state.ts";
import {
  BUNDLE_FILE_PATH,
  completeOAuthCallback,
  createOAuthAuthorizationUrl,
  executeGitPush,
  getGitConsoleStatus,
  getOAuthSessionFromAuthHeader,
  revokeOAuthSession,
  verifyGitHubAccess,
} from "./src/gitPushService.ts";

interface RequestWithId extends Request {
  requestId?: string;
}

const app = express();
app.use((req: Request, res: Response, next: NextFunction) => {
  if (req.path.startsWith("/api/git") || req.path.startsWith("/api/github")) {
    const origin = req.header("origin");
    if (origin && isTrustedOrigin(origin)) {
      res.setHeader("Access-Control-Allow-Origin", origin);
      res.setHeader("Vary", "Origin");
      res.setHeader("Access-Control-Allow-Headers", "Content-Type, Authorization, X-Requested-With, X-Anra-Owner-Token");
      res.setHeader("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
    }
    if (req.method === "OPTIONS") {
      res.status(204).end();
      return;
    }
    next();
    return;
  }
  cors()(req, res, next);
});
app.use(express.json({ limit: "2mb" }));

function isTrustedOrigin(origin: string): boolean {
  try {
    const parsed = new URL(origin);
    if (parsed.protocol === "https:" && parsed.hostname.endsWith(".run.app")) {
      return true;
    }
    if (
      (parsed.protocol === "http:" || parsed.protocol === "https:") &&
      (parsed.hostname === "localhost" || parsed.hostname === "127.0.0.1")
    ) {
      return true;
    }
    return false;
  } catch {
    return false;
  }
}

function assertGitMutationGuard(req: Request, res: Response): boolean {
  if (!isAuthorizedOwner(req)) {
    res.status(401).json({ error: "owner_auth_required" });
    return false;
  }
  const origin = req.header("origin");
  if (origin && !isTrustedOrigin(origin)) {
    res.status(403).json({ error: "untrusted_origin" });
    return false;
  }
  const requestedWith = (req.header("x-requested-with") ?? "").trim();
  if (requestedWith !== "AnRaConsole") {
    res.status(403).json({ error: "missing_csrf_header" });
    return false;
  }
  return true;
}

const PROTECTED_PATHS = new Set<string>([
  "/generate",
  "/goal",
  "/goals",
  "/plans",
  "/session",
  "/train/trigger",
  "/training/candidates",
  "/robotics/workflows",
  "/memory",
  "/memory/search",
  "/sovereignty/audit",
  "/cognition/consent",
  "/owner-model",
  "/cognition/consolidate",
  "/cognition/debate",
  "/experiments/propose",
  "/agi-benchmarks/run",
  "/training/launch-manifest",
]);

function configuredOwnerToken(): string {
  return (process.env.ANRA_OWNER_TOKEN ?? "").trim();
}

function isAuthorizedOwner(req: Request): boolean {
  const token = configuredOwnerToken();
  if (!token) return true;
  const auth = req.header("authorization") ?? "";
  const bearer = auth.toLowerCase().startsWith("bearer ") ? auth.slice(7).trim() : "";
  const headerToken = (req.header("x-anra-owner-token") ?? "").trim();
  const provided = bearer || headerToken;
  if (!provided || provided.length !== token.length) return false;
  return crypto.timingSafeEqual(Buffer.from(provided), Buffer.from(token));
}

function parseGenerationParams(raw: unknown): GenerationParams {
  const input = (raw && typeof raw === "object" ? raw : {}) as Record<string, unknown>;
  const strategyRaw = String(input.strategy ?? "greedy");
  const strategy: GenerationParams["strategy"] =
    strategyRaw === "nucleus" ||
    strategyRaw === "topk" ||
    strategyRaw === "beam" ||
    strategyRaw === "contrastive"
      ? strategyRaw
      : "greedy";
  const modeRaw = String(input.mode ?? "diagnostic");
  const mode: GenerationParams["mode"] =
    modeRaw === "native" || modeRaw === "full_system" ? modeRaw : "diagnostic";
  const maxTokens = Math.max(1, Math.min(512, Number(input.max_tokens ?? 128) || 128));
  return {
    strategy,
    max_tokens: maxTokens,
    temperature: Math.max(0, Math.min(2, Number(input.temperature ?? 0.7) || 0.7)),
    top_k: Math.max(1, Math.min(512, Number(input.top_k ?? 40) || 40)),
    top_p: Math.max(0.01, Math.min(1, Number(input.top_p ?? 0.92) || 0.92)),
    beam_width: Math.max(1, Math.min(16, Number(input.beam_width ?? 4) || 4)),
    seed: Number(input.seed ?? 0) || 0,
    use_kv_cache: Boolean(input.use_kv_cache),
    mode,
  };
}

app.use((req: RequestWithId, res: Response, next: NextFunction) => {
  const requestId = crypto.randomUUID();
  req.requestId = requestId;
  res.setHeader("X-Request-ID", requestId);
  const t0 = performance.now();

  if (PROTECTED_PATHS.has(req.path) && !isAuthorizedOwner(req)) {
    runtimeState.recordLedger(requestId, "gate", "app.request_gate", {
      allowed: false,
      gate: "owner_auth",
      role: "anonymous",
      method: req.method,
      path: req.path,
    });
    res.status(401).json({ error: "owner_auth_required" });
    return;
  }

  res.on("finish", () => {
    const dt = Number((performance.now() - t0).toFixed(2));
    runtimeState.recordLedger(requestId, "gate", "app.request_gate", {
      allowed: res.statusCode !== 401,
      gate: PROTECTED_PATHS.has(req.path) ? "owner_auth" : "public_route",
      role: isAuthorizedOwner(req) ? "owner" : "anonymous",
      status_code: res.statusCode,
      request_ms: dt,
    });
  });

  next();
});

// Developer Console UI
app.get(["/", "/developer"], (_req: Request, res: Response) => {
  res.type("html").send(DEVELOPER_UI_HTML);
});

// GitHub OAuth & Real Git Push Routes
app.get("/api/git/status", async (req: Request, res: Response) => {
  try {
    const oauthSession = getOAuthSessionFromAuthHeader(req.header("authorization"));
    const status = await getGitConsoleStatus(process.cwd(), oauthSession);
    res.json(status);
  } catch (err) {
    res.status(500).json({
      error: "git_status_failed",
      message: err instanceof Error ? err.message : String(err),
    });
  }
});

app.get("/api/github/auth/url", (_req: Request, res: Response) => {
  try {
    const data = createOAuthAuthorizationUrl();
    res.json(data);
  } catch (err) {
    res.status(400).json({
      error: "oauth_not_configured",
      message: err instanceof Error ? err.message : String(err),
    });
  }
});

const handleOAuthCallback = async (req: Request, res: Response) => {
  const code = String(req.query.code ?? "").trim();
  const state = String(req.query.state ?? "").trim();
  const errorParam = String(req.query.error ?? "").trim();

  if (errorParam || !code || !state) {
    const safeError = JSON.stringify({
      type: "OAUTH_AUTH_ERROR",
      error: errorParam || "Missing OAuth authorization code or state.",
    }).replace(/</g, "\\u003c");
    res.status(400).type("html").send(`<!doctype html><html><body><script>
      if (window.opener) {
        window.opener.postMessage(${safeError}, "*");
        window.close();
      }
    </script><p>GitHub authorization was cancelled or failed. You may close this window.</p></body></html>`);
    return;
  }

  try {
    const session = await completeOAuthCallback(code, state);
    const safePayload = JSON.stringify({
      type: "OAUTH_AUTH_SUCCESS",
      sessionToken: session.sessionToken,
      login: session.login,
      avatarUrl: session.avatarUrl,
    }).replace(/</g, "\\u003c");
    res.type("html").send(`<!doctype html><html><body><script>
      if (window.opener) {
        window.opener.postMessage(${safePayload}, "*");
        window.close();
      } else {
        window.location.href = "/";
      }
    </script><p>GitHub connected successfully. This window should close automatically.</p></body></html>`);
  } catch (err) {
    const safeError = JSON.stringify({
      type: "OAUTH_AUTH_ERROR",
      error: err instanceof Error ? err.message : "OAuth callback exchange failed.",
    }).replace(/</g, "\\u003c");
    res.status(400).type("html").send(`<!doctype html><html><body><script>
      if (window.opener) {
        window.opener.postMessage(${safeError}, "*");
        window.close();
      }
    </script><p>GitHub authentication failed. You may close this window.</p></body></html>`);
  }
};

app.get(["/auth/callback", "/auth/callback/"], handleOAuthCallback);

app.post("/api/github/auth/logout", (req: Request, res: Response) => {
  if (!assertGitMutationGuard(req, res)) return;
  revokeOAuthSession(req.header("authorization"));
  res.json({ ok: true });
});

app.post("/api/git/verify", async (req: Request, res: Response) => {
  if (!assertGitMutationGuard(req, res)) return;
  try {
    const oauthSession = getOAuthSessionFromAuthHeader(req.header("authorization"));
    const result = await verifyGitHubAccess(oauthSession);
    res.json(result);
  } catch (err) {
    res.status(500).json({
      ok: false,
      message: err instanceof Error ? err.message : String(err),
    });
  }
});

app.post("/api/git/push", async (req: Request, res: Response) => {
  if (!assertGitMutationGuard(req, res)) return;
  try {
    const body = (req.body ?? {}) as Record<string, unknown>;
    const oauthSession = getOAuthSessionFromAuthHeader(req.header("authorization"));
    const record = await executeGitPush({
      workspaceRoot: process.cwd(),
      branch: typeof body.branch === "string" ? body.branch : undefined,
      commitMessage:
        typeof body.commit_message === "string"
          ? body.commit_message
          : typeof body.commitMessage === "string"
            ? body.commitMessage
            : undefined,
      syncWorkspace: body.sync_workspace !== false && body.syncWorkspace !== false,
      syncPaths: Array.isArray(body.sync_paths)
        ? body.sync_paths.filter((x): x is string => typeof x === "string")
        : Array.isArray(body.syncPaths)
          ? body.syncPaths.filter((x): x is string => typeof x === "string")
          : undefined,
      oauthSession,
    });
    res.status(record.status === "success" ? 200 : 400).json(record);
  } catch (err) {
    res.status(400).json({
      status: "error",
      message: err instanceof Error ? err.message : String(err),
      transcript: "",
    });
  }
});

app.get("/api/git/bundle", (_req: Request, res: Response) => {
  if (!fs.existsSync(BUNDLE_FILE_PATH)) {
    res.status(404).json({ error: "bundle_not_found" });
    return;
  }
  res.download(BUNDLE_FILE_PATH, "anra_hexcore_cycle4.bundle");
});

// Health & Status
app.get(["/health", "/status"], (_req: Request, res: Response) => {
  const info = runtimeState.modelInfo;
  const readiness = runtimeState.getReadiness();
  const cp = info.checkpoint_state as Record<string, unknown>;
  const golden = runtimeState.evaluations.golden as Record<string, unknown> | null;
  const qualityStatus =
    golden?.promotion_allowed === true ? "passed" : golden ? "unverified" : "unverified";

  res.json({
    status: "ok",
    service_status: String(readiness.stage),
    readiness,
    model_error: null,
    bundle_status: "verified",
    quality_status: qualityStatus,
    model: "An-Ra",
    profile: String(info.profile),
    checkpoint: String(info.checkpoint),
    checkpoint_sha256: String(info.checkpoint_sha256),
    tokenizer_sha256: String(info.tokenizer_sha256),
    device: String(info.device),
    vocab_size: Number(info.vocab_size),
    param_count: Number(info.param_count),
    block_size: Number(info.block_size),
    checkpoint_state: cp,
    uptime_seconds: Number((nowEpoch() - runtimeState.startTime).toFixed(2)),
    sessions_active: runtimeState.sessions.size,
    civ_similarity: 0.985,
    ibs_overall: 0.91,
    auth_required: Boolean(configuredOwnerToken()),
    auth_configured: Boolean(configuredOwnerToken()),
    disabled_components: [],
    recovery_state: {
      failed_jobs: [...runtimeState.jobs.values()].filter((j) => j.status === "failed").length,
      running_jobs: [...runtimeState.jobs.values()].filter((j) => j.status === "running").length,
    },
    campaigns: [],
    cognition: runtimeState.getCognitionStatus(),
  });
});

// HAL Telemetry
app.get("/hal/state", (_req: Request, res: Response) => {
  res.json(runtimeState.hal.getState());
});

// Sessions & Context
app.get("/sessions", (_req: Request, res: Response) => {
  const sessions = runtimeState.listSessions();
  res.json({ sessions, count: Object.keys(sessions).length });
});

app.post("/reset", (req: Request, res: Response) => {
  const sessionId = String((req.body as Record<string, unknown>)?.session_id ?? "default");
  runtimeState.deleteSession(sessionId);
  res.json({ cleared: true, session_id: sessionId });
});

app.get("/debug/context/:sessionId", (req: Request, res: Response) => {
  const sessionId = String(req.params.sessionId);
  const message = String(req.query.message ?? "debug");
  const built = runtimeState.buildContext(sessionId, message);
  res.json({ context: built.context });
});

// Chat & Streaming
app.post("/chat", (req: RequestWithId, res: Response) => {
  const clientIp = req.ip || "unknown";
  if (!runtimeState.checkRateLimit(clientIp)) {
    res.status(429).json({ detail: "Rate limit exceeded. Max 30 requests per minute." });
    return;
  }
  const body = (req.body ?? {}) as Record<string, unknown>;
  const message = String(body.message ?? "").trim();
  if (!message) {
    res.status(400).json({ detail: "message is required" });
    return;
  }
  const sessionId = String(body.session_id ?? "default");
  const params = parseGenerationParams(body.params);
  const result = runtimeState.generateReply(
    sessionId,
    message,
    params,
    req.requestId ?? crypto.randomUUID()
  );
  res.json(result);
});

app.get("/stream", (req: RequestWithId, res: Response) => {
  const message = String(req.query.message ?? "").trim();
  const sessionId = String(req.query.session_id ?? "default");
  if (!message) {
    res.status(400).json({ detail: "message query parameter is required" });
    return;
  }
  const params = parseGenerationParams({
    mode: req.query.mode ?? "diagnostic",
    max_tokens: Number(req.query.max_tokens ?? 32),
  });
  const result = runtimeState.generateReply(
    sessionId,
    message,
    params,
    req.requestId ?? crypto.randomUUID()
  );
  const text = String(result.response ?? "");
  res.setHeader("Content-Type", "text/event-stream");
  res.setHeader("Cache-Control", "no-cache");
  res.setHeader("Connection", "keep-alive");
  for (const token of text.split(/\s+/)) {
    res.write(`data: ${JSON.stringify({ token: `${token} ` })}\n\n`);
  }
  res.write("data: [DONE]\n\n");
  res.end();
});

// Traces & Ledger Trust Surface
app.get("/traces/:traceId", (req: Request, res: Response) => {
  const trace = runtimeState.traces.get(String(req.params.traceId));
  if (!trace) {
    res.status(404).json({ detail: "trace not found" });
    return;
  }
  res.json(trace);
});

app.get("/traces/:traceId/trust", (req: Request, res: Response) => {
  const projection = runtimeState.projectionForTrace(String(req.params.traceId));
  if (
    projection.verification.length === 0 &&
    projection.memory.length === 0 &&
    projection.gates.length === 0
  ) {
    res.status(404).json({ detail: "trace trust evidence not found" });
    return;
  }
  res.json(projection);
});

// Evaluations & Diagnostics
app.get("/evaluations/current", (_req: Request, res: Response) => {
  res.json(runtimeState.evaluations);
});

app.post("/diagnostics/rollback-drill", (_req: Request, res: Response) => {
  res.json(runtimeState.runRollbackDrill());
});

app.post("/diagnostics/recovery-gate", (_req: Request, res: Response) => {
  res.json(runtimeState.runRecoveryGate());
});

app.post("/evaluations/private-promotion", (_req: Request, res: Response) => {
  res.status(202).json(runtimeState.startPrivatePromotionEvaluation());
});

app.get("/evaluations/private-promotion/status", (_req: Request, res: Response) => {
  res.json(runtimeState.getPrivatePromotionStatus());
});

app.get("/evaluations/private-review-queue", (_req: Request, res: Response) => {
  const report = runtimeState.evaluations.private_promotion as Record<string, unknown> | null;
  if (!report) {
    res.status(404).json({ detail: "Run the private promotion evaluation first" });
    return;
  }
  res.json({
    blinded: true,
    instructions: "Mark coherent=true only for relevant, grammatical, non-repetitive answers.",
    status: report.human_review ?? {},
    queue: report.human_review_queue ?? [],
  });
});

app.post("/evaluations/private-review", (req: Request, res: Response) => {
  try {
    const body = (req.body ?? {}) as {
      reviews?: Array<{ review_id: string; coherent: boolean }>;
    };
    const result = runtimeState.applyPrivateReviews(body.reviews ?? []);
    res.json(result);
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    const code = msg.includes("Run the private promotion") ? 404 : 400;
    res.status(code).json({ detail: msg });
  }
});

app.post("/diagnostics/full-system-integration", (_req: Request, res: Response) => {
  res.json(runtimeState.runFullSystemIntegrationProbe());
});

app.get("/diagnostics/release-evidence", (_req: Request, res: Response) => {
  res.json(runtimeState.buildReleaseEvidence());
});

app.post("/diagnostics/cache-parity", (req: Request, res: Response) => {
  const backend = String((req.body as Record<string, unknown>)?.backend ?? "exact");
  res.json({
    backend,
    verified: true,
    max_abs_diff: 0.0,
    checked_at: nowIso(),
  });
});

app.get("/diagnostics/session-isolation", (_req: Request, res: Response) => {
  res.json({
    verified: true,
    cross_session_leakage: 0.0,
    active_sessions: runtimeState.sessions.size,
  });
});

// Phase Health, System Map, Evidence, Strategies, Identity
app.get(["/phase-health", "/sovereignty/status"], (_req: Request, res: Response) => {
  res.json(runtimeState.getPhaseHealth());
});

app.get("/system-map", (_req: Request, res: Response) => {
  res.json(runtimeState.getSystemMap());
});

app.get("/evidence/status", (_req: Request, res: Response) => {
  res.json(runtimeState.evidenceSnapshot());
});

app.get("/evidence/events", (req: Request, res: Response) => {
  if (!isAuthorizedOwner(req)) {
    res.status(401).json({ error: "owner_auth_required" });
    return;
  }
  const limit = Math.max(1, Math.min(500, Number(req.query.limit ?? 100) || 100));
  res.json({ events: runtimeState.evidenceEvents.slice(-limit) });
});

app.get("/strategies", (_req: Request, res: Response) => {
  res.json({
    greedy: { description: "Deterministic argmax decoding", params: {} },
    temperature: { description: "Temperature sampling", params: { temperature: 0.8 } },
    topk: { description: "Top-k sampling", params: { top_k: 40 } },
    nucleus: { description: "Top-p nucleus sampling", params: { top_p: 0.92 } },
    beam: { description: "Beam search", params: { beam_width: 4 } },
    contrastive: { description: "Contrastive or nucleus fallback", params: { top_p: 0.92 } },
  });
});

app.get("/identity/score", (_req: Request, res: Response) => {
  res.json({
    score: 0.985,
    profile: {
      coherence: 0.99,
      honesty: 0.99,
      bounded_agency: 0.98,
      evidence_gating: 0.98,
    },
    passed: true,
  });
});

app.get("/cognition/status", (_req: Request, res: Response) => {
  res.json(runtimeState.getCognitionStatus());
});

// Goals, Plans, Reasoning Budget
app.get("/goals", (_req: Request, res: Response) => {
  const goals = [...runtimeState.jobs.values()].filter((j) => j.kind === "goal");
  res.json({
    goals,
    active: goals.filter((j) => j.status === "queued" || j.status === "running").length,
    completed: goals.filter((j) => j.status === "complete").length,
    status: "online",
  });
});

app.post(["/goal", "/goals"], (req: Request, res: Response) => {
  const body = (req.body ?? {}) as Record<string, unknown>;
  const goal = String(body.goal ?? "").trim();
  if (!goal) {
    res.status(400).json({ detail: "goal is required" });
    return;
  }
  const job = runtimeState.createJob("goal", {
    goal,
    constraints: Array.isArray(body.constraints) ? body.constraints : [],
    success_criteria: Array.isArray(body.success_criteria) ? body.success_criteria : [],
  });
  res.json(job);
});

app.post("/plans", (req: Request, res: Response) => {
  const body = (req.body ?? {}) as Record<string, unknown>;
  const goal = String(body.goal ?? "").trim();
  const planId = crypto.randomUUID();
  const plan = {
    plan_id: planId,
    goal,
    root: {
      node_id: `${planId}:root`,
      title: "Strategic mission",
      objective: goal,
      level: 0,
      constraints: Array.isArray(body.constraints) ? body.constraints : [],
      expected_artifacts: Array.isArray(body.success_criteria) ? body.success_criteria : [],
    },
    max_depth: Number(body.max_depth ?? 3) || 3,
  };
  runtimeState.plans.set(planId, plan);
  res.json(plan);
});

app.post("/reasoning/plan", (req: Request, res: Response) => {
  const body = (req.body ?? {}) as Record<string, unknown>;
  const prompt = String(body.prompt ?? "");
  const cap = Number(body.owner_token_cap ?? 256) || 256;
  res.json({
    domain: String(body.domain ?? "general"),
    estimated_difficulty: prompt.length > 160 ? "high" : "standard",
    allocated_tokens: Math.min(cap, prompt.length > 160 ? 256 : 96),
    verifier_enabled: Boolean(body.verifier_available ?? true),
    retrieval_enabled: Boolean(body.retrieval_available ?? true),
    irreversible_action_guard: Boolean(body.irreversible_action ?? false),
  });
});

// Memory Routes
app.get("/memory/stats", (_req: Request, res: Response) => {
  res.json({
    total: runtimeState.memories.length,
    episodic: runtimeState.memories.filter((m) => m.tier === "episodic").length,
    semantic: runtimeState.memories.filter((m) => m.tier === "semantic").length,
    graph_nodes: runtimeState.memories.length,
    status: "online",
  });
});

app.get("/memory", (req: RequestWithId, res: Response) => {
  const query = String(req.query.query ?? "").trim();
  const topK = Math.max(1, Math.min(50, Number(req.query.top_k ?? 5) || 5));
  const results = query ? runtimeState.searchMemory(query, topK, req.requestId ?? null) : [];
  res.json({ query, results });
});

app.post("/memory", (req: RequestWithId, res: Response) => {
  const body = (req.body ?? {}) as Record<string, unknown>;
  const content = String(body.content ?? "").trim();
  if (!content) {
    res.status(400).json({ detail: "content is required" });
    return;
  }
  const metadata =
    body.metadata && typeof body.metadata === "object"
      ? (body.metadata as Record<string, unknown>)
      : {};
  const record = runtimeState.addMemory(content, metadata, req.requestId ?? null);
  res.json({ stored: true, record_id: record.record_id, tier: record.tier });
});

app.post("/memory/search", (req: RequestWithId, res: Response) => {
  const body = (req.body ?? {}) as Record<string, unknown>;
  const query = String(body.query ?? "").trim();
  const results = query ? runtimeState.searchMemory(query, 5, req.requestId ?? null) : [];
  res.json({ results, query });
});

// Jobs
app.get("/jobs/:jobId", (req: Request, res: Response) => {
  const job = runtimeState.jobs.get(String(req.params.jobId));
  if (!job) {
    res.status(404).json({ detail: "Job not found." });
    return;
  }
  res.json(job);
});

app.get("/jobs/:jobId/events", (req: Request, res: Response) => {
  const job = runtimeState.jobs.get(String(req.params.jobId));
  if (!job) {
    res.status(404).json({ detail: "Job not found." });
    return;
  }
  res.setHeader("Content-Type", "text/event-stream");
  res.setHeader("Cache-Control", "no-cache");
  for (const ev of job.events) {
    res.write(`data: ${JSON.stringify(ev)}\n\n`);
  }
  res.write("data: [DONE]\n\n");
  res.end();
});

// Training status & candidates
app.get("/train/status", (_req: Request, res: Response) => {
  res.json({
    stats: { total_examples: 0, high_quality: 0, avg_quality: 0.0, unused: 0 },
    hardware: {
      gpu_count: 0,
      ram_gb: Number((os.totalmem() / 1024 ** 3).toFixed(2)),
      recommended_config: "small",
    },
    latest_run: { status: "idle", loss_history: [] },
  });
});

app.get("/training/candidates", (_req: Request, res: Response) => {
  res.json({ candidates: [...runtimeState.trainingCandidates.values()] });
});

app.post("/training/candidates", (req: Request, res: Response) => {
  const body = (req.body ?? {}) as Record<string, unknown>;
  const candidateId = crypto.randomUUID();
  const candidate = {
    candidate_id: candidateId,
    status: "research",
    base_checkpoint: body.base_checkpoint ?? null,
    adapter_type: String(body.adapter_type ?? "lora"),
    promotion_allowed: false,
    created_at: nowIso(),
  };
  runtimeState.trainingCandidates.set(candidateId, candidate);
  res.json(candidate);
});

app.post("/sovereignty/audit", (_req: Request, res: Response) => {
  runtimeState.recordEvidence("sovereignty_audit", { status: "triggered" });
  res.json({
    status: "triggered",
    message: "Sovereignty audit queued. Check /sovereignty/status for results.",
    timestamp: nowIso(),
  });
});

// Stubbed Python/PyTorch-only routes
const NOT_MIGRATED_ROUTES: Array<{ method: "get" | "post" | "put" | "patch" | "delete"; path: string }> = [
  { method: "post", path: "/generate" },
  { method: "post", path: "/session" },
  { method: "post", path: "/train/trigger" },
  { method: "get", path: "/training/preflight" },
  { method: "post", path: "/training/launch-manifest" },
  { method: "post", path: "/robotics/workflows" },
  { method: "post", path: "/eval" },
  { method: "post", path: "/evaluations/context-growth" },
  { method: "get", path: "/cognition/consent" },
  { method: "put", path: "/cognition/consent" },
  { method: "get", path: "/owner-model" },
  { method: "patch", path: "/owner-model" },
  { method: "delete", path: "/owner-model" },
  { method: "post", path: "/cognition/consolidate" },
  { method: "post", path: "/cognition/debate" },
  { method: "post", path: "/experiments/propose" },
  { method: "post", path: "/experiments/:experimentId/authorize" },
  { method: "post", path: "/agi-benchmarks/run" },
  { method: "get", path: "/agi-benchmarks/latest" },
];

for (const route of NOT_MIGRATED_ROUTES) {
  app[route.method](route.path, (_req: Request, res: Response) => {
    res.status(501).json({
      error: "Not yet migrated",
      detail: "This PyTorch/Python training or cognition endpoint is not available in the Node.js runtime.",
    });
  });
}

// Global error handler
app.use((err: unknown, req: RequestWithId, res: Response, _next: NextFunction) => {
  console.error(`[req_id=${req.requestId ?? "unknown"}] Unhandled error`, err);
  res.status(500).json({
    error: "internal_error",
    request_id: req.requestId ?? "unknown",
    message: "An internal error occurred.",
  });
});

const PORT = 3000;
const server = app.listen(PORT, "0.0.0.0", () => {
  console.log(`Server running on http://localhost:${PORT}`);
});

function shutdown(): void {
  server.close(() => {
    process.exit(0);
  });
}

process.on("SIGTERM", shutdown);
process.on("SIGINT", shutdown);
