import crypto from "node:crypto";
import { execFile } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { promisify } from "node:util";

const execFileAsync = promisify(execFile);

export const REPO_OWNER = "dhurv0045com-spec";
export const REPO_NAME = "An-Ra-the-new-AGI";
export const REPO_SLUG = `${REPO_OWNER}/${REPO_NAME}`;
export const REPO_HTTPS_URL = `https://github.com/${REPO_SLUG}.git`;
export const DEFAULT_BRANCH = "anra-hexcore";
export const LOCAL_REPO_DIR = "/tmp/anra-hexcore";
export const BUNDLE_FILE_PATH = "/tmp/anra_hexcore_cycle4.bundle";

const SYNC_ENTRIES = [
  "anra_brain.py",
  "anra/core/hexcore_state.py",
  "training/hexcore_muon.py",
  "training/hexcore_curator.py",
  "tests/test_hexcore_integration.py",
  "tests/test_hexcore_cycle4_pure.py",
  "tests/test_hexcore_cycle5_pure.py",
  "tests/test_hexcore_cycle6_pure.py",
  "tests/test_hexcore_c4_priorities_pure.py",
  "tests/test_research_knowledge_registry.py",
  "tests/test_gen_c_v3_pure.py",
  "tests/test_gen_c_v4_pure.py",
  "tests/test_gen_c_v4_pytorch_runtime.py",
  "tests/test_gen_c_v5_pure.py",
  "tests/test_gen_c_v6_foundations_pure.py",
  "tests/test_gen_c_v7_pure.py",
  "tests/test_gen_c_v8_pure.py",
  "tests/test_gen_c_v9_pure.py",
  "research/xfactor_discovery_004",
  "research/xfactor_discovery_005",
  "research/xfactor_discovery_006",
  "research/c4_priorities_and_retention",
  "research/gen_c_v3_breakthroughs",
  "research/gen_c_v4",
  "research/gen_c_v5_neural_bridge",
  "research/gen_c_v6_foundations",
  "research/gen_c_v7_breakthroughs",
  "research/gen_c_v8_decision_voc",
  "research/gen_c_v9_nonmarkovian_semigroup",
  "notebooks",
  "research/neon_hexcore_program/RESEARCH_KNOWLEDGE_REGISTRY.md",
  "research/neon_hexcore_program/RESEARCH_KNOWLEDGE_REGISTRY.json",
] as const;

export interface OAuthSession {
  accessToken: string;
  login: string;
  avatarUrl: string;
  createdAt: number;
}

export interface ManifestFile {
  path: string;
  category: "Production" | "Tests" | "Research";
  added: number;
  deleted: number;
}

export interface PushRecord {
  status: "idle" | "success" | "error";
  timestamp: string;
  branch: string;
  commitSha: string;
  commitUrl: string | null;
  authMode: string;
  message: string;
  remediation: string | null;
  transcript: string;
}

interface PendingOAuthState {
  createdAt: number;
  redirectUri: string;
}

const STATE_TTL_MS = 10 * 60 * 1000;
const SESSION_TTL_MS = 60 * 60 * 1000;

const oauthStates = new Map<string, PendingOAuthState>();
const oauthSessions = new Map<string, OAuthSession>();

let lastPushRecord: PushRecord | null = null;
let pushInFlight = false;

function pruneExpired(): void {
  const now = Date.now();
  for (const [k, v] of oauthStates.entries()) {
    if (now - v.createdAt > STATE_TTL_MS) oauthStates.delete(k);
  }
  for (const [k, v] of oauthSessions.entries()) {
    if (now - v.createdAt > SESSION_TTL_MS) oauthSessions.delete(k);
  }
}

function normalizeSecretValue(raw: string): string {
  return raw.trim().replace(/^["'`]+|["'`]+$/g, "").trim();
}

export function findServerGitHubSecret(): { keyName: string; token: string } | null {
  const candidates = ["githubtoken", "github_token", "gh_token"];
  const envKeys = Object.keys(process.env);
  for (const wanted of candidates) {
    const matched = envKeys.find((k) => k.toLowerCase() === wanted);
    if (matched) {
      const value = normalizeSecretValue(process.env[matched] ?? "");
      if (value.length > 0) {
        return { keyName: matched, token: value };
      }
    }
  }
  return null;
}

export function isOAuthConfigured(): boolean {
  const clientId = (process.env.GITHUB_CLIENT_ID ?? "").trim();
  const clientSecret = (process.env.GITHUB_CLIENT_SECRET ?? "").trim();
  return clientId.length > 0 && clientSecret.length > 0;
}

export function getAppBaseUrl(): string {
  const envUrl = (process.env.APP_URL ?? "").trim().replace(/\/+$/, "");
  if (envUrl.startsWith("https://") || envUrl.startsWith("http://")) {
    return envUrl;
  }
  return "http://localhost:3000";
}

export function getOAuthCallbackUrl(): string {
  return `${getAppBaseUrl()}/auth/callback`;
}

export function createOAuthAuthorizationUrl(): { url: string; redirectUri: string } {
  pruneExpired();
  const clientId = (process.env.GITHUB_CLIENT_ID ?? "").trim();
  if (!clientId) {
    throw new Error("GITHUB_CLIENT_ID is not configured in server environment.");
  }
  const state = crypto.randomBytes(24).toString("hex");
  const redirectUri = getOAuthCallbackUrl();
  oauthStates.set(state, { createdAt: Date.now(), redirectUri });

  const params = new URLSearchParams({
    client_id: clientId,
    redirect_uri: redirectUri,
    scope: "repo",
    state,
  });
  return {
    url: `https://github.com/login/oauth/authorize?${params.toString()}`,
    redirectUri,
  };
}

export async function completeOAuthCallback(
  code: string,
  state: string
): Promise<{ sessionToken: string; login: string; avatarUrl: string }> {
  pruneExpired();
  const pending = oauthStates.get(state);
  if (!pending) {
    throw new Error("Invalid or expired OAuth state parameter.");
  }
  oauthStates.delete(state);

  const clientId = (process.env.GITHUB_CLIENT_ID ?? "").trim();
  const clientSecret = (process.env.GITHUB_CLIENT_SECRET ?? "").trim();
  if (!clientId || !clientSecret) {
    throw new Error("GitHub OAuth credentials are not configured.");
  }

  const tokenRes = await fetch("https://github.com/login/oauth/access_token", {
    method: "POST",
    headers: {
      Accept: "application/json",
      "Content-Type": "application/json",
      "User-Agent": "an-ra-hexcore-console",
    },
    body: JSON.stringify({
      client_id: clientId,
      client_secret: clientSecret,
      code,
      redirect_uri: pending.redirectUri,
    }),
  });

  const tokenData = (await tokenRes.json()) as {
    access_token?: string;
    error?: string;
    error_description?: string;
  };
  if (!tokenRes.ok || !tokenData.access_token) {
    throw new Error(
      tokenData.error_description || tokenData.error || "Failed to exchange OAuth code."
    );
  }

  const userRes = await fetch("https://api.github.com/user", {
    headers: {
      Authorization: `Bearer ${tokenData.access_token}`,
      Accept: "application/vnd.github+json",
      "User-Agent": "an-ra-hexcore-console",
    },
  });
  const userData = (await userRes.json()) as { login?: string; avatar_url?: string };
  const login = userData.login || "github-user";
  const avatarUrl = userData.avatar_url || "";

  const sessionToken = crypto.randomBytes(32).toString("hex");
  oauthSessions.set(sessionToken, {
    accessToken: tokenData.access_token,
    login,
    avatarUrl,
    createdAt: Date.now(),
  });

  return { sessionToken, login, avatarUrl };
}

export function getOAuthSessionFromAuthHeader(authHeader: string | undefined): OAuthSession | null {
  pruneExpired();
  if (!authHeader) return null;
  const trimmed = authHeader.trim();
  if (!trimmed.toLowerCase().startsWith("bearer ")) return null;
  const sessionToken = trimmed.slice(7).trim();
  if (!sessionToken) return null;
  return oauthSessions.get(sessionToken) ?? null;
}

export function revokeOAuthSession(authHeader: string | undefined): void {
  if (!authHeader) return;
  const trimmed = authHeader.trim();
  if (!trimmed.toLowerCase().startsWith("bearer ")) return;
  const sessionToken = trimmed.slice(7).trim();
  if (sessionToken) oauthSessions.delete(sessionToken);
}

export function validateBranchName(branch: string): string {
  const cleaned = branch.trim() || DEFAULT_BRANCH;
  if (
    cleaned.length > 80 ||
    cleaned.startsWith("-") ||
    cleaned.includes("..") ||
    cleaned.endsWith("/") ||
    !/^[a-zA-Z0-9._/-]+$/.test(cleaned)
  ) {
    throw new Error("Invalid branch name.");
  }
  return cleaned;
}

function redactSecret(text: string, token: string): string {
  if (!text || !token) return text;
  const encoded = encodeURIComponent(token);
  const basic = Buffer.from(`x-access-token:${token}`, "utf8").toString("base64");
  const basicAlt = Buffer.from(`${REPO_OWNER}:${token}`, "utf8").toString("base64");
  return text
    .split(token)
    .join("[REDACTED]")
    .split(encoded)
    .join("[REDACTED]")
    .split(basic)
    .join("[REDACTED]")
    .split(basicAlt)
    .join("[REDACTED]");
}

async function runGitWithToken(
  args: string[],
  token: string | null,
  cwd?: string
): Promise<{ stdout: string; stderr: string }> {
  try {
    const env: NodeJS.ProcessEnv = {
      ...process.env,
      GIT_TERMINAL_PROMPT: "0",
      GIT_ASKPASS: "",
    };

    const fullArgs: string[] = [];
    if (token) {
      const basic = Buffer.from(`x-access-token:${token}`, "utf8").toString("base64");
      fullArgs.push(
        "-c",
        "credential.helper=",
        "-c",
        `http.https://github.com/.extraheader=AUTHORIZATION: basic ${basic}`
      );
    }
    fullArgs.push(...args);

    const result = await execFileAsync("git", fullArgs, {
      cwd,
      env,
      timeout: 60_000,
      maxBuffer: 8 * 1024 * 1024,
    });
    return {
      stdout: token ? redactSecret(result.stdout ?? "", token) : (result.stdout ?? ""),
      stderr: token ? redactSecret(result.stderr ?? "", token) : (result.stderr ?? ""),
    };
  } catch (err: unknown) {
    const e = err as { message?: string; stdout?: string; stderr?: string };
    const rawMsg = [e.stderr, e.stdout, e.message].filter(Boolean).join("\n").trim();
    throw new Error(token ? redactSecret(rawMsg, token) : rawMsg);
  }
}

function classifyFile(relPath: string): "Production" | "Tests" | "Research" {
  if (relPath.startsWith("tests/")) return "Tests";
  if (relPath.startsWith("research/") || relPath.startsWith("notebooks/")) return "Research";
  return "Production";
}

function listWorkspaceSyncFiles(workspaceRoot: string): ManifestFile[] {
  const results: ManifestFile[] = [];
  const walk = (absPath: string): void => {
    if (!fs.existsSync(absPath)) return;
    const stat = fs.statSync(absPath);
    if (stat.isDirectory()) {
      for (const entry of fs.readdirSync(absPath)) {
        if (entry === "__pycache__" || entry.endsWith(".pyc")) continue;
        walk(path.join(absPath, entry));
      }
      return;
    }
    const rel = path.relative(workspaceRoot, absPath).split(path.sep).join("/");
    const lines = fs.readFileSync(absPath, "utf8").split("\n").length;
    results.push({
      path: rel,
      category: classifyFile(rel),
      added: lines,
      deleted: 0,
    });
  };
  for (const entry of SYNC_ENTRIES) {
    walk(path.join(workspaceRoot, entry));
  }
  return results.sort((a, b) => a.path.localeCompare(b.path));
}

function copyWorkspaceFilesToRepo(
  workspaceRoot: string,
  repoDir: string,
  entries: readonly string[] = SYNC_ENTRIES
): number {
  let copied = 0;
  const copyRecursive = (src: string, dest: string): void => {
    if (!fs.existsSync(src)) return;
    const stat = fs.statSync(src);
    if (stat.isDirectory()) {
      fs.mkdirSync(dest, { recursive: true });
      for (const entry of fs.readdirSync(src)) {
        if (entry === "__pycache__" || entry.endsWith(".pyc")) continue;
        copyRecursive(path.join(src, entry), path.join(dest, entry));
      }
      return;
    }
    fs.mkdirSync(path.dirname(dest), { recursive: true });
    fs.copyFileSync(src, dest);
    copied += 1;
  };
  for (const entry of entries) {
    copyRecursive(path.join(workspaceRoot, entry), path.join(repoDir, entry));
  }
  return copied;
}

export async function getGitConsoleStatus(
  workspaceRoot: string,
  oauthSession: OAuthSession | null
): Promise<Record<string, unknown>> {
  const serverSecret = findServerGitHubSecret();
  const oauthReady = isOAuthConfigured();
  const hasLocalRepo = fs.existsSync(path.join(LOCAL_REPO_DIR, ".git"));
  const hasBundle = fs.existsSync(BUNDLE_FILE_PATH);
  const bundleSizeBytes = hasBundle ? fs.statSync(BUNDLE_FILE_PATH).size : 0;

  let branch = DEFAULT_BRANCH;
  let headSha = "not_cloned";
  let headShort = "-";
  let commitSubject = "Workspace ready for sync & push";
  let aheadCount = 0;
  let behindCount = 0;
  let files: ManifestFile[] = [];
  let totalAdded = 0;
  let totalDeleted = 0;

  if (hasLocalRepo) {
    try {
      const [branchOut, headOut, subjOut, lrOut, statOut] = await Promise.all([
        runGitWithToken(["-C", LOCAL_REPO_DIR, "rev-parse", "--abbrev-ref", "HEAD"], null),
        runGitWithToken(["-C", LOCAL_REPO_DIR, "rev-parse", "HEAD"], null),
        runGitWithToken(["-C", LOCAL_REPO_DIR, "log", "-1", "--pretty=%s"], null),
        runGitWithToken(
          ["-C", LOCAL_REPO_DIR, "rev-list", "--left-right", "--count", `origin/${DEFAULT_BRANCH}...HEAD`],
          null
        ).catch(() => ({ stdout: "0\t1", stderr: "" })),
        runGitWithToken(
          ["-C", LOCAL_REPO_DIR, "diff", "--numstat", `origin/${DEFAULT_BRANCH}...HEAD`],
          null
        ).catch(() => ({ stdout: "", stderr: "" })),
      ]);

      branch = branchOut.stdout.trim() || DEFAULT_BRANCH;
      headSha = headOut.stdout.trim();
      headShort = headSha.slice(0, 7);
      commitSubject = subjOut.stdout.trim();

      const parts = lrOut.stdout.trim().split(/\s+/);
      behindCount = Number(parts[0] ?? 0) || 0;
      aheadCount = Number(parts[1] ?? 0) || 0;

      const parsed: ManifestFile[] = [];
      for (const line of statOut.stdout.split("\n")) {
        const trimmed = line.trim();
        if (!trimmed) continue;
        const [a, d, rel] = trimmed.split("\t");
        if (!rel) continue;
        const added = Number(a) || 0;
        const deleted = Number(d) || 0;
        totalAdded += added;
        totalDeleted += deleted;
        parsed.push({
          path: rel,
          category: classifyFile(rel),
          added,
          deleted,
        });
      }
      files = parsed.length > 0 ? parsed : listWorkspaceSyncFiles(workspaceRoot);
      if (parsed.length === 0) {
        totalAdded = files.reduce((sum, f) => sum + f.added, 0);
      }
    } catch {
      files = listWorkspaceSyncFiles(workspaceRoot);
      totalAdded = files.reduce((sum, f) => sum + f.added, 0);
    }
  } else {
    files = listWorkspaceSyncFiles(workspaceRoot);
    totalAdded = files.reduce((sum, f) => sum + f.added, 0);
  }

  let activeAuthMode: "oauth" | "server_secret" | "none" = "none";
  if (oauthSession) activeAuthMode = "oauth";
  else if (serverSecret) activeAuthMode = "server_secret";

  return {
    repo: REPO_SLUG,
    remote_url: REPO_HTTPS_URL,
    branch,
    head_sha: headSha,
    head_short: headShort,
    commit_subject: commitSubject,
    ahead_count: aheadCount,
    behind_count: behindCount,
    local_repo_ready: hasLocalRepo,
    push_in_flight: pushInFlight,
    bundle_available: hasBundle,
    bundle_size_bytes: bundleSizeBytes,
    auth: {
      active_mode: activeAuthMode,
      server_secret_configured: Boolean(serverSecret),
      server_secret_key: serverSecret?.keyName ?? null,
      oauth_configured: oauthReady,
      oauth_connected: Boolean(oauthSession),
      oauth_login: oauthSession?.login ?? null,
      callback_url: getOAuthCallbackUrl(),
    },
    stats: {
      file_count: files.length,
      added: totalAdded,
      deleted: totalDeleted,
    },
    files,
    last_push: lastPushRecord,
  };
}

export async function verifyGitHubAccess(
  oauthSession: OAuthSession | null
): Promise<Record<string, unknown>> {
  const serverSecret = findServerGitHubSecret();
  const token = oauthSession?.accessToken ?? serverSecret?.token ?? null;
  const authMode = oauthSession
    ? `oauth (${oauthSession.login})`
    : serverSecret
      ? `secret (${serverSecret.keyName})`
      : "none";

  if (!token) {
    return {
      ok: false,
      auth_mode: authMode,
      authenticated: false,
      can_push: false,
      message: "No GitHub secret or OAuth session found on the server.",
      remediation:
        "Save a fine-grained PAT with Contents: Read and write as 'githubtoken' in AI Studio Settings -> Secrets, then restart or refresh.",
    };
  }

  const tokenKind = token.startsWith("github_pat_")
    ? "fine-grained PAT (github_pat_...)"
    : token.startsWith("ghp_")
      ? "classic PAT (ghp_...)"
      : token.startsWith("gho_")
        ? "OAuth token (gho_...)"
        : "unrecognized token format";

  const userRes = await fetch("https://api.github.com/user", {
    headers: {
      Authorization: `Bearer ${token}`,
      Accept: "application/vnd.github+json",
      "User-Agent": "an-ra-hexcore-console",
    },
  });
  if (!userRes.ok) {
    return {
      ok: false,
      auth_mode: authMode,
      token_format: tokenKind,
      token_length: token.length,
      authenticated: false,
      can_push: false,
      message: `GitHub rejected credentials (HTTP ${userRes.status}) for ${tokenKind} (length ${token.length}).`,
      remediation:
        "The value stored in 'githubtoken' in AI Studio Settings -> Secrets is invalid, expired, revoked, or malformed. Generate a fresh fine-grained PAT on GitHub with Contents: Read and write for An-Ra-the-new-AGI, update 'githubtoken' in Settings -> Secrets, and click Verify Token Access again.",
    };
  }
  const user = (await userRes.json()) as { login?: string };

  const branchRes = await fetch(
    `https://api.github.com/repos/${REPO_SLUG}/branches/${encodeURIComponent(DEFAULT_BRANCH)}`,
    {
      headers: {
        Authorization: `Bearer ${token}`,
        Accept: "application/vnd.github+json",
        "User-Agent": "an-ra-hexcore-console",
      },
    }
  );
  const branchOk = branchRes.ok;
  const branchData = branchOk
    ? ((await branchRes.json()) as { protected?: boolean; commit?: { sha?: string } })
    : null;

  // Test ls-remote against the real git remote using the ephemeral token
  let lsRemoteOk = false;
  let lsRemoteMsg = "";
  try {
    const out = await runGitWithToken(["ls-remote", "--heads", REPO_HTTPS_URL, DEFAULT_BRANCH], token);
    lsRemoteOk = out.stdout.includes(DEFAULT_BRANCH);
    lsRemoteMsg = out.stdout.trim();
  } catch (err) {
    lsRemoteMsg = err instanceof Error ? err.message : String(err);
  }

  return {
    ok: branchOk && lsRemoteOk,
    auth_mode: authMode,
    authenticated: true,
    login: user.login ?? "unknown",
    branch_protected: Boolean(branchData?.protected),
    remote_head: branchData?.commit?.sha?.slice(0, 7) ?? null,
    ls_remote_ok: lsRemoteOk,
    details: lsRemoteMsg,
  };
}

export async function executeGitPush(params: {
  workspaceRoot: string;
  branch?: string;
  commitMessage?: string;
  syncWorkspace?: boolean;
  syncPaths?: string[];
  oauthSession: OAuthSession | null;
}): Promise<PushRecord> {
  if (pushInFlight) {
    throw new Error("A git push is already running. Wait for it to finish.");
  }

  const branch = validateBranchName(params.branch ?? DEFAULT_BRANCH);
  const allowedEntries = new Set<string>(SYNC_ENTRIES);
  const targetSyncEntries: readonly string[] =
    params.syncPaths && params.syncPaths.length > 0
      ? params.syncPaths.filter((p) => allowedEntries.has(p))
      : SYNC_ENTRIES;
  if (params.syncPaths && params.syncPaths.length > 0 && targetSyncEntries.length === 0) {
    throw new Error("None of the requested syncPaths are in the allowed workspace sync manifest.");
  }
  const repoDir =
    branch === DEFAULT_BRANCH
      ? LOCAL_REPO_DIR
      : `/tmp/anra-git-${branch.replace(/[^a-zA-Z0-9._-]/g, "_")}`;

  const serverSecret = findServerGitHubSecret();
  const token = params.oauthSession?.accessToken ?? serverSecret?.token ?? null;
  const authMode = params.oauthSession
    ? `GitHub OAuth (${params.oauthSession.login})`
    : serverSecret
      ? `Server Secret (${serverSecret.keyName})`
      : "none";

  if (!token) {
    const rec: PushRecord = {
      status: "error",
      timestamp: new Date().toISOString(),
      branch,
      commitSha: "",
      commitUrl: null,
      authMode,
      message: "No GitHub credentials configured on the server.",
      remediation:
        "Add a fine-grained PAT (Repository access: Only select repositories -> An-Ra-the-new-AGI; Contents: Read and write) as 'githubtoken' in AI Studio Settings -> Secrets, or configure GitHub OAuth.",
      transcript: "",
    };
    lastPushRecord = rec;
    return rec;
  }

  pushInFlight = true;
  const logLines: string[] = [];

  try {
    // 0. Pre-validate credentials against GitHub API so invalid/revoked tokens give an exact message
    const userRes = await fetch("https://api.github.com/user", {
      headers: {
        Authorization: `Bearer ${token}`,
        Accept: "application/vnd.github+json",
        "User-Agent": "an-ra-hexcore-console",
      },
    });
    if (!userRes.ok) {
      const tokenKind = token.startsWith("github_pat_")
        ? "fine-grained PAT"
        : token.startsWith("ghp_")
          ? "classic PAT"
          : token.startsWith("gho_")
            ? "OAuth token"
            : "non-PAT string";
      const rec: PushRecord = {
        status: "error",
        timestamp: new Date().toISOString(),
        branch,
        commitSha: "",
        commitUrl: null,
        authMode,
        message: `GitHub rejected the token in ${authMode} (HTTP ${userRes.status} — invalid, expired, or revoked ${tokenKind}, length ${token.length}).`,
        remediation:
          "Open AI Studio Settings -> Secrets, replace 'githubtoken' with a fresh active fine-grained PAT (Only select repositories -> An-Ra-the-new-AGI; Contents: Read and write), save, and click Run git push again.",
        transcript: `Pre-flight auth check failed: GET https://api.github.com/user -> HTTP ${userRes.status} (${tokenKind}, length ${token.length}).`,
      };
      lastPushRecord = rec;
      return rec;
    }
    const ghUser = (await userRes.json()) as { login?: string };
    logLines.push(`Authenticated to GitHub as @${ghUser.login || "unknown"} via ${authMode}.`);

    // 1. Ensure fresh shallow clone for target branch
    if (!fs.existsSync(path.join(repoDir, ".git"))) {
      logLines.push(`Cloning ${REPO_SLUG} (${branch}) into ${repoDir}...`);
      const cloneOut = await runGitWithToken(
        ["clone", "--branch", branch, "--single-branch", "--depth", "1", REPO_HTTPS_URL, repoDir],
        token
      );
      if (cloneOut.stdout.trim()) logLines.push(cloneOut.stdout.trim());
      if (cloneOut.stderr.trim()) logLines.push(cloneOut.stderr.trim());
    } else {
      await runGitWithToken(["-C", repoDir, "fetch", "origin", branch], token);
      await runGitWithToken(["-C", repoDir, "reset", "--hard", `origin/${branch}`], null);
    }

    // 2. Sync workspace files into repoDir if requested
    if (params.syncWorkspace !== false) {
      const copied = copyWorkspaceFilesToRepo(params.workspaceRoot, repoDir, targetSyncEntries);
      logLines.push(`Synced ${copied} workspace files into ${repoDir}.`);

      const porcelain = await runGitWithToken(
        ["-C", repoDir, "status", "--porcelain"],
        null
      );
      if (porcelain.stdout.trim().length > 0) {
        const msg = (
          params.commitMessage?.trim() ||
          "Update permanent AN-RA / HEXCORE Research Knowledge Registry"
        ).slice(0, 200);

        await runGitWithToken(["-C", repoDir, "add", "-A"], null);
        await runGitWithToken(
          [
            "-C",
            repoDir,
            "-c",
            "user.name=AN-RA Research",
            "-c",
            "user.email=hamming89error@gmail.com",
            "commit",
            "-m",
            msg,
          ],
          null
        );
        logLines.push(`Created commit: ${msg}`);
      } else {
        logLines.push("Working tree matches remote branch state; no new commit needed.");
      }
    }

    // 3. Push cleanly using ephemeral GIT_ASKPASS
    logLines.push(`Running: git push origin ${branch}`);
    const pushOut = await runGitWithToken(
      ["-C", repoDir, "push", "origin", branch],
      token
    );
    if (pushOut.stdout.trim()) logLines.push(pushOut.stdout.trim());
    if (pushOut.stderr.trim()) logLines.push(pushOut.stderr.trim());

    const headOut = await runGitWithToken(["-C", repoDir, "rev-parse", "HEAD"], null);
    const commitSha = headOut.stdout.trim();

    const rec: PushRecord = {
      status: "success",
      timestamp: new Date().toISOString(),
      branch,
      commitSha,
      commitUrl: `https://github.com/${REPO_SLUG}/commit/${commitSha}`,
      authMode,
      message: `Pushed ${commitSha.slice(0, 7)} to ${REPO_SLUG} (${branch}).`,
      remediation: null,
      transcript: logLines.join("\n"),
    };
    lastPushRecord = rec;
    return rec;
  } catch (err: unknown) {
    const raw = err instanceof Error ? err.message : String(err);
    const safeMsg = redactSecret(raw, token);
    logLines.push(safeMsg);

    const is403 = safeMsg.includes("403") || safeMsg.toLowerCase().includes("permission") && safeMsg.toLowerCase().includes("denied");
    const remediation = is403
      ? "GitHub returned 403 Permission denied. Update your fine-grained PAT in GitHub: set Repository access to 'Only select repositories -> dhurv0045com-spec/An-Ra-the-new-AGI' (not Public Repositories read-only) and set Repository permissions -> Contents to 'Read and write', then save that updated token as 'githubtoken' in AI Studio Settings -> Secrets."
      : "Check the transcript below and retry once resolved.";

    const rec: PushRecord = {
      status: "error",
      timestamp: new Date().toISOString(),
      branch,
      commitSha: "",
      commitUrl: null,
      authMode,
      message: is403 ? "Push rejected by GitHub (403 Permission denied)." : "Git push failed.",
      remediation,
      transcript: logLines.join("\n"),
    };
    lastPushRecord = rec;
    return rec;
  } finally {
    pushInFlight = false;
  }
}
