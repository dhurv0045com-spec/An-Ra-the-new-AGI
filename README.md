# An-Ra

An-Ra Developer Console and Runtime API migrated to Node.js 22 + Express + TypeScript for AI Studio.

## Running

- `npm install`
- `npm run dev` (starts on `http://0.0.0.0:3000`)
- `npm run build` (TypeScript type check)
- `npm run start` (`node server.ts`)

## Endpoints

- `GET /` and `GET /developer` — An-Ra Developer Console UI (Dashboard & Matrix tabs)
- `GET /status`, `GET /health` — Canonical `anra-v4-180m` runtime status & readiness
- `POST /chat`, `GET /stream`, `GET /sessions`, `POST /reset` — In-memory chat sessions, operator commands, and SSE streaming
- `GET /hal/state` — Dynamic Hormonal Analog Layer (HAL) telemetry & ESV state
- `GET /traces/:traceId`, `GET /traces/:traceId/trust` — Generation traces & ledger trust surface
- `GET /evaluations/current`, `POST /diagnostics/rollback-drill`, `POST /diagnostics/recovery-gate`, `POST /evaluations/private-promotion`, `GET /evaluations/private-review-queue`, `POST /evaluations/private-review`, `POST /diagnostics/full-system-integration`, `GET /diagnostics/release-evidence` — Evaluation gates & diagnostics
- `GET /phase-health`, `GET /sovereignty/status`, `GET /system-map`, `GET /evidence/status`, `GET /goals`, `POST /goals`, `GET /memory`, `POST /memory`, `POST /memory/search`

PyTorch GPU training and checkpoint weight endpoints return `501 Not yet migrated` in the Node.js runtime.
