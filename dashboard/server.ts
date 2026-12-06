import { existsSync, readdirSync, readFileSync, rmSync, statSync } from "node:fs";
import os from "node:os";
import path from "node:path";
import type {
  DocEntry,
  GpuStatus,
  JobKind,
  JobRecord,
  JobsSnapshot,
  MetricPoint,
  RunDetail,
  RunMeta,
  RunSummary,
  SampleEntry,
} from "./src/lib/types";

const PORT = Number(process.env.PORT ?? 8080);
const HOST = process.env.HOST ?? "0.0.0.0";
const READ_ONLY = process.env.READ_ONLY === "1" || process.env.READ_ONLY === "true";
const REPO_ROOT = path.resolve(import.meta.dir, "..");
const RUNS_DIR = path.resolve(process.env.RUNS_DIR ?? path.join(REPO_ROOT, "runs"));
const DOCS_DIR = path.join(REPO_ROOT, "docs");
const DIST_DIR = path.join(import.meta.dir, "dist");

const RESERVED_KEYS = new Set(["step", "tokens", "wall_time", "ts"]);

function safeReadJson<T>(filePath: string, fallback: T): T {
  try {
    return JSON.parse(readFileSync(filePath, "utf-8")) as T;
  } catch {
    return fallback;
  }
}

function readJsonl<T>(filePath: string): T[] {
  if (!existsSync(filePath)) return [];
  const raw = readFileSync(filePath, "utf-8");
  const out: T[] = [];
  for (const line of raw.split("\n")) {
    const trimmed = line.trim();
    if (!trimmed) continue;
    try {
      out.push(JSON.parse(trimmed) as T);
    } catch {
      // Ignore partial line while a training loop is flushing
    }
  }
  return out;
}

function listRunDirs(): string[] {
  if (!existsSync(RUNS_DIR)) return [];
  return readdirSync(RUNS_DIR)
    .filter((name) => {
      const full = path.join(RUNS_DIR, name);
      return statSync(full).isDirectory() && existsSync(path.join(full, "run.json"));
    })
    .sort()
    .reverse();
}

function loadRunDetail(id: string): RunDetail | null {
  const safeId = path.basename(id);
  const dir = path.join(RUNS_DIR, safeId);
  const metaPath = path.join(dir, "run.json");
  if (!existsSync(metaPath)) return null;
  const meta = safeReadJson<RunMeta>(metaPath, {
    id: safeId,
    name: safeId,
    type: "pretrain",
    status: "completed",
    tags: [],
    created_at: new Date().toISOString(),
    updated_at: new Date().toISOString(),
  });
  const config = safeReadJson<Record<string, unknown>>(path.join(dir, "config.json"), {});
  const metrics = readJsonl<MetricPoint>(path.join(dir, "metrics.jsonl"));
  const samples = readJsonl<SampleEntry>(path.join(dir, "samples.jsonl"));
  const logPath = path.join(dir, "train.log");
  const logs = existsSync(logPath)
    ? readFileSync(logPath, "utf-8").split("\n").filter(Boolean).slice(-500)
    : [];
  return { meta, config, metrics, samples, logs };
}

function loadRunSummaries(): RunSummary[] {
  const summaries: RunSummary[] = [];
  for (const id of listRunDirs()) {
    const detail = loadRunDetail(id);
    if (!detail) continue;
    const keys = new Set<string>();
    let bestLoss: number | null = null;
    let bestValLoss: number | null = null;
    let bestReward: number | null = null;
    for (const pt of detail.metrics) {
      for (const [k, v] of Object.entries(pt)) {
        if (!RESERVED_KEYS.has(k) && typeof v === "number") keys.add(k);
      }
      if (typeof pt.loss === "number" && (bestLoss === null || pt.loss < bestLoss)) {
        bestLoss = pt.loss;
      }
      if (typeof pt.val_loss === "number" && (bestValLoss === null || pt.val_loss < bestValLoss)) {
        bestValLoss = pt.val_loss;
      }
      if (typeof pt.reward === "number" && (bestReward === null || pt.reward > bestReward)) {
        bestReward = pt.reward;
      }
    }
    summaries.push({
      meta: detail.meta,
      config: detail.config,
      metricKeys: [...keys],
      numPoints: detail.metrics.length,
      numSamples: detail.samples.length,
      latest: detail.metrics.at(-1) ?? null,
      bestLoss,
      bestValLoss,
      bestReward,
    });
  }
  return summaries.sort((a, b) => b.meta.updated_at.localeCompare(a.meta.updated_at));
}

function extractTitle(content: string, fallback: string): string {
  const match = content.match(/^#\s+(.+)$/m);
  return match ? match[1].trim() : fallback;
}

function loadDocs(): DocEntry[] {
  const entries: DocEntry[] = [];
  if (existsSync(DOCS_DIR)) {
    const files = readdirSync(DOCS_DIR)
      .filter((f) => f.endsWith(".md") && !f.startsWith("."))
      .sort((a, b) => {
        const rank = (name: string) =>
          name.startsWith("lesson-") ? 0 : name === "GLOSSARY.md" ? 1 : 2;
        const diff = rank(a) - rank(b);
        return diff !== 0 ? diff : a.localeCompare(b);
      });
    for (const file of files) {
      const full = path.join(DOCS_DIR, file);
      const content = readFileSync(full, "utf-8");
      const st = statSync(full);
      entries.push({
        id: `docs/${file}`,
        title: extractTitle(content, file.replace(/\.md$/, "")),
        path: `docs/${file}`,
        content,
        updatedAt: st.mtime.toISOString(),
      });
    }
  }
  const notesPath = path.join(REPO_ROOT, "NOTES.md");
  if (existsSync(notesPath)) {
    const content = readFileSync(notesPath, "utf-8");
    const st = statSync(notesPath);
    entries.push({
      id: "NOTES.md",
      title: extractTitle(content, "Lab Notebook"),
      path: "NOTES.md",
      content,
      updatedAt: st.mtime.toISOString(),
    });
  }
  return entries;
}

function runsFingerprint(): string {
  if (!existsSync(RUNS_DIR)) return "";
  return listRunDirs()
    .map((id) => {
      const dir = path.join(RUNS_DIR, id);
      const m = existsSync(path.join(dir, "metrics.jsonl"))
        ? statSync(path.join(dir, "metrics.jsonl")).size
        : 0;
      const s = existsSync(path.join(dir, "samples.jsonl"))
        ? statSync(path.join(dir, "samples.jsonl")).size
        : 0;
      const l = existsSync(path.join(dir, "train.log"))
        ? statSync(path.join(dir, "train.log")).size
        : 0;
      const r = statSync(path.join(dir, "run.json")).mtimeMs;
      return `${id}:${m}:${s}:${l}:${Math.floor(r)}`;
    })
    .join("|");
}

function readSystemRam(): { ramUsedGb: number; ramTotalGb: number } {
  try {
    if (os.platform() === "linux" && existsSync("/proc/meminfo")) {
      const text = readFileSync("/proc/meminfo", "utf-8");
      const totalKb = Number(text.match(/^MemTotal:\s+(\d+)/m)?.[1] ?? 0);
      const availKb = Number(text.match(/^MemAvailable:\s+(\d+)/m)?.[1] ?? 0);
      if (totalKb > 0) {
        return {
          ramUsedGb: Math.round(((totalKb - availKb) / 1024 ** 2) * 10) / 10,
          ramTotalGb: Math.round((totalKb / 1024 ** 2) * 10) / 10,
        };
      }
    }
  } catch {
    // Fallback below
  }
  const total = os.totalmem() / 1024 ** 3;
  const used = (os.totalmem() - os.freemem()) / 1024 ** 3;
  return {
    ramUsedGb: Math.round(used * 10) / 10,
    ramTotalGb: Math.round(total * 10) / 10,
  };
}

async function queryGpu(): Promise<GpuStatus> {
  const host = os.hostname();
  const ram = readSystemRam();
  const base: GpuStatus = {
    host,
    platform: `${os.platform()} ${os.arch()}`,
    available: false,
    name: os.platform() === "darwin" ? "Apple Silicon (Local Preview)" : "No NVIDIA GPU detected",
    utilPct: 0,
    memUsedGb: 0,
    memTotalGb: ram.ramTotalGb,
    ramUsedGb: ram.ramUsedGb,
    ramTotalGb: ram.ramTotalGb,
    tempC: 0,
    powerW: 0,
    powerLimitW: 0,
    clockMhz: 0,
    ts: Date.now(),
  };

  try {
    const proc = Bun.spawn(
      [
        "nvidia-smi",
        "--query-gpu=name,driver_version,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw,power.limit,clocks.current.graphics",
        "--format=csv,noheader,nounits",
      ],
      { stdout: "pipe", stderr: "ignore" },
    );
    const text = (await new Response(proc.stdout).text()).trim();
    const code = await proc.exited;
    if (code !== 0 || !text) return base;
    const first = text.split("\n")[0];
    const parts = first.split(",").map((s) => s.trim());
    if (parts.length < 9) return base;
    return {
      host,
      platform: `${os.platform()} ${os.arch()}`,
      available: true,
      name: parts[0],
      driver: parts[1],
      utilPct: Number(parts[2]) || 0,
      memUsedGb: Math.round(((Number(parts[3]) || 0) / 1024) * 100) / 100,
      memTotalGb: Math.round(((Number(parts[4]) || 0) / 1024) * 100) / 100,
      ramUsedGb: ram.ramUsedGb,
      ramTotalGb: ram.ramTotalGb,
      tempC: Number(parts[5]) || 0,
      powerW: Math.round(Number(parts[6]) || 0),
      powerLimitW: Math.round(Number(parts[7]) || 0),
      clockMhz: Number(parts[8]) || 0,
      ts: Date.now(),
    };
  } catch {
    return base;
  }
}

const PRESET_HEADS: Record<string, number> = { tiny: 6, small: 12, medium: 16 };
const ALLOWED_PRESETS = new Set(Object.keys(PRESET_HEADS));
const ALLOWED_OPTIMS = new Set(["adamw", "muon"]);
const ALLOWED_SCHEDULES = new Set(["wsd", "cosine"]);
const ALLOWED_DATASETS = new Set(["fineweb-edu", "tinystories"]);
const RUN_NAME_RE = /^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$/;
const MAX_OUTPUT_LINES = 400;
const MAX_JOB_HISTORY = 12;

interface ManagedJob {
  record: JobRecord;
  proc: Bun.Subprocess<"ignore", "pipe", "pipe"> | null;
  stopped: boolean;
  preRunDirs: Set<string>;
}

const jobHistory: ManagedJob[] = [];
const jobSubscribers = new Set<(snap: JobsSnapshot) => void>();
let jobNotifyTimer: ReturnType<typeof setTimeout> | null = null;

function resolvePython(): string {
  const candidates = [
    process.env.STEPZERO_PYTHON,
    path.join(REPO_ROOT, ".venv", "bin", "python"),
    path.join(REPO_ROOT, ".venv", "Scripts", "python.exe"),
    process.env.VIRTUAL_ENV ? path.join(process.env.VIRTUAL_ENV, "bin", "python") : undefined,
  ];
  for (const c of candidates) {
    if (c && existsSync(c)) return c;
  }
  return os.platform() === "win32" ? "python" : "python3";
}

function getActiveJob(): ManagedJob | null {
  return jobHistory.find((j) => j.record.status === "running") ?? null;
}

function getJobsSnapshot(): JobsSnapshot {
  const active = getActiveJob();
  return {
    readOnly: READ_ONLY,
    activeJobId: active?.record.id ?? null,
    jobs: jobHistory.map((j) => j.record),
  };
}

function notifyJobSubscribers(immediate = false): void {
  const flush = () => {
    jobNotifyTimer = null;
    const snap = getJobsSnapshot();
    for (const fn of jobSubscribers) fn(snap);
  };
  if (immediate) {
    if (jobNotifyTimer) clearTimeout(jobNotifyTimer);
    flush();
    return;
  }
  if (!jobNotifyTimer) {
    jobNotifyTimer = setTimeout(flush, 200);
  }
}

function appendJobLine(job: ManagedJob, line: string): void {
  const cleaned = line.replace(/\r$/, "");
  if (!cleaned) return;
  job.record.output.push(cleaned);
  if (job.record.output.length > MAX_OUTPUT_LINES) {
    job.record.output.splice(0, job.record.output.length - MAX_OUTPUT_LINES);
  }
  if (job.record.kind === "train_m1" && !job.record.runId) {
    detectJobRunId(job);
  }
  notifyJobSubscribers(false);
}

function detectJobRunId(job: ManagedJob): void {
  for (const dir of listRunDirs()) {
    if (!job.preRunDirs.has(dir)) {
      job.record.runId = dir;
      return;
    }
  }
}

async function pumpStream(
  stream: ReadableStream<Uint8Array>,
  job: ManagedJob,
): Promise<void> {
  const reader = stream.getReader();
  const decoder = new TextDecoder();
  let buf = "";
  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true });
      const lines = buf.split("\n");
      buf = lines.pop() ?? "";
      for (const line of lines) appendJobLine(job, line);
    }
    if (buf) appendJobLine(job, buf);
  } catch {
    // Stream closed
  }
}

function buildJobSpec(body: Record<string, unknown>): {
  kind: JobKind;
  argv: string[];
  command: string;
  label: string;
  runName: string | null;
} {
  const kind = body.kind;
  if (kind === "verify_model") {
    const preset = typeof body.preset === "string" ? body.preset : "small";
    if (!ALLOWED_PRESETS.has(preset)) throw new Error(`Invalid preset: ${preset}`);
    const argv = ["scripts/verify_model.py", "--preset", preset];
    return {
      kind,
      argv,
      command: `PYTHONPATH=. python ${argv.join(" ")}`,
      label: `Verify model (${preset})`,
      runName: null,
    };
  }

  if (kind === "bench_gpu") {
    const argv = ["scripts/bench_gpu.py"];
    return {
      kind,
      argv,
      command: `PYTHONPATH=. python ${argv.join(" ")}`,
      label: "Benchmark GPU",
      runName: null,
    };
  }

  if (kind === "bench_kv_cache") {
    const preset = typeof body.preset === "string" ? body.preset : "small";
    if (!ALLOWED_PRESETS.has(preset)) throw new Error(`Invalid preset: ${preset}`);
    const argv = ["scripts/bench_kv_cache.py", "--preset", preset];
    return {
      kind,
      argv,
      command: `PYTHONPATH=. python ${argv.join(" ")}`,
      label: `Benchmark KV cache (${preset})`,
      runName: null,
    };
  }

  if (kind === "train_m1") {
    const preset = typeof body.preset === "string" ? body.preset : "tiny";
    if (!ALLOWED_PRESETS.has(preset)) throw new Error(`Invalid preset: ${preset}`);

    const optim = typeof body.optim === "string" ? body.optim : "adamw";
    if (!ALLOWED_OPTIMS.has(optim)) throw new Error(`Invalid optimizer: ${optim}`);

    const steps = Number(body.steps ?? 100);
    if (!Number.isInteger(steps) || steps < 10 || steps > 5000) {
      throw new Error("Steps must be an integer between 10 and 5000");
    }

    const dataset = typeof body.dataset === "string" ? body.dataset : "fineweb-edu";
    if (!ALLOWED_DATASETS.has(dataset)) throw new Error(`Invalid dataset: ${dataset}`);

    const schedule = typeof body.schedule === "string" ? body.schedule : "wsd";
    if (!ALLOWED_SCHEDULES.has(schedule)) throw new Error(`Invalid schedule: ${schedule}`);

    const rawName = typeof body.name === "string" ? body.name.trim() : "";
    const runName = rawName || `m1-${preset}-${optim}`;
    if (!RUN_NAME_RE.test(runName)) {
      throw new Error("Run name must start with a letter/digit and use only letters, digits, ., _, -");
    }

    const argv = [
      "scripts/train_m1.py",
      "--preset",
      preset,
      "--name",
      runName,
      "--optim",
      optim,
      "--steps",
      String(steps),
    ];

    if (dataset !== "fineweb-edu") argv.push("--dataset", dataset);
    if (schedule !== "wsd") argv.push("--schedule", schedule);

    if (body.lr !== undefined && body.lr !== null && body.lr !== "") {
      const lr = Number(body.lr);
      if (!Number.isFinite(lr) || lr < 1e-6 || lr > 1.0) {
        throw new Error("Learning rate must be between 1e-6 and 1.0");
      }
      argv.push("--lr", String(lr));
    }

    if (body.qk_norm === false) {
      argv.push("--no-qk-norm");
    }

    if (body.n_kv_heads !== undefined && body.n_kv_heads !== null && body.n_kv_heads !== "") {
      const kv = Number(body.n_kv_heads);
      const heads = PRESET_HEADS[preset];
      if (!Number.isInteger(kv) || kv < 1 || kv > heads || heads % kv !== 0) {
        throw new Error(`n_kv_heads must evenly divide ${heads} for preset ${preset}`);
      }
      argv.push("--n-kv-heads", String(kv));
    }

    return {
      kind,
      argv,
      command: `PYTHONPATH=. python ${argv.join(" ")}`,
      label: `Train ${runName}`,
      runName,
    };
  }

  throw new Error("Unknown job kind");
}

function startJob(body: Record<string, unknown>): JobRecord {
  if (getActiveJob()) {
    throw Object.assign(new Error("Another job is already running. Stop it first."), { status: 409 });
  }
  const spec = buildJobSpec(body);
  const pythonBin = resolvePython();
  const id = `job-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 6)}`;
  const preRunDirs = new Set(listRunDirs());

  const record: JobRecord = {
    id,
    kind: spec.kind,
    label: spec.label,
    command: spec.command,
    status: "running",
    exitCode: null,
    startedAt: new Date().toISOString(),
    endedAt: null,
    runId: null,
    runName: spec.runName,
    output: [],
  };

  const proc = Bun.spawn([pythonBin, ...spec.argv], {
    cwd: REPO_ROOT,
    env: {
      ...process.env,
      PYTHONPATH: REPO_ROOT,
      PYTHONUNBUFFERED: "1",
    },
    stdout: "pipe",
    stderr: "pipe",
  });

  const managed: ManagedJob = { record, proc, stopped: false, preRunDirs };
  jobHistory.unshift(managed);
  if (jobHistory.length > MAX_JOB_HISTORY) jobHistory.pop();

  notifyJobSubscribers(true);

  const runProbe =
    spec.kind === "train_m1"
      ? setInterval(() => {
          if (managed.record.status !== "running" || managed.record.runId) {
            clearInterval(runProbe);
            return;
          }
          detectJobRunId(managed);
          if (managed.record.runId) {
            clearInterval(runProbe);
            notifyJobSubscribers(true);
          }
        }, 400)
      : null;

  Promise.all([pumpStream(proc.stdout, managed), pumpStream(proc.stderr, managed)])
    .then(() => proc.exited)
    .then((code) => {
      if (runProbe) clearInterval(runProbe);
      if (managed.record.kind === "train_m1" && !managed.record.runId) {
        detectJobRunId(managed);
      }
      managed.proc = null;
      managed.record.exitCode = code;
      managed.record.endedAt = new Date().toISOString();
      managed.record.status = managed.stopped ? "stopped" : code === 0 ? "completed" : "failed";
      notifyJobSubscribers(true);
    })
    .catch((err) => {
      if (runProbe) clearInterval(runProbe);
      managed.proc = null;
      managed.record.endedAt = new Date().toISOString();
      managed.record.status = "failed";
      appendJobLine(managed, String(err));
      notifyJobSubscribers(true);
    });

  return record;
}

function stopJob(id: string): JobRecord | null {
  const managed = jobHistory.find((j) => j.record.id === id);
  if (!managed) return null;
  if (managed.proc && managed.record.status === "running") {
    managed.stopped = true;
    try {
      managed.proc.kill("SIGTERM");
    } catch {
      // Process may have already exited
    }
    const p = managed.proc;
    setTimeout(() => {
      if (managed.proc === p && managed.record.status === "running") {
        try {
          p.kill("SIGKILL");
        } catch {
          // Ignore
        }
      }
    }, 4000);
  }
  return managed.record;
}

const CORS = {
  "Access-Control-Allow-Origin": "*",
  "Access-Control-Allow-Methods": "GET, POST, DELETE, OPTIONS",
  "Access-Control-Allow-Headers": "Content-Type",
};

function json(data: unknown, status = 200): Response {
  return new Response(JSON.stringify(data), {
    status,
    headers: { "Content-Type": "application/json", ...CORS },
  });
}

Bun.serve({
  hostname: HOST,
  port: PORT,
  idleTimeout: 120,
  async fetch(req) {
    const url = new URL(req.url);
    if (req.method === "OPTIONS") return new Response(null, { status: 204, headers: CORS });

    if (url.pathname === "/api/runs") {
      return json({ runs: loadRunSummaries(), runsDir: RUNS_DIR });
    }

    if (url.pathname.startsWith("/api/runs/")) {
      const id = decodeURIComponent(url.pathname.slice("/api/runs/".length));
      if (req.method === "DELETE") {
        if (READ_ONLY) return json({ error: "Dashboard is running in read-only mode" }, 403);
        const safeId = path.basename(id);
        if (!safeId || safeId !== id || safeId === "." || safeId === "..") {
          return json({ error: "Invalid run id" }, 400);
        }
        const active = getActiveJob();
        if (active && active.record.runId === safeId) {
          return json({ error: "Stop the active job before deleting this run" }, 409);
        }
        const target = path.resolve(RUNS_DIR, safeId);
        if (!target.startsWith(`${RUNS_DIR}${path.sep}`) || !existsSync(path.join(target, "run.json"))) {
          return json({ error: "Run not found" }, 404);
        }
        rmSync(target, { recursive: true, force: true });
        return json({ deleted: safeId, runs: loadRunSummaries() });
      }
      const detail = loadRunDetail(id);
      if (!detail) return json({ error: "Run not found" }, 404);
      return json(detail);
    }

    if (url.pathname === "/api/gpu") {
      return json(await queryGpu());
    }

    if (url.pathname === "/api/docs") {
      return json({ docs: loadDocs() });
    }

    if (url.pathname === "/api/jobs" && req.method === "GET") {
      return json(getJobsSnapshot());
    }

    if (url.pathname === "/api/jobs" && req.method === "POST") {
      if (READ_ONLY) return json({ error: "Dashboard is running in read-only mode" }, 403);
      try {
        const body = (await req.json()) as Record<string, unknown>;
        const job = startJob(body);
        return json({ job, snapshot: getJobsSnapshot() }, 201);
      } catch (err) {
        const status =
          typeof (err as { status?: number })?.status === "number"
            ? (err as { status: number }).status
            : 400;
        const message = err instanceof Error ? err.message : String(err);
        return json({ error: message }, status);
      }
    }

    if (
      url.pathname.startsWith("/api/jobs/") &&
      url.pathname.endsWith("/stop") &&
      req.method === "POST"
    ) {
      if (READ_ONLY) return json({ error: "Dashboard is running in read-only mode" }, 403);
      const id = decodeURIComponent(
        url.pathname.slice("/api/jobs/".length, -"/stop".length),
      );
      const job = stopJob(id);
      if (!job) return json({ error: "Job not found" }, 404);
      return json({ job, snapshot: getJobsSnapshot() });
    }

    if (url.pathname === "/api/stream") {
      let timer: ReturnType<typeof setInterval> | null = null;
      let onJobs: ((snap: JobsSnapshot) => void) | null = null;
      let lastFp = runsFingerprint();
      const encoder = new TextEncoder();

      const stream = new ReadableStream({
        async start(controller) {
          const send = (event: string, payload: unknown) => {
            try {
              controller.enqueue(
                encoder.encode(`event: ${event}\ndata: ${JSON.stringify(payload)}\n\n`),
              );
            } catch {
              // Closed stream
            }
          };
          onJobs = (snap) => send("jobs", snap);
          jobSubscribers.add(onJobs);
          send("gpu", await queryGpu());
          send("jobs", getJobsSnapshot());
          timer = setInterval(async () => {
            send("gpu", await queryGpu());
            const fp = runsFingerprint();
            if (fp !== lastFp) {
              lastFp = fp;
              const active = getActiveJob();
              if (active && active.record.kind === "train_m1" && !active.record.runId) {
                detectJobRunId(active);
                notifyJobSubscribers(true);
              }
              send("runs", { fingerprint: fp, ts: Date.now() });
            }
          }, 2000);
        },
        cancel() {
          if (timer) clearInterval(timer);
          if (onJobs) jobSubscribers.delete(onJobs);
        },
      });

      return new Response(stream, {
        headers: {
          "Content-Type": "text/event-stream",
          "Cache-Control": "no-cache",
          Connection: "keep-alive",
          ...CORS,
        },
      });
    }

    // Serve built SPA in production
    if (existsSync(DIST_DIR)) {
      const reqPath = url.pathname === "/" ? "/index.html" : url.pathname;
      const filePath = path.join(DIST_DIR, path.normalize(reqPath));
      if (filePath.startsWith(DIST_DIR) && existsSync(filePath) && statSync(filePath).isFile()) {
        return new Response(Bun.file(filePath));
      }
      const indexFile = path.join(DIST_DIR, "index.html");
      if (existsSync(indexFile)) return new Response(Bun.file(indexFile));
    }

    return new Response("StepZero API running. Start Vite dev server or run `bun run build`.", {
      status: 200,
    });
  },
});

console.log(`StepZero server listening on http://${HOST}:${PORT} (runs: ${RUNS_DIR})`);
