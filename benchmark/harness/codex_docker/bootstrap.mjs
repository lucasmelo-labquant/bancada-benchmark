import { spawn } from "node:child_process";
import { createHash, randomUUID } from "node:crypto";
import { mkdir, open, readFile, rename, rm, stat, writeFile } from "node:fs/promises";
import { join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const MAX_INPUT_BYTES = 2 * 1024 * 1024;
const MAX_OUTPUT_BYTES = 5 * 1024 * 1024;
const FAILURE = "tcc-codex: bootstrap failed.\n";

function authHash(bytes) {
  return createHash("sha256").update(bytes).digest("hex");
}

async function preserveUpdatedAuth(authPath, originalHash, authOut) {
  let directory;
  try { directory = await stat(authOut); }
  catch (error) {
    if (error.code === "ENOENT") return;
    throw error;
  }
  if (!directory.isDirectory()) throw new Error("invalid auth output directory");
  let updated;
  try { updated = await readFile(authPath); }
  catch (error) {
    if (error.code === "ENOENT") return;
    throw error;
  }
  if (authHash(updated) === originalHash) return;
  const temporary = join(authOut, `.updated-${randomUUID()}.tmp`);
  try {
    const file = await open(temporary, "wx", 0o600);
    try {
      await file.writeFile(updated);
      await file.sync();
    } finally {
      await file.close();
    }
    await rename(temporary, join(authOut, "updated.json"));
  } finally {
    await rm(temporary, { force: true });
  }
}

async function readPayload(input, signal) {
  let timer;
  const abort = () => input.destroy();
  signal?.addEventListener("abort", abort, { once: true });
  try {
    const read = (async () => {
      const chunks = [];
      let size = 0;
      for await (const chunk of input) {
        const bytes = Buffer.from(chunk);
        size += bytes.length;
        if (size > MAX_INPUT_BYTES) throw new Error("input limit");
        chunks.push(bytes);
      }
      signal?.throwIfAborted();
      return JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(Buffer.concat(chunks)));
    })();
    return await Promise.race([
      read,
      new Promise((_, reject) => {
        timer = setTimeout(() => {
          input.destroy();
          reject(new Error("input deadline"));
        }, 30_000);
      }),
    ]);
  } finally {
    clearTimeout(timer);
    signal?.removeEventListener("abort", abort);
  }
}

function validate(payload) {
  const keys = ["auth_json", "prompt", "model", "config_toml", "timeout_seconds"];
  if (
    !payload || typeof payload !== "object" || Array.isArray(payload) ||
    Object.keys(payload).length !== keys.length || keys.some((key) => !(key in payload)) ||
    !["auth_json", "prompt", "model", "config_toml"].every((key) => typeof payload[key] === "string") ||
    !payload.auth_json || !payload.prompt ||
    !/^[A-Za-z0-9][A-Za-z0-9_.:/-]{0,119}$/.test(payload.model) ||
    typeof payload.timeout_seconds !== "number" || !Number.isFinite(payload.timeout_seconds) ||
    payload.timeout_seconds <= 0 || payload.timeout_seconds > 3600
  ) throw new Error("invalid payload");
}

function killChild(child, signal) {
  try {
    if (process.platform !== "win32" && child.pid) process.kill(-child.pid, signal);
    else child.kill(signal);
  } catch {
    // The process/group may already have exited.
  }
}

async function boundedWait(promise, milliseconds) {
  let timer;
  try {
    await Promise.race([promise, new Promise((done) => { timer = setTimeout(done, milliseconds); })]);
  } finally {
    clearTimeout(timer);
  }
}

async function execute(payload, { home, ipc, stdout, stderr, spawnProcess, signal }) {
  signal?.throwIfAborted();
  const args = [
    "exec", "--strict-config", "--ignore-rules", "--skip-git-repo-check", "--ephemeral",
    "--json", "--color", "never", "--model", payload.model,
    "--output-schema", "/workspace/answer_schema.json",
    "--output-last-message", join(ipc, "final.json"), "-",
  ];
  const child = spawnProcess("codex", args, {
    cwd: "/workspace", env: { ...process.env, CODEX_HOME: home },
    stdio: ["pipe", "pipe", "pipe"], shell: false, detached: process.platform !== "win32",
  });
  let fail;
  let timer;
  let outputBytes = 0;
  const failed = new Promise((_, reject) => { fail = () => reject(new Error("child failed")); });
  const closed = new Promise((done) => child.once("close", (code) => done(code)));
  const abort = () => fail();
  child.once("error", fail);
  child.stdin.on("error", fail);
  const relay = (target) => (chunk) => {
    outputBytes += chunk.length;
    if (outputBytes > MAX_OUTPUT_BYTES) fail();
    else target.write(chunk);
  };
  child.stdout.on("data", relay(stdout));
  child.stderr.on("data", relay(stderr));
  child.stdout.on("error", fail);
  child.stderr.on("error", fail);
  signal?.addEventListener("abort", abort, { once: true });
  try {
    timer = setTimeout(fail, Math.ceil(payload.timeout_seconds * 1000));
    signal?.throwIfAborted();
    // Never forward the private bootstrap envelope, auth or configuration to stdin.
    child.stdin.end(payload.prompt, "utf8");
    const code = await Promise.race([closed, failed]);
    return Number.isInteger(code) && code >= 0 && code <= 255 ? code : 1;
  } finally {
    clearTimeout(timer);
    signal?.removeEventListener("abort", abort);
    killChild(child, "SIGTERM");
    await boundedWait(closed, 500);
    killChild(child, "SIGKILL");
    await boundedWait(closed, 1000);
    child.stdin.destroy();
    child.stdout.destroy();
    child.stderr.destroy();
    child.unref();
  }
}

export async function runBootstrap({
  input = process.stdin, stdout = process.stdout, stderr = process.stderr,
  spawnProcess = spawn, signal,
} = {}) {
  // Environment overrides support offline fixtures; production uses these defaults.
  const home = process.env.TCC_CODEX_HOME || "/codex-home";
  const ipc = process.env.TCC_CODEX_IPC || "/ipc";
  const authOut = process.env.TCC_CODEX_AUTH_OUT || "/auth-out";
  const authPath = join(home, "auth.json");
  let ownsAuth = false;
  let authReady = false;
  let originalAuthHash;
  let code = 1;
  try {
    const payload = await readPayload(input, signal);
    validate(payload);
    originalAuthHash = authHash(Buffer.from(payload.auth_json, "utf8"));
    signal?.throwIfAborted();
    await mkdir(home, { recursive: true, mode: 0o700 });
    const auth = await open(authPath, "wx", 0o600);
    ownsAuth = true;
    try {
      await auth.writeFile(payload.auth_json, "utf8");
      await auth.sync();
    } finally {
      await auth.close();
    }
    authReady = true;
    payload.auth_json = "";
    await writeFile(join(home, "config.toml"), payload.config_toml, { encoding: "utf8", mode: 0o600, flag: "wx" });
    code = await execute(payload, { home, ipc, stdout, stderr, spawnProcess, signal });
  } catch {
    stderr.write(FAILURE);
  } finally {
    if (ownsAuth) {
      try { if (authReady) await preserveUpdatedAuth(authPath, originalAuthHash, authOut); }
      catch { stderr.write(FAILURE); code = 1; }
      try { await rm(authPath, { force: true }); }
      catch { stderr.write(FAILURE); code = 1; }
    }
  }
  return code;
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const controller = new AbortController();
  const abort = () => controller.abort();
  process.once("SIGTERM", abort);
  process.once("SIGINT", abort);
  try { process.exitCode = await runBootstrap({ signal: controller.signal }); }
  finally {
    process.removeListener("SIGTERM", abort);
    process.removeListener("SIGINT", abort);
  }
}
