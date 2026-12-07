import { randomUUID } from "node:crypto";
import { constants } from "node:fs";
import { open, rename, rm } from "node:fs/promises";
import { join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const MAX_REQUEST_BYTES = 100_000;
const MAX_RESPONSE_BYTES = 2 * 1024 * 1024;
const FAILURE = "tcc-codex: MCP proxy failed.\n";

function stringify(value) {
  return JSON.stringify(value, (_key, item) => {
    if (typeof item === "number" && !Number.isFinite(item)) throw new Error("non-finite JSON");
    return item;
  });
}

async function readJson(path, limit) {
  let file;
  try {
    file = await open(path, constants.O_RDONLY | (constants.O_NOFOLLOW || 0));
  } catch (error) {
    if (error.code === "ENOENT") return undefined;
    throw error;
  }
  try {
    const info = await file.stat();
    if (!info.isFile() || info.nlink !== 1 || info.size > limit) throw new Error("invalid IPC file");
    const bytes = Buffer.alloc(limit + 1);
    let length = 0;
    while (length <= limit) {
      const { bytesRead } = await file.read(bytes, length, limit + 1 - length, null);
      if (!bytesRead) break;
      length += bytesRead;
    }
    if (length > limit) throw new Error("IPC byte limit");
    return JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(bytes.subarray(0, length)));
  } finally {
    await file.close();
  }
}

async function publish(ipc, packet) {
  const temporary = join(ipc, `.request-${randomUUID()}.tmp`);
  try {
    const file = await open(temporary, "wx", 0o600);
    try {
      await file.writeFile(stringify(packet), "utf8");
      await file.sync();
    } finally {
      await file.close();
    }
    await rename(temporary, join(ipc, "request.json"));
  } finally {
    await rm(temporary, { force: true });
  }
}

async function exchange(ipc, packet, timeoutMs, pollMs) {
  const deadline = Date.now() + timeoutMs;
  await publish(ipc, packet);
  const responsePath = join(ipc, "response.json");
  while (Date.now() < deadline) {
    const received = await readJson(responsePath, MAX_RESPONSE_BYTES);
    if (received !== undefined) {
      if (
        !received || typeof received !== "object" || Array.isArray(received) ||
        Object.keys(received).length !== 2 || !("response" in received) ||
        !Number.isSafeInteger(received.sequence) || received.sequence < 0 ||
        received.sequence > packet.sequence
      ) throw new Error("invalid response envelope");
      await rm(responsePath);
      if (received.sequence === packet.sequence) {
        if (received.response !== null && (
          typeof received.response !== "object" || Array.isArray(received.response) ||
          received.response.jsonrpc !== "2.0"
        )) throw new Error("invalid JSON-RPC response");
        return received.response;
      }
    }
    await new Promise((done) => setTimeout(done, Math.min(pollMs, Math.max(1, deadline - Date.now()))));
  }
  throw new Error("IPC deadline");
}

export async function runProxy({
  input = process.stdin, stdout = process.stdout, stderr = process.stderr,
  timeoutMs = 45_000, pollMs = 20,
} = {}) {
  const ipc = process.env.TCC_CODEX_IPC || "/ipc";
  try {
    if (!Number.isFinite(timeoutMs) || timeoutMs <= 0 || !Number.isFinite(pollMs) || pollMs <= 0) {
      throw new Error("invalid budgets");
    }
    // Keep sequence monotonic across proxy restarts in the same invocation.
    const previous = await readJson(join(ipc, "request.json"), MAX_REQUEST_BYTES + 256);
    let sequence = 0;
    if (previous !== undefined) {
      if (!previous || !Number.isSafeInteger(previous.sequence) || previous.sequence < 0) {
        throw new Error("invalid previous sequence");
      }
      sequence = previous.sequence;
    }
    let parts = [];
    let size = 0;
    const handle = async (line) => {
      const request = JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(line));
      if (!Number.isSafeInteger(++sequence)) throw new Error("sequence exhausted");
      const response = await exchange(ipc, { sequence, request }, timeoutMs, pollMs);
      if (response !== null) stdout.write(stringify(response) + "\n");
    };
    // Await each exchange before even publishing the next line: one in flight.
    for await (const value of input) {
      const chunk = Buffer.from(value);
      let start = 0;
      while (start < chunk.length) {
        const newline = chunk.indexOf(10, start);
        const end = newline === -1 ? chunk.length : newline + 1;
        const piece = chunk.subarray(start, end);
        size += piece.length;
        if (size > MAX_REQUEST_BYTES) throw new Error("request byte limit");
        parts.push(piece);
        if (newline !== -1) {
          await handle(Buffer.concat(parts, size));
          parts = [];
          size = 0;
        }
        start = end;
      }
    }
    if (size) await handle(Buffer.concat(parts, size));
    return 0;
  } catch {
    input.destroy();
    stderr.write(FAILURE);
    return 1;
  }
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  process.exitCode = await runProxy();
}
