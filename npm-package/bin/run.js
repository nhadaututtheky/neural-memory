#!/usr/bin/env node

/**
 * neural-memory-mcp — thin npm wrapper for the Python MCP server.
 *
 * Usage:
 *   npx neural-memory-mcp          # runs nmem-mcp (stdio transport)
 *   npx neural-memory-mcp --help   # shows help
 *
 * Requires: pip install neural-memory
 *
 * Do not discover binaries with spawn(..., { shell: true }) and the
 * "error" event. A missing command makes the shell exit 127 (Unix) or
 * 9009 / 1 (Windows cmd "is not recognized") and never emits "error",
 * so the python -m neural_memory.mcp fallback and the install hint
 * never ran. Resolve executables on PATH, then probe
 * `import neural_memory` with inherited stdio disabled so the MCP
 * stdio channel stays clean.
 */

import { spawn, spawnSync } from "node:child_process";
import { readdirSync, realpathSync, statSync } from "node:fs";
import { delimiter, extname, isAbsolute, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

export const INSTALL_HINT =
  "Error: neural-memory is not installed.\n" +
  "Install: pip install neural-memory\n" +
  "Docs: https://neuralmemory.theio.vn\n";

const MODULE_PROBE = "import neural_memory";
const PROBE_TIMEOUT_MS = 20_000;
const FORWARD_SIGNALS = ["SIGINT", "SIGTERM"];

export function isWindowsPlatform(platform = process.platform) {
  return platform === "win32";
}

export function pathDirectories(env = process.env) {
  const raw = env.PATH ?? env.Path ?? env.path ?? "";
  return raw
    .split(delimiter)
    .map((dir) => dir.replace(/^["']|["']$/g, "").trim())
    .filter(Boolean);
}

export function pathextList(env = process.env, platform = process.platform) {
  if (!isWindowsPlatform(platform)) return [""];
  const raw = env.PATHEXT ?? ".COM;.EXE;.BAT;.CMD";
  return ["", ...raw.split(";").map((ext) => ext.trim()).filter(Boolean)];
}

export function isBatchFile(file) {
  const ext = extname(file).toLowerCase();
  return ext === ".cmd" || ext === ".bat";
}

function isExecutableFile(file, platform = process.platform) {
  try {
    const st = statSync(file);
    if (!st.isFile()) return false;
    if (isWindowsPlatform(platform)) return true;
    return (st.mode & 0o111) !== 0;
  } catch {
    return false;
  }
}

function hasExtension(name, ext) {
  if (!ext) return false;
  return name.toLowerCase().endsWith(ext.toLowerCase());
}

function candidatesForName(basePath, env, platform) {
  const out = [basePath];
  for (const ext of pathextList(env, platform)) {
    if (!ext || hasExtension(basePath, ext)) continue;
    out.push(basePath + ext);
  }
  return out;
}

function firstExecutable(paths, platform) {
  for (const file of paths) {
    if (isExecutableFile(file, platform)) return file;
  }
  return null;
}

// Windows filesystems are case-insensitive; PATHEXT is usually ".EXE".
// Readdir so the same lookup works on a case-sensitive volume (CI, WSL).
function lookupInDir(dir, name, env, platform) {
  const exact = firstExecutable(candidatesForName(join(dir, name), env, platform), platform);
  if (exact) return exact;
  if (!isWindowsPlatform(platform)) return null;

  let entries;
  try {
    entries = readdirSync(dir);
  } catch {
    return null;
  }
  const actualByLower = new Map();
  for (const entry of entries) {
    const key = entry.toLowerCase();
    if (!actualByLower.has(key)) actualByLower.set(key, entry);
  }
  for (const candidate of candidatesForName(name, env, platform)) {
    const actual = actualByLower.get(candidate.toLowerCase());
    if (!actual) continue;
    const file = join(dir, actual);
    if (isExecutableFile(file, platform)) return file;
  }
  return null;
}

export function resolveCommand(name, env = process.env, platform = process.platform) {
  if (!name) return null;

  if (isAbsolute(name) || name.includes("/") || name.includes("\\")) {
    const resolved = isAbsolute(name) ? name : resolve(name);
    const found = firstExecutable(candidatesForName(resolved, env, platform), platform);
    if (found) return found;
    if (!isWindowsPlatform(platform)) return null;
    return lookupInDir(resolve(resolved, ".."), resolved.split(/[/\\]/).pop(), env, platform);
  }

  for (const dir of pathDirectories(env)) {
    const found = lookupInDir(dir, name, env, platform);
    if (found) return found;
  }
  return null;
}

export function pythonCandidates(platform = process.platform) {
  const list = [
    { command: "python3", prefixArgs: [] },
    { command: "python", prefixArgs: [] },
  ];
  if (isWindowsPlatform(platform)) {
    list.push({ command: "py", prefixArgs: ["-3"] });
  }
  return list;
}

function quoteForCmd(value) {
  const text = String(value);
  if (!/[\s"]/u.test(text)) return text;
  return `"${text.replace(/"/g, '""')}"`;
}

export function wrapSpawnTarget(command, args, platform = process.platform, env = process.env) {
  if (isWindowsPlatform(platform) && isBatchFile(command)) {
    const comspec = env.ComSpec || env.COMSPEC || "cmd.exe";
    const cmdline = [quoteForCmd(command), ...args.map(quoteForCmd)].join(" ");
    return {
      command: comspec,
      args: ["/d", "/s", "/c", `"${cmdline}"`],
      shell: false,
      windowsVerbatimArguments: true,
    };
  }
  return { command, args, shell: false };
}

export function probeModule(
  command,
  prefixArgs = [],
  env = process.env,
  platform = process.platform,
) {
  const target = wrapSpawnTarget(command, [...prefixArgs, "-c", MODULE_PROBE], platform, env);
  const result = spawnSync(target.command, target.args, {
    env,
    stdio: ["ignore", "ignore", "ignore"],
    timeout: PROBE_TIMEOUT_MS,
    shell: target.shell,
    windowsHide: true,
    windowsVerbatimArguments: target.windowsVerbatimArguments,
  });
  return result.status === 0;
}

export function chooseLaunch(userArgs, env = process.env, platform = process.platform) {
  const nmem = resolveCommand("nmem-mcp", env, platform);
  if (nmem) {
    return { ...wrapSpawnTarget(nmem, userArgs, platform, env), kind: "nmem-mcp" };
  }

  for (const candidate of pythonCandidates(platform)) {
    const resolved = resolveCommand(candidate.command, env, platform);
    if (!resolved) continue;
    if (!probeModule(resolved, candidate.prefixArgs, env, platform)) continue;
    const args = [...candidate.prefixArgs, "-m", "neural_memory.mcp", ...userArgs];
    return { ...wrapSpawnTarget(resolved, args, platform, env), kind: "python" };
  }
  return null;
}

function attachSignalForwarding(child) {
  const forward = (signal) => {
    if (child.exitCode !== null || child.signalCode != null) return;
    try {
      child.kill(signal);
    } catch {
      // Child already gone, or the signal is not supported.
    }
  };
  for (const signal of FORWARD_SIGNALS) {
    process.on(signal, forward);
  }
  const cleanup = () => {
    for (const signal of FORWARD_SIGNALS) {
      process.off(signal, forward);
    }
  };
  return cleanup;
}

export function runLaunch(launch, env = process.env) {
  return new Promise((resolveExit) => {
    const child = spawn(launch.command, launch.args, {
      env,
      stdio: "inherit",
      shell: launch.shell,
      windowsHide: true,
      windowsVerbatimArguments: launch.windowsVerbatimArguments,
    });
    const cleanup = attachSignalForwarding(child);

    child.on("error", (err) => {
      cleanup();
      process.stderr.write(
        `Error: failed to start ${launch.command}: ${err.message}\n` + INSTALL_HINT,
      );
      resolveExit(1);
    });

    child.on("exit", (code, signal) => {
      cleanup();
      if (signal) {
        resolveExit({ signal });
        return;
      }
      resolveExit(code ?? 1);
    });
  });
}

function exitForSignal(signal) {
  try {
    process.kill(process.pid, signal);
  } catch {
    const codes = { SIGINT: 130, SIGTERM: 143 };
    process.exit(codes[signal] ?? 1);
  }
}

export async function main(
  argv = process.argv.slice(2),
  env = process.env,
  platform = process.platform,
  options = {},
) {
  const { exit = false } = options;
  const finish = (code) => {
    if (exit) process.exit(code);
    return code;
  };

  const launch = chooseLaunch(argv, env, platform);
  if (!launch) {
    process.stderr.write(INSTALL_HINT);
    return finish(1);
  }

  const result = await runLaunch(launch, env);
  if (result && typeof result === "object" && result.signal) {
    if (exit) exitForSignal(result.signal);
    return result;
  }
  return finish(result);
}

export function isDirectRun(argv1 = process.argv[1]) {
  if (!argv1) return false;
  const self = fileURLToPath(import.meta.url);
  try {
    return realpathSync(self) === realpathSync(argv1);
  } catch {
    return self === resolve(argv1);
  }
}

if (isDirectRun()) {
  main(process.argv.slice(2), process.env, process.platform, { exit: true });
}
