import { spawnSync } from "node:child_process";
import { mkdtempSync, writeFileSync, chmodSync, rmSync, readFileSync, mkdirSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { afterEach, describe, it } from "node:test";
import assert from "node:assert/strict";

import {
  INSTALL_HINT,
  chooseLaunch,
  isWindowsPlatform,
  pythonCandidates,
  resolveCommand,
} from "../bin/run.js";

const here = dirname(fileURLToPath(import.meta.url));
const wrapper = join(here, "..", "bin", "run.js");
const pkg = JSON.parse(readFileSync(join(here, "..", "package.json"), "utf8"));

const tempDirs = [];

function makeTempDir() {
  const dir = mkdtempSync(join(tmpdir(), "nmem-wrapper-"));
  tempDirs.push(dir);
  return dir;
}

afterEach(() => {
  while (tempDirs.length) {
    const dir = tempDirs.pop();
    rmSync(dir, { recursive: true, force: true });
  }
});

function writeNodeShim(dir, name, source) {
  const jsPath = join(dir, `${name}.mjs`);
  writeFileSync(jsPath, source, "utf8");
  if (process.platform === "win32") {
    writeFileSync(
      join(dir, `${name}.cmd`),
      `@echo off\r\n"${process.execPath}" "${jsPath}" %*\r\n`,
      "utf8",
    );
  } else {
    const shim = join(dir, name);
    writeFileSync(
      shim,
      `#!/bin/sh\nexec "${process.execPath}" "${jsPath}" "$@"\n`,
      "utf8",
    );
    chmodSync(shim, 0o755);
  }
  return jsPath;
}

const nmemSource = `
const { appendFileSync } = await import("node:fs");
if (process.env.NMEM_WRAPPER_LOG) {
  appendFileSync(
    process.env.NMEM_WRAPPER_LOG,
    JSON.stringify({ cmd: "nmem-mcp", argv: process.argv.slice(2) }) + "\\n",
  );
}
process.stdout.write("ok-nmem\\n");
process.exit(Number(process.env.NMEM_WRAPPER_EXIT ?? 0));
`;

const pythonSource = `
const { appendFileSync } = await import("node:fs");
const args = process.argv.slice(2);
const cIdx = args.indexOf("-c");
if (cIdx !== -1) {
  const code = args[cIdx + 1] ?? "";
  if (code.includes("import neural_memory")) {
    process.exit(process.env.NMEM_FAKE_PYTHON_HAS_MODULE === "1" ? 0 : 1);
  }
  process.exit(1);
}
if (args.includes("-m") && args.includes("neural_memory.mcp")) {
  const mIdx = args.indexOf("-m");
  const rest = args.slice(mIdx + 2);
  if (process.env.NMEM_WRAPPER_LOG) {
    appendFileSync(
      process.env.NMEM_WRAPPER_LOG,
      JSON.stringify({ cmd: "python", argv: rest, prefix: args.slice(0, mIdx) }) + "\\n",
    );
  }
  process.stdout.write("ok-python\\n");
  process.exit(Number(process.env.NMEM_WRAPPER_EXIT ?? 0));
}
process.exit(2);
`;

// On Windows the fake shims are .cmd files, which run.js launches through
// cmd.exe, so the real target and its args end up inside one cmd line.
function launchLine(launch) {
  return [launch.command, ...launch.args].join(" ");
}

function wrapperEnv(pathDir, extra = {}) {
  return {
    ...process.env,
    PATH: pathDir,
    Path: pathDir,
    PATHEXT: process.env.PATHEXT ?? ".COM;.EXE;.BAT;.CMD",
    ...extra,
  };
}

function runWrapper(args, pathDir, extraEnv = {}) {
  return spawnSync(process.execPath, [wrapper, ...args], {
    env: wrapperEnv(pathDir, extraEnv),
    encoding: "utf8",
    timeout: 20_000,
  });
}

describe("package metadata", () => {
  it("keeps tests out of the published tarball and has a harmless test script", () => {
    assert.deepEqual(pkg.files, ["bin/", "README.md"]);
    assert.ok(!pkg.files.some((entry) => String(entry).toLowerCase().includes("test")));
    assert.equal(pkg.scripts?.test, "node --test test/run.test.js");
    assert.equal(pkg.type, "module");
    assert.ok(!pkg.dependencies || Object.keys(pkg.dependencies).length === 0);
  });
});

describe("resolveCommand", () => {
  it("returns null when PATH is empty or the name is missing", () => {
    const dir = makeTempDir();
    assert.equal(resolveCommand("nmem-mcp", { PATH: "" }, process.platform), null);
    assert.equal(resolveCommand("nmem-mcp", { PATH: dir }, process.platform), null);
    assert.equal(resolveCommand("", { PATH: dir }, process.platform), null);
  });

  it("finds an executable on PATH and ignores a same-named directory", () => {
    const dir = makeTempDir();
    const decoy = join(dir, "decoy");
    mkdirSync(join(decoy, "nmem-mcp"), { recursive: true });
    writeNodeShim(dir, "nmem-mcp", "process.exit(0);\n");
    const env = { PATH: [decoy, dir].join(process.platform === "win32" ? ";" : ":") };
    const found = resolveCommand("nmem-mcp", env, process.platform);
    assert.ok(found);
    if (process.platform === "win32") {
      assert.equal(found.toLowerCase(), join(dir, "nmem-mcp.cmd").toLowerCase());
    } else {
      assert.equal(found, join(dir, "nmem-mcp"));
    }
  });

  it("skips a non-executable file on Unix", { skip: process.platform === "win32" }, () => {
    const dir = makeTempDir();
    const file = join(dir, "nmem-mcp");
    writeFileSync(file, "#!/bin/sh\necho no\n", "utf8");
    assert.equal(resolveCommand("nmem-mcp", { PATH: dir }, "linux"), null);
  });

  it("prefers .exe over .cmd using PATHEXT when resolving as Windows", () => {
    const dir = makeTempDir();
    writeFileSync(join(dir, "nmem-mcp.cmd"), "cmd", "utf8");
    writeFileSync(join(dir, "nmem-mcp.exe"), "exe", "utf8");
    const env = { PATH: dir, PATHEXT: ".COM;.EXE;.BAT;.CMD" };
    assert.equal(
      String(resolveCommand("nmem-mcp", env, "win32")).toLowerCase(),
      join(dir, "nmem-mcp.exe").toLowerCase(),
    );
  });
});

describe("pythonCandidates", () => {
  it("tries python3, then python, and py -3 on Windows only", () => {
    assert.deepEqual(pythonCandidates("linux"), [
      { command: "python3", prefixArgs: [] },
      { command: "python", prefixArgs: [] },
    ]);
    assert.deepEqual(pythonCandidates("win32"), [
      { command: "python3", prefixArgs: [] },
      { command: "python", prefixArgs: [] },
      { command: "py", prefixArgs: ["-3"] },
    ]);
  });
});

describe("chooseLaunch", () => {
  it("selects nmem-mcp when it is on PATH and does not probe Python", () => {
    const dir = makeTempDir();
    const log = join(dir, "log.jsonl");
    writeNodeShim(dir, "nmem-mcp", nmemSource);
    writeNodeShim(dir, "python3", pythonSource);
    const env = wrapperEnv(dir, {
      NMEM_WRAPPER_LOG: log,
      NMEM_FAKE_PYTHON_HAS_MODULE: "1",
    });
    const launch = chooseLaunch(["--help"], env, process.platform);
    assert.ok(launch);
    assert.equal(launch.kind, "nmem-mcp");
    assert.equal(launch.shell, false);
  });

  it("falls back to python3 -m when nmem-mcp is missing and the module imports", () => {
    const dir = makeTempDir();
    writeNodeShim(dir, "python3", pythonSource);
    const env = wrapperEnv(dir, { NMEM_FAKE_PYTHON_HAS_MODULE: "1" });
    const launch = chooseLaunch(["--foo"], env, process.platform);
    assert.ok(launch);
    assert.equal(launch.kind, "python");
    const line = launchLine(launch);
    assert.match(line, /python3/);
    assert.match(line, / -m neural_memory\.mcp --foo/);
    assert.ok(!/ -c /.test(line));
  });

  it("skips a Python that cannot import neural_memory and uses the next one", () => {
    const dir = makeTempDir();
    const python3Dir = join(dir, "py3");
    const pythonDir = join(dir, "py");
    mkdirSync(python3Dir);
    mkdirSync(pythonDir);
    writeNodeShim(python3Dir, "python3", pythonSource);
    writeNodeShim(pythonDir, "python", pythonSource);
    const env = {
      ...wrapperEnv([python3Dir, pythonDir].join(process.platform === "win32" ? ";" : ":")),
    };
    // Default: NMEM_FAKE_PYTHON_HAS_MODULE is unset, so both fail.
    assert.equal(chooseLaunch([], env, process.platform), null);

    env.NMEM_FAKE_PYTHON_HAS_MODULE = "1";
    // Still both would succeed — instead give python3 a failing probe by
    // wrapping only python with the module flag already set, and python3
    // with a dedicated env? probeModule inherits one env. Use two shims
    // with baked-in behaviour via different env vars checked by a custom
    // python3 that always fails the import.
    writeNodeShim(
      python3Dir,
      "python3",
      `process.exit(process.argv.includes("-c") ? 1 : 2);\n`,
    );
    const launch = chooseLaunch(["a"], env, process.platform);
    assert.ok(launch);
    assert.equal(launch.kind, "python");
    const line = launchLine(launch);
    assert.match(line, /python/);
    assert.ok(!line.includes("python3"));
  });

  it("uses py -3 when that is the only Windows Python that has the module", () => {
    const dir = makeTempDir();
    writeNodeShim(dir, "py", pythonSource);
    const env = wrapperEnv(dir, { NMEM_FAKE_PYTHON_HAS_MODULE: "1" });
    assert.equal(chooseLaunch([], env, "linux"), null);
    if (process.platform === "win32") {
      const launch = chooseLaunch(["x"], env, "win32");
      assert.ok(launch);
      assert.equal(launch.kind, "python");
      assert.match(launchLine(launch), /py(\.cmd)?"? -3 -m neural_memory\.mcp x/i);
    } else {
      // Resolving "py" works, but pythonCandidates("linux") does not try it.
      assert.ok(resolveCommand("py", env, process.platform));
    }
  });
});

describe("npx wrapper (run.js)", () => {
  it("runs nmem-mcp, forwards args, and propagates the exit code", () => {
    const dir = makeTempDir();
    const log = join(dir, "log.jsonl");
    writeNodeShim(dir, "nmem-mcp", nmemSource);
    writeNodeShim(dir, "python3", pythonSource);
    const result = runWrapper(["--help", "spaced arg"], dir, {
      NMEM_WRAPPER_LOG: log,
      NMEM_WRAPPER_EXIT: "3",
      NMEM_FAKE_PYTHON_HAS_MODULE: "1",
    });
    assert.equal(result.status, 3);
    assert.equal(result.stdout, "ok-nmem\n");
    const records = readFileSync(log, "utf8")
      .trim()
      .split("\n")
      .map((line) => JSON.parse(line));
    assert.equal(records.length, 1);
    assert.deepEqual(records[0], { cmd: "nmem-mcp", argv: ["--help", "spaced arg"] });
  });

  it("falls back to python -m when nmem-mcp is not on PATH", () => {
    const dir = makeTempDir();
    const log = join(dir, "log.jsonl");
    writeNodeShim(dir, "python3", pythonSource);
    const result = runWrapper(["--help"], dir, {
      NMEM_WRAPPER_LOG: log,
      NMEM_FAKE_PYTHON_HAS_MODULE: "1",
    });
    assert.equal(result.status, 0);
    assert.equal(result.stdout, "ok-python\n");
    const records = readFileSync(log, "utf8")
      .trim()
      .split("\n")
      .map((line) => JSON.parse(line));
    assert.equal(records.length, 1);
    assert.equal(records[0].cmd, "python");
    assert.deepEqual(records[0].argv, ["--help"]);
  });

  it("falls back to python when python3 is absent", () => {
    const dir = makeTempDir();
    writeNodeShim(dir, "python", pythonSource);
    const result = runWrapper([], dir, { NMEM_FAKE_PYTHON_HAS_MODULE: "1" });
    assert.equal(result.status, 0);
    assert.equal(result.stdout, "ok-python\n");
  });

  it("prints the install hint to stderr and nothing to stdout when nothing works", () => {
    const dir = makeTempDir();
    writeNodeShim(dir, "python3", pythonSource);
    const result = runWrapper(["--help"], dir, { NMEM_FAKE_PYTHON_HAS_MODULE: "0" });
    assert.equal(result.status, 1);
    assert.equal(result.stdout, "");
    assert.equal(result.stderr, INSTALL_HINT);
    assert.match(result.stderr, /pip install neural-memory/);
    assert.match(result.stderr, /https:\/\/neuralmemory\.theio\.vn/);
    assert.doesNotMatch(result.stderr, /uv tool install/);
  });

  it("does not treat a Python without neural_memory as a success", () => {
    const dir = makeTempDir();
    writeNodeShim(dir, "python", pythonSource);
    const result = runWrapper([], dir, {});
    assert.equal(result.status, 1);
    assert.equal(result.stdout, "");
    assert.equal(result.stderr, INSTALL_HINT);
  });
});

describe("isWindowsPlatform", () => {
  it("detects win32 only", () => {
    assert.equal(isWindowsPlatform("win32"), true);
    assert.equal(isWindowsPlatform("linux"), false);
    assert.equal(isWindowsPlatform("darwin"), false);
  });
});
