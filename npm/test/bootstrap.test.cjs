"use strict";

const assert = require("node:assert/strict");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");
const { spawnSync } = require("node:child_process");
const test = require("node:test");

const bootstrap = path.resolve(__dirname, "../bin/flameox.cjs");
const packageJson = require("../package.json");

test("bootstrap reports its matching package version", () => {
  const result = spawnSync(process.execPath, [bootstrap, "--version"], { encoding: "utf8" });
  assert.equal(result.status, 0);
  assert.equal(result.stdout, `${packageJson.version}\n`);
});

for (const [command, ...options] of [["setup"], ["update", "--check"]]) {
  test(`${command} reports a missing uv executable with matching guidance`, () => {
    const directory = fs.mkdtempSync(path.join(os.tmpdir(), "flameox-bootstrap-"));
    try {
      const result = spawnSync(process.execPath, [bootstrap, command, ...options], {
        encoding: "utf8",
        env: { ...process.env, FLAMEOX_UV_EXECUTABLE: path.join(directory, "missing-uvx") },
      });
      assert.equal(result.status, 1);
      assert.ok(result.stderr.includes(`${command} requires uv`));
      assert.ok(result.stderr.includes(`npx flameox@latest ${command}`));
    } finally {
      fs.rmSync(directory, { recursive: true, force: true });
    }
  });
}

test("bootstrap rejects the removed upgrade command", () => {
  const result = spawnSync(process.execPath, [bootstrap, "upgrade"], { encoding: "utf8" });
  assert.equal(result.status, 2);
  assert.match(result.stderr, /exposes setup and update/);
});

test(
  "setup and update preserve argument boundaries, release pins, and child exit status",
  {
    skip: process.platform === "win32",
  },
  () => {
    const directory = fs.mkdtempSync(path.join(os.tmpdir(), "flameox-bootstrap-"));
    try {
      const uvx = path.join(directory, "uvx");
      fs.writeFileSync(
        uvx,
        `#!${process.execPath}\n` +
          "process.stdout.write(JSON.stringify({args:process.argv.slice(2),bootstrap:process.env.FLAMEOX_NPM_BOOTSTRAP}));process.exitCode=Number(process.env.CHILD_STATUS);\n",
        { mode: 0o700 },
      );
      for (const command of ["setup", "update"]) {
        for (const [code, suffix] of [
          [0, []],
          [1, ["--client", "two words", ""]],
          [23, ["--check", "引用", "a\nb", "--", "one=two"]],
        ]) {
          const result = spawnSync(process.execPath, [bootstrap, command, ...suffix], {
            encoding: "utf8",
            env: { ...process.env, FLAMEOX_UV_EXECUTABLE: uvx, CHILD_STATUS: String(code) },
          });
          assert.equal(result.status, code, result.stderr);
          const forwarded = JSON.parse(result.stdout);
          const pin = forwarded.args.indexOf("--from");
          assert.notEqual(pin, -1);
          assert.deepEqual(forwarded.args.slice(pin + 1), [
            `flameox==${packageJson.version}`,
            "flameox",
            command,
            ...suffix,
          ]);
          const refresh = forwarded.args.indexOf("--refresh-package");
          assert.notEqual(refresh, -1);
          assert.equal(forwarded.args[refresh + 1], "flameox");
          assert.equal(forwarded.bootstrap, "1");
        }
      }
    } finally {
      fs.rmSync(directory, { recursive: true, force: true });
    }
  },
);

test(
  "bootstrap preserves failure when the runtime terminates by signal",
  { skip: process.platform === "win32" },
  () => {
    const directory = fs.mkdtempSync(path.join(os.tmpdir(), "flameox-signals-"));
    try {
      const uvx = path.join(directory, "uvx");
      fs.writeFileSync(uvx, '#!/bin/sh\nkill -s "$CHILD_SIGNAL" "$$"\nexit 65\n', { mode: 0o700 });
      for (const name of ["TERM", "PIPE", "USR1"]) {
        const result = spawnSync(process.execPath, [bootstrap, "update", "--check"], {
          encoding: "utf8",
          env: { ...process.env, FLAMEOX_UV_EXECUTABLE: uvx, CHILD_SIGNAL: name },
          timeout: 5000,
        });
        assert.ifError(result.error);
        if (name === "TERM") {
          assert.equal(result.signal, "SIGTERM");
        } else {
          assert.equal(result.status, 128 + os.constants.signals[`SIG${name}`]);
        }
        assert.doesNotMatch(result.stderr, /Debugger listening/);
      }
    } finally {
      fs.rmSync(directory, { recursive: true, force: true });
    }
  },
);
