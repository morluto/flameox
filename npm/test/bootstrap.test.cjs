"use strict";

const assert = require("node:assert/strict");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");
const { spawnSync } = require("node:child_process");
const test = require("node:test");

const bootstrap = path.resolve(__dirname, "../bin/flameox.cjs");
const packageJson = require("../package.json");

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
          "process.stdout.write(JSON.stringify(process.argv.slice(2)));process.exitCode=Number(process.env.CHILD_STATUS);\n",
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
          assert.ok(result.stderr.includes(`flameox==${packageJson.version}`));
          assert.match(result.stderr, /cached.*project/);
          const argv = JSON.parse(result.stdout);
          const pin = argv.indexOf("--from");
          assert.notEqual(pin, -1);
          const options = argv.slice(0, pin);
          assert.ok(options.includes("--no-config"));
          assert.ok(options.includes("--no-sources"));
          for (const [option, value] of [
            ["--python", "3.12"],
            ["--refresh-package", "flameox"],
            ["--prerelease", "allow"],
          ]) {
            const index = options.indexOf(option);
            assert.notEqual(index, -1);
            assert.equal(options[index + 1], value);
          }
          assert.deepEqual(argv.slice(pin + 1), [
            `flameox==${packageJson.version}`,
            "flameox",
            command,
            ...suffix,
          ]);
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
