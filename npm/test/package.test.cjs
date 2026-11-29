"use strict";

const assert = require("node:assert/strict");
const { execSync } = require("node:child_process");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");
const test = require("node:test");

const packageRoot = path.resolve(__dirname, "..");
const manifest = require("../package.json");

test("the packed npm command reports the matching release", (t) => {
  const directory = fs.mkdtempSync(path.join(os.tmpdir(), "flameox-npm-install-"));
  t.after(() => fs.rmSync(directory, { recursive: true, force: true }));

  let archive = process.env.FLAMEOX_TEST_NPM_ARCHIVE;
  if (!archive) {
    const output = execSync("npm pack --offline --ignore-scripts --json", {
      cwd: packageRoot,
      env: { ...process.env, npm_config_pack_destination: directory },
      encoding: "utf8",
    });
    const [{ filename }] = JSON.parse(output);
    archive = path.join(directory, filename);
  }

  fs.copyFileSync(archive, path.join(directory, "bootstrap.tgz"));
  execSync(
    "npm install --offline --no-audit --no-fund --ignore-scripts --prefix . ./bootstrap.tgz",
    {
      cwd: directory,
    },
  );
  const command =
    process.platform === "win32"
      ? ".\\node_modules\\.bin\\flameox.cmd --version"
      : "./node_modules/.bin/flameox --version";
  const version = execSync(command, {
    cwd: directory,
    encoding: "utf8",
  });
  assert.equal(version, `${manifest.version}\n`);
});
