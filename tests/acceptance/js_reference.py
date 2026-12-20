"""Call a pure JavaScript function from an isolated copy of its module."""
import json
from pathlib import Path
import subprocess

LOAD_AND_CALL = r"""
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import { SourceTextModule, SyntheticModule } from 'node:vm';

globalThis.ActionError = class ActionError extends Error {
  constructor(message, fields) {
    super(message);
    Object.assign(this, fields);
  }
};

const { file, binding, calls } = JSON.parse(readFileSync(0, 'utf8'));
if (!/^[a-zA-Z_$][\w$]*$/.test(binding)) throw new Error('Invalid JavaScript binding');
const url = pathToFileURL(resolve(file));
const source = readFileSync(url, 'utf8');
const target = new SourceTextModule(`${source}\nexport { ${binding} as f2Reference };`, { identifier: url.href });
await target.link(async (name, parent) => {
  const dependency = await import(new URL(name, parent.identifier));
  const names = Object.keys(dependency);
  return new SyntheticModule(names, function () {
    for (const key of names) this.setExport(key, dependency[key]);
  });
});
await target.evaluate();
const invoke = target.namespace.f2Reference;
const results = calls.map((args) => {
  try {
    return { value: invoke(...args) };
  } catch (error) {
    return { message: error.message, code: error.code };
  }
});
console.log(JSON.stringify(results));
"""


def call_pure_character_helper(module, binding, calls):
    root = Path(__file__).resolve().parents[2]
    folders = ("plugins/lowpoly/lib", "plugins/concept/lib", "plugins/shared-2d")
    candidate = next(root / f / module for f in folders if (root / f / module).is_file())
    request = json.dumps({"file": candidate.relative_to(root).as_posix(), "binding": binding, "calls": calls})
    run = subprocess.run(["node", "--import", "./tests/plugins/library_paths.mjs", "--experimental-vm-modules", "--input-type=module", "-e", LOAD_AND_CALL],
                         input=request, text=True, encoding="utf-8", capture_output=True, cwd=root, check=True)
    return json.loads(run.stdout)
