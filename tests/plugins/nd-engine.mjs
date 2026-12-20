import { spawnSync } from 'node:child_process';

/**
 * Run a plugin module and its test entry point in the real QuickJS engine.
 * The entry defines a top-level run handler with definePlugin({run}). It can
 * access the native array API as globalThis.__nd and pass {nd} to plugin code.
 */
export function runWithNd(files, args = [], main = 'test.js') {
  const executable = process.env.POLYSPRITE_ND_RUNNER;
  if (!executable) throw new Error('Set POLYSPRITE_ND_RUNNER to the built nd_runner executable.');
  const input = JSON.stringify({ files, main, args });
  const run = spawnSync(executable, { input, encoding: 'utf8', maxBuffer: 64 * 1024 * 1024 });
  if (run.error) throw run.error;
  if (run.status !== 0) throw new Error(run.stderr.trim() || `nd_runner exited with status ${run.status}.`);
  return JSON.parse(run.stdout);
}
