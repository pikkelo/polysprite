import test from 'node:test';
import assert from 'node:assert/strict';
import { runWithNd } from '../plugins/nd-engine.mjs';

test('Node executes plugin glue with native ctx.nd and receives typed data', () => {
  const { result, buffers } = runWithNd({
    'glue.js': 'export const scale = (ctx, samples) => ctx.nd.array(samples, "int16").mul(-2);',
    'test.js': `
      import { scale } from './glue.js';
      const nd = globalThis.__nd;
      definePlugin({run(values) {
        const data = scale({nd}, values);
        return { shape:data.shape, data:data.toTyped() };
      }});
    `,
  }, [[1, -2, 300]]);
  assert.deepEqual(result.shape, [3]);
  assert.deepEqual(buffers[result.data.$buf], [254, 255, 4, 0, 168, 253]);
});
