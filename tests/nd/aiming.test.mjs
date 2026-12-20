import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import { runWithNd } from '../plugins/nd-engine.mjs';

const modules = Object.fromEntries(['aiming.js', 'images.js', 'project_files.js'].map(name => [
  name, readFileSync(new URL(`../../plugins/studio/lib/${name}`, import.meta.url), 'utf8'),
]));

const entry = `
  import { rasterizeOrthographic, shadeBuffer, downsample2 } from './aiming.js';
  const ctx = { nd: globalThis.__nd };
  definePlugin({run() {
    const positions = new Float32Array([
      -1,-1,-1,  1,-1,-1,  1,1,-1,  -1,1,-1,
      -1,-1,1,  1,-1,1,  1,1,1,  -1,1,1,
    ]);
    const faces = new Uint32Array([
      0,3,2, 0,2,1, 4,5,6, 4,6,7, 0,1,5, 0,5,4,
      3,7,6, 3,6,2, 1,2,6, 1,6,5, 0,4,7, 0,7,3, 4,5,6, 0,0,0,
    ]);
    const uvs = new Float32Array([0,0, 1,0, 1,1, 0,1, -0.2,0.2, 1.2,0, 1.2,1.2, 0,1]);
    const face_cull = new Uint8Array(faces.length / 3).fill(1);
    const face_cutout = new Uint8Array(faces.length / 3);
    face_cutout[2] = face_cutout[3] = 1;
    const face_cutoff = new Float32Array(faces.length / 3).fill(0.5);
    const tex = { width: 2, height: 2, data: new Uint8Array([
      230,80,40,30, 200,228,20,255, 80,130,140,255, 240,20,180,255,
    ]) };
    const scene = {positions, faces, uvs, face_cull, face_cutout, face_cutoff, has_uvs:true, tex};
    const options = { yaw: 25, pitch: 10, center: [0,0,0], orthoScale: 3.2, size: 256 };
    const raster = rasterizeOrthographic(ctx, scene, options);
    const image = shadeBuffer(ctx, raster, scene);
    const clay = shadeBuffer(ctx, raster, scene, { shading: 'clay', wireframe: true });
    return { faces: raster.fid, bary: raster.bary,
             texture: downsample2(ctx, image, 128).data, clay: clay.data };
  }});
`;

test('batched aiming retains coverage, barycentric weights and rendered pixels', () => {
  const { result, buffers } = runWithNd({ ...modules, 'test.js': entry });
  const hashes = Object.fromEntries(Object.entries(result).map(([name, value]) => [
    name, createHash('sha256').update(Buffer.from(buffers[value.$buf])).digest('hex'),
  ]));
  assert.deepEqual(hashes, {
    faces: 'cab930e85b3f7c5349fd74fb05270137b7cdd344605ead95653ad17a5d3478a9',
    bary: '51c5578fc6399590435bc06f7aea50bd405c8a98ae5a5e34a5f4be0d4358b43a',
    texture: '7f2a8b413ffafb2d659262f8969c014385921e983e23eb4ada4540d48fe942be',
    clay: 'c8637f89bbd966bda7d4359f187644e0f89c7202d0fd71cf04c3f24253a38b5e',
  });
});
