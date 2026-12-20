// BLAKE2b with an eight-byte digest. Palette signatures in main use this
// digest length as part of BLAKE2's parameter block.
const IV = [
  0x6a09e667f3bcc908n, 0xbb67ae8584caa73bn, 0x3c6ef372fe94f82bn, 0xa54ff53a5f1d36f1n,
  0x510e527fade682d1n, 0x9b05688c2b3e6c1fn, 0x1f83d9abfb41bd6bn, 0x5be0cd19137e2179n,
];
const ORDER = [
  [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
  [14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3],
  [11, 8, 12, 0, 5, 2, 15, 13, 10, 14, 3, 6, 7, 1, 9, 4],
  [7, 9, 3, 1, 13, 12, 11, 14, 2, 6, 5, 10, 4, 0, 15, 8],
  [9, 0, 5, 7, 2, 4, 10, 15, 14, 1, 11, 12, 6, 8, 3, 13],
  [2, 12, 6, 10, 0, 11, 8, 3, 4, 13, 7, 5, 15, 14, 1, 9],
  [12, 5, 1, 15, 14, 13, 4, 10, 0, 7, 6, 3, 9, 2, 8, 11],
  [13, 11, 7, 14, 12, 1, 3, 9, 5, 0, 15, 4, 8, 6, 2, 10],
  [6, 15, 14, 9, 11, 3, 0, 8, 12, 2, 13, 7, 1, 4, 10, 5],
  [10, 2, 8, 4, 7, 6, 1, 5, 15, 11, 9, 14, 3, 12, 13, 0],
];
const MASK = 0xffffffffffffffffn;
const ror = (x, k) => (x >> k) | ((x << (64n - k)) & MASK);

export function paletteSignature(bytes) {
  const state = IV.slice();
  state[0] ^= 0x01010008n;
  for (let start = 0; start < Math.max(bytes.length, 1); start += 128) {
    const end = Math.min(start + 128, bytes.length);
    const block = new Uint8Array(128);
    block.set(bytes.subarray(start, end));
    const view = new DataView(block.buffer);
    const words = Array.from({ length: 16 }, (_, i) => view.getBigUint64(i * 8, true));
    const v = [...state, ...IV];
    v[12] ^= BigInt(end);
    if (end === bytes.length) v[14] ^= MASK;
    function mix(a, b, c, d, x, y) {
      v[a] = (v[a] + v[b] + x) & MASK;
      v[d] = ror(v[d] ^ v[a], 32n);
      v[c] = (v[c] + v[d]) & MASK;
      v[b] = ror(v[b] ^ v[c], 24n);
      v[a] = (v[a] + v[b] + y) & MASK;
      v[d] = ror(v[d] ^ v[a], 16n);
      v[c] = (v[c] + v[d]) & MASK;
      v[b] = ror(v[b] ^ v[c], 63n);
    }
    for (let round = 0; round < 12; round++) {
      const m = ORDER[round % 10].map(i => words[i]);
      for (let j = 0; j < 4; j++) mix(j, j + 4, j + 8, j + 12, m[j * 2], m[j * 2 + 1]);
      for (let j = 0; j < 4; j++) {
        mix(j, (j + 1) % 4 + 4, (j + 2) % 4 + 8, (j + 3) % 4 + 12, m[8 + j * 2], m[9 + j * 2]);
      }
    }
    for (let i = 0; i < 8; i++) state[i] ^= v[i] ^ v[i + 8];
  }
  const hex = state[0].toString(16).padStart(16, "0");
  return hex.match(/../g).reverse().join("");
}
