/**
 * Averages nets trained side by side from the same start.
 * `node --experimental-strip-types scripts/merge.ts <start.json> <out.json> <shard.json>...`
 */
import { readFileSync, writeFileSync } from 'node:fs';
import { deserialize, serialize } from '../src/ai/net.ts';

const [start, out, ...files] = process.argv.slice(2);
if (files.length === 0) throw new Error('no shards to merge');
const read = (file: string) => JSON.parse(readFileSync(file, 'utf8'));
const base = read(start!);
const shards = files.map(read);
const nets = shards.map(deserialize);
const net = deserialize(base);
for (const key of ['w1', 'b1', 'w2', 'b2'] as const) {
  net[key] = net[key].map((_, i) => nets.reduce((sum, n) => sum + n[key][i]!, 0) / nets.length);
}
const games = base.games + shards.reduce((sum, s) => sum + s.games - base.games, 0);
writeFileSync(out!, JSON.stringify({ ...serialize(net), games, score: base.score }));
console.log(`merged ${files.length} shards: ${games} games`);
