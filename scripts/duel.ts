/** Head to head: `node --experimental-strip-types scripts/duel.ts <mode> <new.json> <old.json> [games]` */
import { readFileSync } from 'node:fs';
import { deserialize } from '../src/ai/net.ts';
import { onBoard, startPosition, swapSides, winPoints } from '../src/ai/position.ts';
import { keepsTurn, rank } from '../src/ai/search.ts';

const [mode, first, second, count = '2000'] = process.argv.slice(2);
const nets = [first!, second!].map((file) => deserialize(JSON.parse(readFileSync(file, 'utf8'))));
const die = () => 1 + Math.floor(Math.random() * 6);
let points = 0;
let wins = 0;
for (let g = 0; g < Number(count); g++) {
  let p = startPosition();
  let side = g % 2;
  for (let n = 0; n < 2000; n++) {
    const a = die();
    const b = die();
    const next = rank(nets[side]!, p, a, b, mode === 'double_double')[0]?.position ?? p;
    if (onBoard(next, 0) === 0) {
      points += side === 0 ? winPoints(next) : -winPoints(next);
      if (side === 0) wins++;
      break;
    }
    if (keepsTurn(next, a, b, mode === 'double_double')) p = next;
    else {
      p = swapSides(next);
      side = 1 - side;
    }
  }
}
console.log(`${mode}: new wins ${((100 * wins) / Number(count)).toFixed(1)}%, ${(points / Number(count)).toFixed(3)} points per game`);
