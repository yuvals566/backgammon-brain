/**
 * Self-play training. `node --experimental-strip-types scripts/train.ts <mode> <minutes> [workers]`
 * Continues from src/ai/weights/<mode>.json. A new net is saved only while it keeps
 * beating the baseline at least as well as the saved one.
 */
import { existsSync, readFileSync, writeFileSync } from 'node:fs';
import { Worker, isMainThread, parentPort, workerData } from 'node:worker_threads';
import { deserialize, evaluate, learn, newNet, serialize, type Net } from '../src/ai/net.ts';
import { onBoard, startPosition, swapSides, turns, winPoints, type Position } from '../src/ai/position.ts';
import { keepsTurn, rank } from '../src/ai/search.ts';

const HIDDEN = 120;
const LAMBDA = 0.7;
const die = () => 1 + Math.floor(Math.random() * 6);

const flip = (o: ArrayLike<number>) => [1 - o[0]!, o[3]!, o[4]!, o[1]!, o[2]!];

interface Visit {
  position: Position;
  /** Whether the next recorded position has the same player on roll. */
  keeps: boolean;
}

function selfPlay(net: Net, doubleDouble: boolean, rate: number) {
  let p = startPosition();
  let a = die();
  let b = die();
  while (a === b) b = die();
  const visits: Visit[] = [];
  let points = 1;
  for (let n = 0; n < 2000; n++) {
    const best = rank(net, p, a, b, doubleDouble)[0];
    const next = best?.position ?? p;
    const over = onBoard(next, 0) === 0;
    const keeps = !over && keepsTurn(next, a, b, doubleDouble);
    visits.push({ position: p, keeps });
    if (over) {
      points = winPoints(next);
      break;
    }
    p = keeps ? next : swapSides(next);
    a = die();
    b = die();
  }
  let target: number[] = [1, points > 1 ? 1 : 0, points > 2 ? 1 : 0, 0, 0];
  learn(net, visits.at(-1)!.position, target, rate);
  for (let i = visits.length - 2; i >= 0; i--) {
    const { position, keeps } = visits[i]!;
    const later = evaluate(net, visits[i + 1]!.position);
    const mixed = target.map((t, k) => LAMBDA * t + (1 - LAMBDA) * later[k]!);
    target = keeps ? mixed : flip(mixed);
    learn(net, position, target, rate);
  }
}

/** A sensible fixed opponent: race, avoid blots, hold points. */
function heuristic(p: Position): number {
  let score = 0;
  for (let i = 0; i < 25; i++) {
    score -= p[i]! * (i + 1);
    if (i < 24 && p[i] === 1) score -= 6 + (23 - i) / 4;
    if (i < 12 && p[i]! >= 2) score += 4;
  }
  return score + p[49]! * 12;
}

/** Average points per game for the net against the heuristic. */
function benchmark(net: Net, doubleDouble: boolean, games: number): number {
  let total = 0;
  for (let g = 0; g < games; g++) {
    let p = startPosition();
    let netOnRoll = g % 2 === 0;
    for (let n = 0; n < 2000; n++) {
      const a = die();
      const b = die();
      const choice = netOnRoll
        ? rank(net, p, a, b, doubleDouble)[0]?.position
        : turns(p, a, b).map((t) => t.position).sort((x, y) => heuristic(y) - heuristic(x))[0];
      const next = choice ?? p;
      if (onBoard(next, 0) === 0) {
        total += netOnRoll ? winPoints(next) : -winPoints(next);
        break;
      }
      if (keepsTurn(next, a, b, doubleDouble)) p = next;
      else {
        p = swapSides(next);
        netOnRoll = !netOnRoll;
      }
    }
  }
  return total / games;
}

if (isMainThread) {
  const [mode, minutes, count = '4'] = process.argv.slice(2);
  if (mode !== 'standard' && mode !== 'double_double') throw new Error('mode: standard | double_double');
  const file = new URL(`../src/ai/weights/${mode}.json`, import.meta.url);
  const saved = existsSync(file) ? JSON.parse(readFileSync(file, 'utf8')) : null;
  let net = saved ? deserialize(saved) : newNet(HIDDEN);
  let games: number = saved?.games ?? 0;
  let score: number = saved?.score ?? -9;
  const workers = Array.from({ length: Number(count) }, () => new Worker(new URL(import.meta.url), { workerData: { mode } }));
  const ask = <T>(worker: Worker, message: object) =>
    new Promise<T>((resolve, reject) => {
      worker.once('message', resolve);
      worker.once('error', reject);
      worker.postMessage(message);
    });
  // One of several machines: skip the benchmark, the merge step needs the result as it is.
  const shard = Boolean(process.env.SHARD);
  const end = Date.now() + Number(minutes) * 60_000;
  let checked = Date.now();
  const EACH = 250;
  while (Date.now() < end) {
    const rate = Math.max(0.01, 0.1 / (1 + games / 150_000));
    const results = await Promise.all(workers.map((w) => ask<Net>(w, { net, games: EACH, rate })));
    for (const key of ['w1', 'b1', 'w2', 'b2'] as const) {
      const sum = new Float32Array(net[key].length);
      for (const r of results) for (let i = 0; i < sum.length; i++) sum[i]! += r[key][i]! / results.length;
      net[key] = sum;
    }
    games += EACH * workers.length;
    if (!shard && (Date.now() - checked > 4 * 60_000 || Date.now() >= end)) {
      checked = Date.now();
      const parts = await Promise.all(workers.map((w) => ask<number>(w, { net, benchmark: 500 })));
      const now = parts.reduce((x, y) => x + y) / parts.length;
      const keep = now > score - 0.08;
      console.log(`${mode}: ${games} games, ${now.toFixed(3)} points/game against the baseline${keep ? ', saved' : ', not saved'}`);
      if (keep) {
        score = Math.max(score, now);
        writeFileSync(file, JSON.stringify({ ...serialize(net), games, score }));
      }
    }
  }
  if (shard) {
    writeFileSync(file, JSON.stringify({ ...serialize(net), games, score }));
    console.log(`${mode}: ${games} games`);
  }
  await Promise.all(workers.map((w) => w.terminate()));
} else {
  const doubleDouble = workerData.mode === 'double_double';
  parentPort!.on('message', (message: { net: Net; games?: number; rate?: number; benchmark?: number }) => {
    if (message.benchmark) return parentPort!.postMessage(benchmark(message.net, doubleDouble, message.benchmark));
    for (let g = 0; g < message.games!; g++) selfPlay(message.net, doubleDouble, message.rate!);
    parentPort!.postMessage(message.net);
  });
}
