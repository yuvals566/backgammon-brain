import { onBoard, type Position } from './position.ts';

export const INPUTS = 211;
/** P(win), P(win 2+), P(win 3), P(lose 2+), P(lose 3), for the player about to roll. */
export const OUTPUTS = 5;

export interface Net {
  hidden: number;
  w1: Float32Array;
  b1: Float32Array;
  w2: Float32Array;
  b2: Float32Array;
}

export function newNet(hidden: number): Net {
  const random = (n: number) => Float32Array.from({ length: n }, () => (Math.random() - 0.5) * 0.2);
  return { hidden, w1: random(INPUTS * hidden), b1: random(hidden), w2: random(hidden * OUTPUTS), b2: random(OUTPUTS) };
}

const index = new Int32Array(INPUTS);
const value = new Float32Array(INPUTS);
let active = 0;

function set(i: number, v: number) {
  if (v) {
    index[active] = i;
    value[active++] = v;
  }
}

function encode(p: Position) {
  active = 0;
  let back = -1;
  let theirBack = -1;
  for (let side = 0; side < 2; side++) {
    const at = side * 25;
    const base = side * 98;
    let pips = 0;
    let home = 0;
    for (let i = 0; i < 25; i++) {
      const n = p[at + i]!;
      if (!n) continue;
      pips += n * (i + 1);
      if (side === 0) back = i;
      else theirBack = i;
      if (i === 24) continue;
      set(base + i * 4, 1);
      if (n > 1) set(base + i * 4 + 1, 1);
      if (n > 2) set(base + i * 4 + 2, 1);
      if (n > 3) set(base + i * 4 + 3, (n - 3) / 2);
      if (i < 6 && n > 1) home++;
    }
    set(base + 96, p[at + 24]! / 2);
    set(base + 97, (15 - onBoard(p, at as 0 | 25)) / 15);
    set(196 + side, pips / 167);
    set(199 + side, home / 6);
  }
  // No contact left: the two armies have passed each other.
  if (back + theirBack < 23) {
    set(198, 1);
    return;
  }
  for (let side = 0; side < 2; side++) structure(p, side * 25, 25 - side * 25, 201 + side * 5);
}

/** What matters while the armies can still touch: exposure, walls and anchors. */
function structure(p: Position, me: number, them: number, base: number) {
  let blots = 0;
  let run = 0;
  let prime = 0;
  let anchors = 0;
  let behind = p[me + 24]!;
  for (let i = 0; i < 24; i++) {
    const n = p[me + i]!;
    if (n === 1) blots++;
    run = n > 1 ? run + 1 : 0;
    if (run > prime) prime = run;
    if (i >= 18) {
      behind += n;
      if (n > 1) anchors++;
    }
  }
  if (blots) set(base, hitChance(p, me, them));
  set(base + 1, blots / 4);
  set(base + 2, prime / 6);
  set(base + 3, anchors / 3);
  set(base + 4, behind / 4);
}

const attackers = new Int8Array(25);

/** The share of the 36 rolls with which `them` can hit at least one of `me`'s blots. */
export function hitChance(p: Position, me: number, them: number): number {
  // Attacker squares in my numbering; -1 is their bar, which must move first.
  let count = 0;
  if (p[them + 24]) attackers[count++] = -1;
  else for (let j = 0; j < 24; j++) if (p[them + j]) attackers[count++] = 23 - j;

  const open = (i: number) => p[me + i]! < 2;
  let hits = 0;
  for (let a = 1; a <= 6; a++) {
    for (let b = a; b <= 6; b++) {
      let hit = false;
      for (let t = 0; t < count && !hit; t++) {
        const from = attackers[t]!;
        if (a === b) {
          for (let at = from + a, n = 0; n < 4 && at < 24 && !hit; at += a, n++) {
            if (p[me + at] === 1) hit = true;
            else if (!open(at)) break;
          }
          continue;
        }
        const x = from + a;
        const y = from + b;
        const both = from + a + b;
        hit =
          (x < 24 && p[me + x] === 1) ||
          (y < 24 && p[me + y] === 1) ||
          (both < 24 && p[me + both] === 1 && ((x < 24 && open(x)) || (y < 24 && open(y))));
      }
      if (hit) hits += a === b ? 1 : 2;
    }
  }
  return hits / 36;
}

const sigmoid = (x: number) => 1 / (1 + Math.exp(-x));
let scratch = new Float32Array(0);
const output = new Float32Array(OUTPUTS);

/** The returned array is reused by the next call. */
export function evaluate(net: Net, p: Position): Float32Array {
  const { hidden: h, w1, b1, w2, b2 } = net;
  if (scratch.length !== h) scratch = new Float32Array(h);
  encode(p);
  scratch.set(b1);
  for (let a = 0; a < active; a++) {
    const offset = index[a]! * h;
    const v = value[a]!;
    for (let j = 0; j < h; j++) scratch[j]! += w1[offset + j]! * v;
  }
  for (let j = 0; j < h; j++) scratch[j] = sigmoid(scratch[j]!);
  for (let k = 0; k < OUTPUTS; k++) {
    let sum = b2[k]!;
    for (let j = 0; j < h; j++) sum += scratch[j]! * w2[j * OUTPUTS + k]!;
    output[k] = sigmoid(sum);
  }
  return output;
}

/** One gradient step towards `target` (cross-entropy). */
export function learn(net: Net, p: Position, target: ArrayLike<number>, rate: number) {
  const { hidden: h, w1, b1, w2, b2 } = net;
  const y = evaluate(net, p);
  const error = [0, 1, 2, 3, 4].map((k) => (target[k]! - y[k]!) * rate);
  for (let j = 0; j < h; j++) {
    const a = scratch[j]!;
    let back = 0;
    for (let k = 0; k < OUTPUTS; k++) {
      back += error[k]! * w2[j * OUTPUTS + k]!;
      w2[j * OUTPUTS + k]! += error[k]! * a;
    }
    const delta = back * a * (1 - a);
    b1[j]! += delta;
    for (let i = 0; i < active; i++) w1[index[i]! * h + j]! += delta * value[i]!;
  }
  for (let k = 0; k < OUTPUTS; k++) b2[k]! += error[k]!;
}

/** Expected points. */
export const equity = (o: ArrayLike<number>) => 2 * o[0]! - 1 + o[1]! + o[2]! - o[3]! - o[4]!;

export function serialize(net: Net): { hidden: number; data: string } {
  const all = new Float32Array([...net.w1, ...net.b1, ...net.w2, ...net.b2]);
  let text = '';
  for (const byte of new Uint8Array(all.buffer)) text += String.fromCharCode(byte);
  return { hidden: net.hidden, data: btoa(text) };
}

export function deserialize({ hidden, data }: { hidden: number; data: string }): Net {
  const bytes = Uint8Array.from(atob(data), (c) => c.charCodeAt(0));
  const all = new Float32Array(bytes.buffer);
  let at = 0;
  const take = (n: number) => all.slice(at, (at += n));
  return { hidden, w1: take(INPUTS * hidden), b1: take(hidden), w2: take(hidden * OUTPUTS), b2: take(OUTPUTS) };
}
