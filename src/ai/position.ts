/**
 * Compact position seen by the player about to move. 0..23 are my points (0 = my
 * ace point, I move towards it), 24 is my bar, 25..48 the opponent's points in
 * their own numbering, 49 their bar. My point i is their point 23 - i.
 */
export type Position = Uint8Array;
/** [from (0..23, or 24 for the bar), die] */
export type Step = [number, number];
export interface Turn {
  position: Position;
  steps: Step[];
}

const OPP = 25;

export function onBoard(p: Position, side: 0 | 25): number {
  let n = 0;
  for (let i = side; i < side + 25; i++) n += p[i]!;
  return n;
}

export function swapSides(p: Position): Position {
  const s = new Uint8Array(50);
  s.set(p.subarray(OPP), 0);
  s.set(p.subarray(0, OPP), OPP);
  return s;
}

function allHome(p: Position): boolean {
  for (let i = 6; i < 25; i++) if (p[i]) return false;
  return true;
}

/** The position after moving one checker, or null when that is illegal. */
function step(p: Position, from: number, die: number): Position | null {
  if (!p[from] || (from !== 24 && p[24])) return null;
  const to = from - die;
  if (to >= 0) {
    const theirs = p[OPP + 23 - to]!;
    if (theirs >= 2) return null;
    const next = p.slice();
    next[from]!--;
    next[to]!++;
    if (theirs === 1) {
      next[OPP + 23 - to] = 0;
      next[OPP + 24]!++;
    }
    return next;
  }
  if (!allHome(p)) return null;
  if (to < -1) for (let i = from + 1; i < 6; i++) if (p[i]) return null;
  const next = p.slice();
  next[from]!--;
  return next;
}

const key = (p: Position) => String.fromCharCode(...p);

/** Every distinct position a whole turn can end in, under the usual must-play rules. */
export function turns(start: Position, a: number, b: number): Turn[] {
  const double = a === b;
  const found = new Map<string, Turn & { used: number; larger: boolean }>();
  const seen = new Set<string>();
  const steps: Step[] = [];
  const larger = Math.max(a, b);
  let most = 0;

  const record = (p: Position, used: number, won: boolean) => {
    const rank = won ? 4 : used;
    const usedLarger = used === 1 && steps[0]![1] === larger;
    if (rank > most) most = rank;
    const k = key(p);
    const old = found.get(k);
    if (!old || rank > old.used) found.set(k, { position: p, steps: steps.slice(), used: rank, larger: usedLarger });
  };

  const walk = (p: Position, dice: number[], highest: number) => {
    let moved = false;
    const die = dice[steps.length];
    if (die !== undefined) {
      for (let from = highest; from >= 0; from--) {
        const next = step(p, from, die);
        if (!next) continue;
        moved = true;
        steps.push([from, die]);
        const won = onBoard(next, 0) === 0;
        if (won) record(next, steps.length, true);
        else {
          // With doubles the order of checkers does not matter, so never go back up.
          const limit = double ? from : 24;
          const k = key(next) + String.fromCharCode(steps.length, limit, die);
          if (!seen.has(k)) {
            seen.add(k);
            walk(next, dice, limit);
          }
        }
        steps.pop();
      }
    }
    if (!moved && steps.length > 0) record(p, steps.length, false);
  };

  walk(start, double ? [a, a, a, a] : [a, b], 24);
  if (!double) {
    seen.clear();
    walk(start, [b, a], 24);
  }

  let result = [...found.values()].filter((t) => t.used >= most || onBoard(t.position, 0) === 0);
  if (!double && most === 1 && result.some((t) => t.larger)) result = result.filter((t) => t.larger);
  return result.map(({ position, steps }) => ({ position, steps }));
}

/** 1, 2 or 3 points for the player who has just borne off everything. */
export function winPoints(p: Position): 1 | 2 | 3 {
  if (onBoard(p, OPP) < 15) return 1;
  for (let j = 18; j < 25; j++) if (p[OPP + j]) return 3;
  return 2;
}

/** A player on the bar facing a closed board cannot move and is skipped. */
export function skipsOpponent(p: Position): boolean {
  if (!p[OPP + 24]) return false;
  for (let i = 0; i < 6; i++) if (p[i]! < 2) return false;
  if (p[24]) for (let j = 0; j < 6; j++) if (p[OPP + j]! < 2) return true;
  return !p[24];
}

export function startPosition(): Position {
  const p = new Uint8Array(50);
  for (const side of [0, OPP]) {
    p[side + 23] = 2;
    p[side + 12] = 5;
    p[side + 7] = 3;
    p[side + 5] = 5;
  }
  return p;
}
