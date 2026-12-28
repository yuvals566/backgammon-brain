import { evaluate, equity, type Net } from './net.ts';
import { onBoard, skipsOpponent, swapSides, turns, winPoints, type Position, type Turn } from './position.ts';

export interface Scored extends Turn {
  equity: number;
}

/** True when the mover is on roll again after ending a turn here. */
export const keepsTurn = (p: Position, a: number, b: number, doubleDouble: boolean) =>
  (doubleDouble && a === b) || skipsOpponent(p);

/** What a finished turn is worth to the player who made it. */
export function afterTurn(net: Net, p: Position, keeps: boolean): number {
  if (onBoard(p, 0) === 0) return winPoints(p);
  return keeps ? equity(evaluate(net, p)) : -equity(evaluate(net, swapSides(p)));
}

/** Legal turns, best first, judged by the net alone. */
export function rank(net: Net, start: Position, a: number, b: number, doubleDouble: boolean): Scored[] {
  return turns(start, a, b)
    .map((t) => ({ ...t, equity: afterTurn(net, t.position, keepsTurn(t.position, a, b, doubleDouble)) }))
    .sort((x, y) => y.equity - x.equity);
}

export const ROLLS: [number, number, number][] = [1, 2, 3, 4, 5, 6].flatMap((a) =>
  [1, 2, 3, 4, 5, 6].filter((b) => b >= a).map((b): [number, number, number] => [a, b, a === b ? 1 / 36 : 2 / 36]),
);

/** How a player on roll picks among their ranked replies: chance per reply. */
export type Choose = (before: Position, replies: Scored[]) => number[];
export const bestReply: Choose = (_, replies) => replies.map((_, i) => (i === 0 ? 1 : 0));

/**
 * Value to whoever is on roll at `p`, averaged over all 21 rolls and the replies
 * that player is expected to choose.
 */
export function lookAhead(net: Net, p: Position, doubleDouble: boolean, choose: Choose): number {
  let total = 0;
  for (const [a, b, chance] of ROLLS) {
    const replies = rank(net, p, a, b, doubleDouble);
    if (replies.length === 0) {
      total += chance * afterTurn(net, p, doubleDouble && a === b);
      continue;
    }
    const odds = choose(p, replies);
    total += chance * replies.reduce((sum, r, i) => sum + odds[i]! * r.equity, 0);
  }
  return total;
}

/** The strongest turn: the net's favourites are re-judged one roll deeper. */
export function bestTurn(
  net: Net, start: Position, a: number, b: number, doubleDouble: boolean,
  choose: Choose = bestReply, width = 8,
): Scored | null {
  const ranked = rank(net, start, a, b, doubleDouble);
  if (ranked.length <= 1) return ranked[0] ?? null;
  const deep = ranked
    .slice(0, width)
    .filter((t) => t.equity > ranked[0]!.equity - 0.25)
    .map((t) => {
      if (onBoard(t.position, 0) === 0) return t;
      const keeps = keepsTurn(t.position, a, b, doubleDouble);
      // My own next turn is played at full strength; the player model is for theirs.
      const value = keeps
        ? lookAhead(net, t.position, doubleDouble, bestReply)
        : -lookAhead(net, swapSides(t.position), doubleDouble, choose);
      return { ...t, equity: value };
    });
  return deep.sort((x, y) => y.equity - x.equity)[0]!;
}
