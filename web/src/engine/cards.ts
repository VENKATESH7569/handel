// Card decks: a port of handel/engine/cards.py.
import { Kind } from "./board.js";

export enum Deck { KANS, SKARBIEC }
export const DECK_NAMES = ["KANS", "SKARBIEC"] as const;

export const deckForSpace = (k: Kind): Deck | undefined =>
  k === Kind.KANS ? Deck.KANS : k === Kind.SKARBIEC ? Deck.SKARBIEC : undefined;

export enum Effect {
  ADVANCE_TO, ADVANCE_TO_NEAREST_STATION, ADVANCE_TO_NEAREST_UTILITY, MOVE_BACK, GO_TO_JAIL, JAIL_FREE,
  COLLECT, PAY, PAY_EACH_PLAYER, COLLECT_FROM_EACH_PLAYER, REPAIRS,
}

export interface Card { id: number; deck: Deck; text: string; effect: Effect; a: number; b: number }

type Spec = [string, Effect, number?, number?];

const KANS: Spec[] = [
  ["Morning train to Start. Collect your salary.", Effect.ADVANCE_TO, 0],
  ["Take the night train to Kraków Główny.", Effect.ADVANCE_TO, 25],
  ["Weekend trip to Amsterdam.", Effect.ADVANCE_TO, 39],
  ["Business meeting in Łódź.", Effect.ADVANCE_TO, 21],
  ["Catch the next intercity: go to the nearest station. If owned, pay double rent.", Effect.ADVANCE_TO_NEAREST_STATION, 0],
  ["Missed your stop: go to the nearest station. If owned, pay double rent.", Effect.ADVANCE_TO_NEAREST_STATION, 0],
  ["Power cut: go to the nearest utility. If owned, pay 10x your dice roll.", Effect.ADVANCE_TO_NEAREST_UTILITY, 0],
  ["Wrong turn on the ring road: go back 3 spaces.", Effect.MOVE_BACK, 3],
  ["Caught cycling without lights. Go to the Areszt.", Effect.GO_TO_JAIL, 0],
  ["A friendly notary vouches for you. Leave the Areszt free; keep this card.", Effect.JAIL_FREE, 0],
  ["Your cargo bikes need repairs: pay 25 per house and 100 per hotel.", Effect.REPAIRS, 25, 100],
  ["Speeding on the A2: pay 15.", Effect.PAY, 15],
  ["Elected chair of the city council: pay every player 50.", Effect.PAY_EACH_PLAYER, 50],
  ["Your cheese wins a prize at the Alkmaar market: collect 50.", Effect.COLLECT, 50],
  ["Your building loan matures: collect 150.", Effect.COLLECT, 150],
  ["Sponsor the pierogi festival: pay 40.", Effect.PAY, 40],
];

const SKARBIEC: Spec[] = [
  ["Morning train to Start. Collect your salary.", Effect.ADVANCE_TO, 0],
  ["Tax refund from the Belastingdienst: collect 100.", Effect.COLLECT, 100],
  ["Dentist in Gdańsk: pay 50.", Effect.PAY, 50],
  ["You sold your tulip bulbs at a profit: collect 45.", Effect.COLLECT, 45],
  ["A good lawyer gets you out. Leave the Areszt free; keep this card.", Effect.JAIL_FREE, 0],
  ["Tax audit gone wrong. Go to the Areszt.", Effect.GO_TO_JAIL, 0],
  ["Inheritance from a great-aunt in Zakopane: collect 100.", Effect.COLLECT, 100],
  ["Overpaid your water bill: collect 20.", Effect.COLLECT, 20],
  ["It is your name day (imieniny): collect 10 from every player.", Effect.COLLECT_FROM_EACH_PLAYER, 10],
  ["Your pension fund pays out: collect 100.", Effect.COLLECT, 100],
  ["Canal boat repairs: pay 100.", Effect.PAY, 100],
  ["University fees: pay 50.", Effect.PAY, 50],
  ["Consultancy fee from a stroopwafel bakery: collect 25.", Effect.COLLECT, 25],
  ["Dike maintenance levy: pay 35 per house and 110 per hotel.", Effect.REPAIRS, 35, 110],
  ["Second place at the Elfstedentocht: collect 20.", Effect.COLLECT, 20],
  ["Karaoke night winner in Wrocław: collect 30.", Effect.COLLECT, 30],
];

export const CARDS: readonly Card[] = [
  ...KANS.map(([text, effect, a, b]) => ({ deck: Deck.KANS, text, effect, a: a ?? 0, b: b ?? 0 })),
  ...SKARBIEC.map(([text, effect, a, b]) => ({ deck: Deck.SKARBIEC, text, effect, a: a ?? 0, b: b ?? 0 })),
].map((c, id) => ({ id, ...c }));

export const DECK_CARDS: readonly (readonly number[])[] =
  [Deck.KANS, Deck.SKARBIEC].map((d) => CARDS.filter((c) => c.deck === d).map((c) => c.id));
