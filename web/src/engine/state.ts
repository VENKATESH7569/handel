// Mutable game state: a port of handel/engine/state.py.
import type { TradeOffer } from "./actions.js";
import { BOARD_SIZE } from "./board.js";
import { PyRandom } from "./pyrandom.js";

export const BANK = -1;

export enum Phase { JAIL, BUY, MANAGE, RAISE_FUNDS, TRADE_RESPONSE, GAME_OVER }
export enum Stage { TURN_START, ROLL, AFTER_LANDING, JAIL_FORCED_MOVE, MANAGE }

export interface GameConfig {
  starting_cash: number;
  salary: number;
  jail_fine: number;
  max_jail_turns: number;
  max_rounds: number;
  houses: number;
  hotels: number;
  max_manage_actions: number;
  max_trades_per_turn: number;
  max_counters: number;
  auctions: boolean;
}

export const DEFAULT_CONFIG: Readonly<GameConfig> = Object.freeze({
  starting_cash: 1500, salary: 200, jail_fine: 50, max_jail_turns: 3, max_rounds: 150, houses: 32, hotels: 12,
  max_manage_actions: 50, max_trades_per_turn: 1, max_counters: 3, auctions: false,
});

export interface PlayerState {
  seat: number;
  cash: number;
  pos: number;
  in_jail: boolean;
  jail_turns: number;
  jail_cards: number[];
  bankrupt: boolean;
}

export interface Debt { debtor: number; creditor: number; amount: number; reason: string }

export type GameEvent = Record<string, unknown>;

export class GameState {
  config: GameConfig;
  seed: number;
  players: PlayerState[];
  rng: PyRandom;
  owner: number[] = new Array(BOARD_SIZE).fill(BANK);
  houses: number[] = new Array(BOARD_SIZE).fill(0);
  mortgaged: boolean[] = new Array(BOARD_SIZE).fill(false);
  houses_left = 32;
  hotels_left = 12;
  decks: number[][] = [];

  current = 0;
  phase: Phase = Phase.MANAGE;
  stage: Stage = Stage.TURN_START;
  round = 0;
  turn = 0;
  doubles = 0;
  roll_again = false;
  last_roll: [number, number] = [0, 0];
  stored_roll = 0;
  pending_buy = -1;
  debts: Debt[] = [];
  trade: TradeOffer | null = null;
  trades_this_turn = 0;
  trade_id = 0;
  thread: TradeOffer[] = [];
  manage_actions = 0;

  winner = -1;
  end_reason = "";
  bankrupt_order: number[] = [];

  log: GameEvent[] | null = null;
  forced_dice: [number, number][] | null = null;

  constructor(config: GameConfig, seed: number, players: PlayerState[], rng: PyRandom) {
    this.config = config;
    this.seed = seed;
    this.players = players;
    this.rng = rng;
  }

  get num_players(): number { return this.players.length; }

  /** Seat that must act now (-1 if the game is over). */
  get decision_player(): number {
    const ph = this.phase;
    if (ph === Phase.RAISE_FUNDS) return this.debts[0].debtor;
    if (ph === Phase.TRADE_RESPONSE) return this.trade!.responder;
    if (ph === Phase.GAME_OVER) return -1;
    return this.current;
  }

  get counters_used(): number { return Math.max(0, this.thread.length - 1); }

  get is_over(): boolean { return this.phase === Phase.GAME_OVER; }

  active_players(): number[] { return this.players.filter((p) => !p.bankrupt).map((p) => p.seat); }

  clone(): GameState {
    const s = new GameState(this.config, this.seed, this.players.map((p) => ({ ...p, jail_cards: [...p.jail_cards] })),
      this.rng.clone());
    s.owner = [...this.owner];
    s.houses = [...this.houses];
    s.mortgaged = [...this.mortgaged];
    s.houses_left = this.houses_left;
    s.hotels_left = this.hotels_left;
    s.decks = this.decks.map((d) => [...d]);
    s.current = this.current;
    s.phase = this.phase;
    s.stage = this.stage;
    s.round = this.round;
    s.turn = this.turn;
    s.doubles = this.doubles;
    s.roll_again = this.roll_again;
    s.last_roll = [...this.last_roll];
    s.stored_roll = this.stored_roll;
    s.pending_buy = this.pending_buy;
    s.debts = this.debts.map((d) => ({ ...d }));
    s.trade = this.trade;
    s.trades_this_turn = this.trades_this_turn;
    s.trade_id = this.trade_id;
    s.thread = [...this.thread];
    s.manage_actions = this.manage_actions;
    s.winner = this.winner;
    s.end_reason = this.end_reason;
    s.bankrupt_order = [...this.bankrupt_order];
    s.log = this.log === null ? null : [...this.log];
    s.forced_dice = this.forced_dice === null ? null : this.forced_dice.map((d) => [d[0], d[1]]);
    return s;
  }
}
