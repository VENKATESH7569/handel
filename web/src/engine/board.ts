// The board: a port of handel/engine/board.py. Prices and rents come from the same formulas,
// with Python's rounding (half to even).

export enum Kind { START, STREET, STATION, UTILITY, TAX, KANS, SKARBIEC, JAIL, REST, GO_TO_JAIL }

export const STATION_GROUP = 8;
export const UTILITY_GROUP = 9;

export interface Group { id: number; name: string; color: string }

export const GROUPS: readonly Group[] = [
  { id: 0, name: "Klei", color: "#2a78d6" },
  { id: 1, name: "Polder", color: "#eb6834" },
  { id: 2, name: "Tulp", color: "#1baf7a" },
  { id: 3, name: "Bursztyn", color: "#eda100" },
  { id: 4, name: "Cegła", color: "#e87ba4" },
  { id: 5, name: "Kaas", color: "#008300" },
  { id: 6, name: "Las", color: "#6250d6" },
  { id: 7, name: "Wisła", color: "#e34948" },
  { id: STATION_GROUP, name: "Stations", color: "#52514e" },
  { id: UTILITY_GROUP, name: "Utilities", color: "#8a8984" },
];

export interface Space {
  index: number;
  name: string;
  kind: Kind;
  country: string;
  group: number;
  price: number;
  /** STREET: rent for 0..5 buildings; STATION: rent for 1..4 stations; UTILITY: dice multipliers. */
  rents: readonly number[];
  houseCost: number;
  tax: number;
  isProperty: boolean;
  mortgageValue: number;
}

const RENT_FACTORS = [0.07, 0.35, 1.0, 2.6, 3.4, 4.2];
const HOUSE_COSTS = [40, 60, 90, 110, 130, 150, 180, 200];
const STATION_PRICE = 180;
const STATION_RENTS = [20, 45, 90, 180];
const UTILITY_PRICE = 140;
const UTILITY_MULTIPLIERS = [5, 12];

/** Python's `round(x)` for a float: nearest integer, ties to even. */
export function pyRound(x: number): number {
  const r = Math.round(x);
  return Math.abs(x - Math.trunc(x)) === 0.5 ? 2 * Math.round(x / 2) : r;
}

const round5 = (x: number): number => 5 * pyRound(x / 5);

export function streetRents(price: number): number[] {
  const base = Math.max(2, pyRound(price * RENT_FACTORS[0]));
  return [base, ...RENT_FACTORS.slice(1).map((f) => round5(price * f))];
}

function space(index: number, name: string, kind: Kind, o: Partial<Space> = {}): Space {
  const s: Space = {
    index, name, kind, country: o.country ?? "", group: o.group ?? -1, price: o.price ?? 0,
    rents: o.rents ?? [], houseCost: o.houseCost ?? 0, tax: o.tax ?? 0,
    isProperty: kind === Kind.STREET || kind === Kind.STATION || kind === Kind.UTILITY, mortgageValue: 0,
  };
  s.mortgageValue = Math.floor(s.price / 2);
  return s;
}
const street = (i: number, name: string, country: string, group: number, price: number) =>
  space(i, name, Kind.STREET, { country, group, price, rents: streetRents(price), houseCost: HOUSE_COSTS[group] });
const station = (i: number, name: string, country: string) =>
  space(i, name, Kind.STATION, { country, group: STATION_GROUP, price: STATION_PRICE, rents: STATION_RENTS });
const utility = (i: number, name: string, country: string) =>
  space(i, name, Kind.UTILITY, { country, group: UTILITY_GROUP, price: UTILITY_PRICE, rents: UTILITY_MULTIPLIERS });

export const BOARD: readonly Space[] = [
  space(0, "Start", Kind.START),
  street(1, "Lelystad", "NL", 0, 60),
  street(2, "Radom", "PL", 0, 80),
  space(3, "Kans", Kind.KANS),
  station(4, "Warszawa Wschodnia", "PL"),
  street(5, "Emmen", "NL", 1, 100),
  space(6, "Skarbiec", Kind.SKARBIEC),
  street(7, "Kielce", "PL", 1, 110),
  street(8, "Apeldoorn", "NL", 1, 130),
  space(9, "Podatek dochodowy", Kind.TAX, { country: "PL", tax: 120 }),
  space(10, "Areszt", Kind.JAIL),
  street(11, "Toruń", "PL", 2, 150),
  street(12, "Groningen", "NL", 2, 160),
  utility(13, "Windpark Flevoland", "NL"),
  street(14, "Lublin", "PL", 2, 180),
  station(15, "Utrecht Centraal", "NL"),
  space(16, "Kans", Kind.KANS),
  street(17, "Maastricht", "NL", 3, 200),
  street(18, "Katowice", "PL", 3, 210),
  street(19, "Eindhoven", "NL", 3, 230),
  space(20, "Rynek", Kind.REST),
  street(21, "Łódź", "PL", 4, 240),
  space(22, "Skarbiec", Kind.SKARBIEC),
  street(23, "Haarlem", "NL", 4, 250),
  street(24, "Szczecin", "PL", 4, 270),
  station(25, "Kraków Główny", "PL"),
  street(26, "Gdańsk", "PL", 5, 280),
  street(27, "Leiden", "NL", 5, 290),
  utility(28, "Wodociągi Wisła", "PL"),
  street(29, "Wrocław", "PL", 5, 310),
  space(30, "Do aresztu", Kind.GO_TO_JAIL),
  street(31, "Den Haag", "NL", 6, 320),
  street(32, "Kraków", "PL", 6, 330),
  space(33, "Kans", Kind.KANS),
  street(34, "Rotterdam", "NL", 6, 350),
  station(35, "Amsterdam Centraal", "NL"),
  space(36, "Skarbiec", Kind.SKARBIEC),
  street(37, "Warszawa", "PL", 7, 380),
  space(38, "Toeristenbelasting", Kind.TAX, { country: "NL", tax: 90 }),
  street(39, "Amsterdam", "NL", 7, 420),
];

export const BOARD_SIZE = BOARD.length;
export const START = 0;
export const JAIL = 10;
export const GO_TO_JAIL = 30;

export const PROPERTY_POSITIONS: readonly number[] = BOARD.filter((s) => s.isProperty).map((s) => s.index);
export const STREET_POSITIONS: readonly number[] = BOARD.filter((s) => s.kind === Kind.STREET).map((s) => s.index);
export const STATION_POSITIONS: readonly number[] = BOARD.filter((s) => s.kind === Kind.STATION).map((s) => s.index);
export const UTILITY_POSITIONS: readonly number[] = BOARD.filter((s) => s.kind === Kind.UTILITY).map((s) => s.index);
export const GROUP_MEMBERS: readonly (readonly number[])[] =
  GROUPS.map((g) => BOARD.filter((s) => s.group === g.id).map((s) => s.index));

/** 10% of the mortgage value, rounded up. */
export const mortgageInterest = (s: Space): number => Math.floor((s.mortgageValue + 9) / 10);
export const unmortgageCost = (s: Space): number => s.mortgageValue + mortgageInterest(s);
