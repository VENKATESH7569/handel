# Contributing to Handel

Thanks for taking a look. Bug reports, new bots, configs for other models and viewer fixes are
all welcome. For questions or ideas that aren't a concrete bug or feature yet, use
[Discussions](https://github.com/zorzalabs/handel/discussions).

## Setup

You need Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/zorzalabs/handel && cd handel
uv sync --all-groups      # dev, analysis and rl groups; torch is the big one
```

If you won't touch the RL agent, `uv sync --group dev --group analysis` is enough; the tests in
`tests/rl/` are then skipped.

You don't need an API key for anything except playing real LLM players. The `fake/random` and
`fake/sloppy` models in `configs/offline_demo.toml` stand in for an LLM offline.

## Running the tests

```bash
uv run pytest -m "not slow"     # the fast suite, the same one CI runs
uv run pytest tests/test_bots.py -k lopsided   # one file or one test while you work
uv run pytest                   # everything, including the slow benchmark tests
```

CI runs the fast suite on every push and pull request. Please make sure it passes before you open
a PR, and add a test for anything you fix or add.

To check a viewer change, serve the folder and open it in a browser:

```bash
python3 -m http.server 8765 --directory viewer     # then open http://localhost:8765
python3 scripts/build_pages.py _site               # builds the GitHub Pages site the same way CI does
```

## Code style

There is no formatter or linter in CI, so match the code around you:

* `from __future__ import annotations` at the top of every module, type hints on public
  functions, and a short module docstring that says what the file is for.
* Lines up to about 110 characters.
* The engine, bots and LLM code use only the standard library and `httpx`. numpy and torch belong
  in `src/handel/rl/` only, and `scripts/build_pages.py` must stay standard-library only, because
  CI runs it without installing anything.
* Games must stay deterministic: take randomness from the seeded `random.Random` you are given
  (`self.rng` in a bot), never from the global `random` module or the clock.
* Comments and docstrings explain why, not what. Plain English, no marketing.
* The board is original (Polish and Dutch cities, florins). Don't use the name, places or card
  texts of any commercial board game; a test checks for the best-known name.

Keep pull requests small and focused on one thing. If you're planning something big, open an
issue or a discussion first so we can agree on the approach.

## Adding a bot

Bots live in `src/handel/bots/`. A bot is a class with a `choose` method that gets the game state,
its own seat number and the list of legal actions, and returns one of them:

```python
from handel.bots.base import Bot, raise_funds_action
from handel.engine.actions import Action
from handel.engine.state import GameState, Phase


class CheapskateBot(Bot):
    """Buys only properties that cost 200 fl or less. Never trades."""

    name = "cheapskate"

    def choose(self, s: GameState, player: int, legal: list[Action]) -> Action:
        ...
```

1. Read `simple.py` for the smallest examples and `heuristic.py` for a full one with trading.
   `HeuristicBot` takes constructor arguments (`base_buffer`, `trade`), so a new personality can
   often be a subclass or a different set of arguments rather than a new bot from scratch.
2. Handle every phase: `BUY`, `MANAGE`, `JAIL`, `RAISE_FUNDS` and `TRADE_RESPONSE`.
   `raise_funds_action` and `safe_default` in `base.py` cover the boring ones.
3. Register it in the `BOTS` dict in `src/handel/bots/__init__.py`. The key is the name used in
   configs and on the command line; the value takes a seed and returns a bot.
4. Add tests to `tests/test_bots.py`. `tests/helpers.py` builds small positions
   (`manage_state(owners={...})`), and `win_rate` in `test_bots.py` plays it against other bots.
5. Try it: `uv run handel-sim --bots cheapskate,heuristic,always_buy,random --games 2000`.

## Adding an LLM player

Any model on [OpenRouter](https://openrouter.ai/models) can take a seat without code changes. Put
it in a config:

```toml
[[seats]]
type = "llm"
model = "vendor/model-id"     # the id exactly as OpenRouter lists it
name = "short-name"           # shown in logs, results and the viewer
```

* `configs/openrouter_example.toml` lists every `[llm]` setting with comments. A seat can override
  any of them, for example `json_mode = false` for models that reject `response_format`, or
  `extra = { reasoning = { effort = "low" } }` for reasoning models.
* Add a `[pricing]` entry (USD per million tokens) in case the provider doesn't report a cost.
* Set `budget_eur` in tournament configs. Try one game first
  (`uv run handel-play your_config.toml --seed 1`) and note the cost in a comment at the top of the
  config, like the existing ones.
* Prompt caching is switched on for `anthropic/` models only (`cache_prompt` in the config), since
  most other providers cache automatically.

To support a provider other than OpenRouter, write a client in `src/handel/llm/client.py` with the
same `complete(model, messages, **params) -> Completion` method as `OpenRouterClient` (that is the
whole `LLMClient` protocol), fill in token counts and cost, and raise `LLMError` or
`LLMFatalError` on failures. Test it with `httpx.MockTransport`, as
`tests/test_llm_client_config.py` does; tests must never call a real API.

## Reporting bugs

Use the bug report template. The most useful thing you can include is a command that reproduces
the problem: the config, the seed and the full error output. Games between bots, RL checkpoints and
the `fake/` models are deterministic given a config and a seed, so that's usually enough to see
exactly what you saw.
