![Project banner](docs/assets/banner.svg)

# Algo Trading System

Django dashboard, market-data integrations and paper-trading research tools.
The source includes optional order execution; the publication checks **do not**
connect to a broker, run a scanner or execute any trades. Paper mode defaults on.

## Local dashboard setup

Requirements: Python 3.12+ and a virtual environment.

```sh
git clone https://github.com/pratyushsetu28/algo-trading-system.git
cd algo-trading-system
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
python manage.py migrate
python manage.py check
python manage.py runserver 127.0.0.1:8080
```

No owner database, credentials, downloaded market data, logs or historical Git
objects are included. A temporary signing key is generated if DJANGO_SECRET_KEY
is empty; set your own local value for persistent sessions. Secrets belong in
your own ignored .env file. Keep PAPER_TRADE=true for exploration.

The dashboard starts locally, but broker/news/AI features require your own
credentials, subscriptions or local Ollama service. Strategy results have not
been validated for live use. This is a local source release, not a production
trading deployment. See `PROJECT-NOTES.md` for the original design notes, which
may contain outdated provider details and example market assumptions.

## Architecture at a glance

```mermaid
flowchart LR
  Market["Operator-configured data"] --> Signals["Signal aggregation"]
  News["News analysis"] --> Signals
  LLM["Optional Ollama / Anthropic"] -. separate adapter path .-> Dashboard
  Signals --> Dashboard["Django research dashboard"]
  Dashboard --> Paper["Paper-mode review"]
  Paper --> History["Local history + statistics"]
```

[Publication verification](VERIFICATION.md) · [GitHub profile](https://github.com/pratyushsetu28)

## Implementation walkthrough
### Source architecture

The browser dashboard is a Django application. Views call service modules, the shared signal generator combines market/news-derived information, and local models store research trade records. Separate broker/execution modules can perform consequential actions; opening the local dashboard is a narrower operation than starting the scanner or executor.

| Path | Responsibility |
| --- | --- |
| `trading_ui/` | Django project settings and top-level routing |
| `dashboard/` | Views, templates, service integration, models and migrations |
| `trading/signals.py` | Shared CPR, technical and news signal aggregation |
| `indicators/` | CPR calculation, technical indicators and risk calculations |
| `news/` | News retrieval/sentiment integration |
| `ai_engine/ollama_trader.py` | Optional local Ollama / Hugging Face-related adapter code |
| `ai_engine/claude_trader.py` | Optional Anthropic decision adapter |
| `trading/fno_strategies.py` | Derivatives strategy selection structures |
| `trading/order_executor.py`, `kite_api/` | Broker and execution boundaries |
| `backtesting/` | Simulation/research code |
| `run_scanner.py` | Separate market-scanning entry point; not part of the safe local dashboard checks |

### How shared signals are combined

The current shared pipeline has **three** directional sources: CPR (weight 0.40), technical indicators (0.35) and news (0.25). `MIN_AGREEMENT = 3` requires all three to agree on direction before the subsequent strategy-selection logic. Thresholds for technical score, ATR, ADX and RSI are hand-configured heuristics. Signal “confidence” is a score calculated by this code; it is not a statistically calibrated probability of profit.

The repository contains LLM adapters and an `api/claude-signal/` route, but LLM output is **not a fourth input in the active shared `SignalGenerator`**. Older design notes can describe a different architecture. No custom LLM is trained or fine-tuned in this source release.

```mermaid
flowchart TD
  Prices["Configured market data"] --> CPR["CPR source"]
  Prices --> Technical["Technical source"]
  News["Configured news provider"] --> Sentiment["News source"]
  CPR --> Agreement["Shared 3-of-3 directional agreement"]
  Technical --> Agreement
  Sentiment --> Agreement
  Agreement --> Strategy["Risk / strategy heuristics"]
  Strategy --> Review["Dashboard / local paper records"]
  Providers["Optional LLM adapters"] -. separate integration .-> Dashboard["Separate AI route / service paths"]
```

### Local exploration and configuration

The earlier setup starts only Django. Keep `PAPER_TRADE=true`, use a fresh local database, and avoid invoking scanner/execution commands while learning the code. `.env.example` lists blank operator configuration fields. `DJANGO_SECRET_KEY` should be set privately for persistent local sessions. Provider keys belong in your ignored environment; the public source has no owner credentials.

Pages include `/`, `/pending/`, `/history/` and `/trade/<id>/`. API routes include market data and individual/shared signals. Several endpoints can initiate data retrieval or trade actions; inspect the corresponding view/service before calling it. An HTTP 200 at the home page does not establish that market, news, LLM or broker connections are available.

### Verification, research limits and reproducibility

The publication installed dependencies in a fresh Python 3.12 environment, applied Django migrations, passed `manage.py check`, and received HTTP 200 for `GET /` through Django's test client. It did **not** connect to a broker, run a scanner, request LLM output or execute orders. The current test evidence establishes a local dashboard bootstrap, not a strategy result.

For research, record dataset dates, instrument universe, candle completeness, parameter selection, transaction costs, slippage and out-of-sample performance. Repeated tuning on one historical window can overfit. News availability and provider failures can change signals. The code's market assumptions and confidence labels do not establish live profitability or execution safety.

### References

- [Django documentation](https://docs.djangoproject.com/en/5.2/) — web framework used by the published dependency range.
- [Kite Connect](https://kite.trade/docs/connect/v3/) — optional broker integration contract.
- [Ollama API](https://docs.ollama.com/api/introduction) and [Anthropic API](https://platform.claude.com/docs/en/api/overview) — optional provider interfaces; inspect the adapters for current model/configuration assumptions.
- [Zerodha Varsity: Central Pivot Range](https://zerodha.com/varsity/chapter/the-central-pivot-range/) — indicator background.

These are implementation references, not evidence of a novel trading model or benchmark. [CI setup](.github/CI-SETUP.md) describes the inactive workflow example.
