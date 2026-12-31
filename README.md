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
  LLM["Optional Ollama / Anthropic"] --> Signals
  Signals --> Dashboard["Django research dashboard"]
  Dashboard --> Paper["Paper-mode review"]
  Paper --> History["Local history + statistics"]
```

[Publication verification](VERIFICATION.md) · [GitHub profile](https://github.com/pratyushsetu28)
