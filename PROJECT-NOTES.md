# NIFTY/BankNIFTY Algo Trading System

An intelligent algorithmic trading system for Indian F&O markets (NIFTY and BankNIFTY futures) that combines multiple signal sources with strict risk management rules.

## Features

### Signal Sources (4 Pillars)
1. **CPR Strategy** - Central Pivot Range with support/resistance levels
2. **Technical Indicators** - 10 key indicators (RSI, MACD, EMA, Bollinger, ATR, Stochastic, ADX, VWAP, Volume, SuperTrend)
3. **News Sentiment** - Real-time news analysis from Indian financial sources
4. **AI Signal (Ollama)** - Llama 3.1 8B for intelligent trade decisions

### Trading Rules
- **3/4 Rule**: Only enter trades when 3 out of 4 signals agree
- **1 Loss = STOP**: Stop trading for the day after 1 losing trade
- **2 Wins = STOP**: Stop trading after 2 winning trades (book profits)
- **Max 3 trades/day**: Hard limit on daily trades

### Order Execution
- **Bracket Orders**: Entry + Stop Loss + Target in one order
- **Paper Trading**: Test without real money (default)
- **Real Trading**: Zerodha Kite Connect integration
- **Position Monitoring**: Auto tracks SL/Target hits
- **EOD Square-off**: Auto exit at 3:15 PM

### Web Dashboard
- Real-time signal display with 60s auto-refresh
- Pending trade confirmations
- Trade history with P&L tracking
- Interactive charts with CPR overlay

## Project Structure

```
algo_trading_system/
├── config/
│   └── settings.py          # All configuration (trading rules, API keys)
├── dashboard/
│   ├── models.py            # Django models (trades, signals, stats)
│   ├── views.py             # API endpoints and views
│   ├── services.py          # Trading service (signal aggregation)
│   └── templates/           # Web UI templates
├── indicators/
│   ├── cpr.py               # CPR calculation
│   └── technical.py         # 10 technical indicators
├── news/
│   └── sentiment.py         # News fetching and sentiment analysis
├── ai_engine/
│   └── ollama_trader.py     # Ollama AI integration (Llama 3.1 8B)
├── kite_api/
│   └── client.py            # Zerodha Kite API wrapper
├── trading/
│   ├── orchestrator.py      # Main trading orchestrator
│   └── order_executor.py    # Order execution (bracket orders)
├── backtesting/
│   └── backtester.py        # Backtesting engine
├── run_backtest.py          # Backtest runner script
└── manage.py                # Django management
```

## Installation

### 1. Clone and Setup
```bash
cd algo_trading_system
python3 -m venv venv
source venv/bin/activate  # Linux/Mac
pip install -r requirements.txt
```

### 2. Install Ollama (for AI signals)
```bash
# macOS
brew install ollama

# Or download from https://ollama.ai

# Start Ollama service
ollama serve

# Pull the model (in another terminal)
ollama pull llama3.1:8b
```

### 3. Environment Variables
Create `.env` file:
```bash
# Trading Mode
PAPER_TRADE=true  # Set to 'false' for real trading

# Zerodha Kite (for real trading)
KITE_API_KEY=your_api_key
KITE_API_SECRET=your_api_secret
KITE_ACCESS_TOKEN=your_daily_token

# Optional: Anthropic Claude (alternative to Ollama)
ANTHROPIC_API_KEY=your_key
```

### 4. Database Setup
```bash
python3 manage.py migrate
```

### 5. Run the System
```bash
# Start the dashboard
python3 manage.py runserver 8080

# Open http://localhost:8080
```

## Configuration

### Trading Parameters (`config/settings.py`)

```python
# Daily limits
max_losing_trades_per_day: int = 1    # Stop after 1 loss
max_winning_trades_per_day: int = 2   # Stop after 2 wins
max_total_trades_per_day: int = 3     # Max trades

# Risk management
max_loss_per_trade: float = 5000      # Max loss per trade (INR)
max_daily_loss: float = 10000         # Max daily loss
default_stop_loss_points: float = 30  # SL in points
default_target_points: float = 50     # Target in points

# Trading hours
trading_start: str = "09:20"          # After opening volatility
square_off_time: str = "15:20"        # Before close
no_new_trades_after: str = "14:30"    # No new trades
```

### Lot Sizes
- NIFTY: 25 units per lot
- BankNIFTY: 15 units per lot

## Signal Logic

### CPR (Central Pivot Range)
```
Pivot = (High + Low + Close) / 3
BC (Bottom Central) = (High + Low) / 2
TC (Top Central) = (Pivot - BC) + Pivot

BUY: Price breaks above TC
SELL: Price breaks below BC
```

### Technical Indicators (10 Factors)
| # | Indicator | Signal |
|---|-----------|--------|
| 1 | RSI | Overbought/Oversold (70/30) |
| 2 | MACD | Crossover signals |
| 3 | EMA | 9/21/50/200 crossovers |
| 4 | Bollinger Bands | Band breakouts |
| 5 | ATR | Volatility filter |
| 6 | Stochastic | Momentum (80/20) |
| 7 | ADX | Trend strength (>25 = strong) |
| 8 | VWAP | Price vs volume-weighted average |
| 9 | Volume | Spike detection (1.5x average) |
| 10 | SuperTrend | Trend direction |

### AI Signal (Ollama Llama 3.1 8B)
The AI analyzes all available data and provides:
- Signal: BUY/SELL/HOLD
- Confidence: 0-100%
- Entry/Exit prices
- Reasoning

### 3/4 Agreement Rule
```
Signals: [CPR, Technical, News, AI]

If 3+ signals agree on direction:
  → Generate pending trade for confirmation
Else:
  → No trade (insufficient agreement)
```

## Usage

### Web Dashboard
1. Open http://localhost:8080
2. View live signals for NIFTY/BankNIFTY
3. Click "Generate Trade Signal" to create pending trade
4. Review and Approve/Reject trades

### Trade Flow
```
Scanner (60s refresh)
    ↓
Signal Generation (4 sources)
    ↓
3/4 Rule Check
    ↓
Pending Trade Created
    ↓
User Reviews & Approves
    ↓
Bracket Order Placed (Paper/Real)
    ↓
Position Monitor (SL/Target/EOD)
    ↓
Trade Closed → Daily Stats Updated
```

## Backtesting

### Run Backtest
```bash
# Backtest with 60 days of 5-minute data
python3 run_backtest.py --days 60 --interval 5m --instrument NIFTY

# With specific dates
python3 run_backtest.py --start 2024-09-20 --end 2024-11-20 --instrument BANKNIFTY

# Show detailed trades
python3 run_backtest.py --days 30 --show-trades
```

### Backtest Features
- Uses all 4 signal sources (CPR, Technical, News sentiment simulated, AI)
- Applies 3/4 rule for trade entry
- Enforces daily limits (1 loss stop, 2 wins stop, max 3 trades)
- Calculates realistic P&L with slippage and commission

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/live-data/` | GET | Current market data |
| `/api/cpr-signal/` | GET | CPR signal |
| `/api/technical-signal/` | GET | Technical indicators |
| `/api/news-signal/` | GET | News sentiment |
| `/api/claude-signal/` | GET | AI signal (Ollama) |
| `/api/all-signals/` | GET | All signals combined |
| `/api/generate-trade/` | POST | Create pending trade |
| `/api/confirm-trade/<id>/` | POST | Approve/Reject trade |
| `/api/chart-data/` | GET | OHLC candlestick data |

## Real Trading Setup

### Prerequisites
1. Zerodha account with F&O enabled
2. Kite Connect API subscription (₹2000/month)
3. Sufficient margin for F&O trading (~₹1.5L for 1 lot NIFTY futures)

### Steps
1. Get API credentials from https://kite.trade
2. Update `.env`:
   ```
   PAPER_TRADE=false
   KITE_API_KEY=xxx
   KITE_API_SECRET=xxx
   ```
3. Daily login required for access_token (Kite limitation)
4. Run system during market hours (9:15 AM - 3:30 PM IST)

### Order Types
- **Bracket Order**: Entry + SL + Target in one order
- **Product**: MIS (intraday) - auto square-off at 3:20 PM
- **Exchange**: NFO (F&O segment)
- **Symbols**: NIFTY25NOVFUT, BANKNIFTY25NOVFUT

### Important Notes
- Always start with paper trading
- Test thoroughly before real money
- Monitor positions actively
- Bracket orders have SL/Target built-in
- EOD square-off at 3:15 PM for intraday

## Example Output

```
============================================================
TRADE SIGNAL GENERATED
============================================================
Instrument: NIFTY
Type: LONG (Futures)
Entry: 24,500.00
Stop Loss: 24,400.00 (100 pts)
Target: 24,650.00 (150 pts)
Risk:Reward: 1:1.5

Signal Agreement: 3/4
- CPR: BUY (above TC)
- Technical: BUY (7/10 bullish)
- News: NEUTRAL
- AI: BUY (75% confidence)

AI Reasoning:
Price above TC with narrow CPR suggests trending day.
Strong momentum on 5-min chart with volume confirmation.
RSI at 58 with room to move higher.
```

## Risk Disclaimer

⚠️ **IMPORTANT**: This is an experimental trading system. Use at your own risk.

- Past performance does not guarantee future results
- F&O trading involves significant risk of loss
- Only trade with capital you can afford to lose
- The authors are not responsible for any financial losses
- Always do your own research before trading

## Tech Stack

- **Backend**: Django 4.x, Python 3.9+
- **AI**: Ollama (Llama 3.1 8B) - Free, local inference
- **Data**: yfinance (delayed ~15-20 min for indices)
- **Broker**: Zerodha Kite Connect
- **Frontend**: Bootstrap 5, Chart.js
- **Database**: SQLite (default), PostgreSQL supported

## License

MIT License - Use freely but at your own risk.

## Contributing

1. Fork the repository
2. Create feature branch (`git checkout -b feature/amazing-feature`)
3. Commit changes (`git commit -m 'Add amazing feature'`)
4. Push to branch (`git push origin feature/amazing-feature`)
5. Open Pull Request
