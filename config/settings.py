"""
Configuration settings for the Algo Trading System
CPR Strategy + News Sentiment + Kimi K2 AI
"""
import os
from dataclasses import dataclass, field
from typing import List
from dotenv import load_dotenv

load_dotenv()


@dataclass
class KiteConfig:
    """Zerodha Kite API Configuration"""
    api_key: str = os.getenv("KITE_API_KEY", "")
    api_secret: str = os.getenv("KITE_API_SECRET", "")
    access_token: str = os.getenv("KITE_ACCESS_TOKEN", "")
    redirect_url: str = os.getenv("KITE_REDIRECT_URL", "http://127.0.0.1:5000/callback")


@dataclass
class ClaudeConfig:
    """Claude AI Model Configuration for Trade Decisions"""
    api_key: str = os.getenv("ANTHROPIC_API_KEY", "")
    model: str = "claude-sonnet-4-20250514"  # Fast and capable
    max_tokens: int = 4096
    temperature: float = 0.2  # Low for consistent trading decisions
    # Extended thinking for complex analysis (optional)
    use_extended_thinking: bool = False
    thinking_budget: int = 10000


@dataclass
class CPRConfig:
    """CPR (Central Pivot Range) Strategy Configuration"""
    # CPR calculation uses previous day's OHLC
    # Pivot = (High + Low + Close) / 3
    # BC (Bottom Central) = (High + Low) / 2
    # TC (Top Central) = (Pivot - BC) + Pivot

    # Support levels
    s1_formula: str = "(2 * Pivot) - High"
    s2_formula: str = "Pivot - (High - Low)"
    s3_formula: str = "Low - 2 * (High - Pivot)"

    # Resistance levels
    r1_formula: str = "(2 * Pivot) - Low"
    r2_formula: str = "Pivot + (High - Low)"
    r3_formula: str = "High + 2 * (Pivot - Low)"

    # CPR width threshold (% of price) - narrow CPR = trending day
    narrow_cpr_threshold: float = 0.003  # 0.3%
    wide_cpr_threshold: float = 0.01     # 1%

    # Entry rules
    buy_above_tc: bool = True   # Buy when price breaks above Top Central
    sell_below_bc: bool = True  # Sell when price breaks below Bottom Central

    # Stop loss at opposite CPR level
    use_cpr_stoploss: bool = True


@dataclass
class FnOConfig:
    """Futures & Options Configuration for Nifty and Bank Nifty"""
    # Instruments to trade
    indices: List[str] = field(default_factory=list)

    # Lot sizes (as of 2024)
    nifty_lot_size: int = 25
    banknifty_lot_size: int = 15

    # Margin requirements (approximate %)
    futures_margin_pct: float = 0.12  # ~12% for index futures
    options_margin_pct: float = 0.15  # ~15% for option selling

    # Option strike selection
    otm_strikes: int = 3  # How many OTM strikes to consider
    atm_buffer: float = 50  # Points buffer for ATM selection

    # Expiry preference
    prefer_weekly: bool = True  # Weekly expiry for Nifty/BankNifty
    min_days_to_expiry: int = 0  # 0 = can trade on expiry day
    max_days_to_expiry: int = 7  # Prefer near-term expiry

    def __post_init__(self):
        if not self.indices:
            self.indices = ["NIFTY", "BANKNIFTY"]


@dataclass
class TradingConfig:
    """Trading Parameters for Nifty/BankNifty F&O - Positional Trading with Daily Risk Rules"""
    # Primary instruments - Index F&O only
    instruments: List[str] = field(default_factory=list)

    # Capital and position sizing
    capital: float = 200000  # Starting capital in INR (2 Lakh for F&O)
    max_position_value: float = 100000  # Max value per position
    max_lots_per_trade: int = 2  # Maximum lots per trade

    # CRITICAL: Daily trading limits (your rules)
    max_losing_trades_per_day: int = 1   # Stop after 1 loss - NO MORE TRADING
    max_winning_trades_per_day: int = 2  # Stop after 2 wins - Book profits
    max_total_trades_per_day: int = 3    # Absolute max trades

    # Risk management for F&O - OPTIMIZED FOR PROFITABILITY
    max_loss_per_trade: float = 5000     # Max loss per trade in INR
    max_daily_loss: float = 10000        # Max daily loss - hard stop
    default_stop_loss_points: float = 150  # SL in points (ATR-based, tighter)
    default_target_points: float = 225     # Target = 1.5x SL for achievable R:R
    trailing_stop_points: float = 75      # Trailing SL - lock in 50% of target

    # Partial profit booking
    book_partial_at_pct: float = 0.6      # Book 50% position at 60% of target
    partial_booking_quantity: float = 0.5  # Book half the position
    trail_after_partial: bool = True       # Move SL to breakeven after partial

    # Trading hours (IST) - For positional, only check at market open/close
    market_open: str = "09:15"
    market_close: str = "15:30"
    trading_start: str = "09:15"  # Can enter positions at market open
    square_off_time: str = "15:30"  # Only square off manually or on stop loss
    no_new_trades_after: str = "15:00"  # No new trades in last 30 mins

    # Positional trading parameters - OPTIMIZED
    max_position_hold_days: int = 3  # Shorter holds = less overnight risk
    check_interval_hours: int = 24  # Check positions once per day
    min_adx_for_entry: int = 25      # Stronger trend requirement
    max_cpr_width_pct: float = 0.012  # Only narrow CPR (trending days)

    # Minimum confidence score to execute trade (0-1)
    min_confidence: float = 0.65

    # Signal weights in final decision
    news_weight: float = 0.25
    technical_weight: float = 0.35
    cpr_weight: float = 0.40  # CPR important for positional trend direction

    # Option trading preferences
    prefer_option_buying: bool = True  # Buy options (limited risk)
    option_type_preference: str = "ATM"  # ATM, ITM, OTM

    def __post_init__(self):
        if not self.instruments:
            self.instruments = [
                "NIFTY",      # Nifty 50 Index
                "BANKNIFTY",  # Bank Nifty Index
            ]


@dataclass
class IndicatorConfig:
    """Technical Indicator Parameters - 10 Key Factors"""
    # Factor 1: RSI
    rsi_period: int = 14
    rsi_overbought: float = 70
    rsi_oversold: float = 30

    # Factor 2: MACD
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal: int = 9

    # Factor 3: Moving Averages (EMA crossovers)
    ema_fast: int = 9
    ema_medium: int = 21
    ema_slow: int = 50
    ema_trend: int = 200

    # Factor 4: Bollinger Bands
    bb_period: int = 20
    bb_std: float = 2.0

    # Factor 5: ATR (Volatility)
    atr_period: int = 14

    # Factor 6: Stochastic Oscillator
    stoch_k: int = 14
    stoch_d: int = 3
    stoch_smooth: int = 3
    stoch_overbought: float = 80
    stoch_oversold: float = 20

    # Factor 7: ADX (Trend Strength)
    adx_period: int = 14
    adx_strong_trend: float = 25

    # Factor 8: VWAP
    vwap_enabled: bool = True

    # Factor 9: Volume Analysis
    volume_ma_period: int = 20
    volume_spike_threshold: float = 1.5  # 1.5x average volume

    # Factor 10: SuperTrend
    supertrend_period: int = 10
    supertrend_multiplier: float = 3.0


@dataclass
class NewsConfig:
    """News and Sentiment Configuration"""
    # Indian financial news sources
    sources: List[str] = field(default_factory=list)

    # Sentiment thresholds
    bullish_threshold: float = 0.3
    bearish_threshold: float = -0.3

    # News freshness (hours) - only show recent news for intraday relevance
    max_news_age_hours: int = 10

    # Keywords to track
    positive_keywords: List[str] = field(default_factory=list)
    negative_keywords: List[str] = field(default_factory=list)

    def __post_init__(self):
        if not self.sources:
            self.sources = [
                "https://economictimes.indiatimes.com/markets/rssfeeds/1977021501.cms",
                "https://www.moneycontrol.com/rss/MCtopnews.xml",
                "https://www.livemint.com/rss/markets",
            ]
        if not self.positive_keywords:
            self.positive_keywords = [
                "rally", "surge", "bullish", "upgrade", "buy", "outperform",
                "profit", "growth", "expansion", "dividend", "bonus", "fii buying",
                "dii buying", "breakout", "all-time high", "record high"
            ]
        if not self.negative_keywords:
            self.negative_keywords = [
                "crash", "fall", "bearish", "downgrade", "sell", "underperform",
                "loss", "decline", "contraction", "debt", "default", "fii selling",
                "dii selling", "breakdown", "52-week low", "warning"
            ]


@dataclass
class BacktestConfig:
    """Backtesting Configuration"""
    start_date: str = "2023-01-01"
    end_date: str = "2024-12-31"
    initial_capital: float = 100000
    commission: float = 0.0003  # 0.03% per trade (Zerodha)
    slippage: float = 0.001  # 0.1% slippage assumption
    # Use daily risk rules in backtest
    apply_daily_limits: bool = True


@dataclass
class ExecutionConfig:
    """Order Execution Configuration"""
    # Paper trading mode (True = simulate, False = real money)
    paper_trade: bool = os.getenv("PAPER_TRADE", "true").lower() == "true"

    # Default number of lots per trade
    default_lots: int = 1

    # Order types
    use_bracket_orders: bool = True  # Entry + SL + Target in one
    default_product: str = "NRML"      # NRML = positional (carry forward), MIS = intraday

    # Position monitoring - For positional trading
    monitor_interval_seconds: int = 3600  # Check every hour (3600 seconds)
    eod_squareoff_time: str = "15:15"  # Only auto square-off on expiry day

    # Slippage buffer for limit orders
    slippage_buffer: float = 1.0  # Points (wider for positional)


# Initialize configurations
kite_config = KiteConfig()
claude_config = ClaudeConfig()
cpr_config = CPRConfig()
fno_config = FnOConfig()
trading_config = TradingConfig()
indicator_config = IndicatorConfig()
news_config = NewsConfig()
backtest_config = BacktestConfig()
execution_config = ExecutionConfig()
