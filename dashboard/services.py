"""
Trading Dashboard Services
===========================
Core services for fetching signals and managing trades.
Uses SHARED signal generator from trading/signals.py (SINGLE SOURCE OF TRUTH)

Signal Sources (3 signals - NO AI):
1. CPR (Central Pivot Range)
2. Technical Indicators (10 indicators)
3. News Sentiment

Trade Rule: 3/3 signals must agree for a trade
"""
import sys
import os
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
import json

# Add parent directory for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from loguru import logger

# Import SHARED signal generator (SINGLE SOURCE OF TRUTH)
from trading.signals import get_signal_generator, SignalGenerator

# Import centralized risk management
from indicators.risk_management import get_risk_calculator


class TradingService:
    """
    Main service for trading operations.
    Uses SHARED signal generator from trading/signals.py for consistency.

    Signal Rule: 3/3 signals must agree for trade execution
    """

    def __init__(self):
        # Use SHARED signal generator (SINGLE SOURCE OF TRUTH)
        self.signal_generator = get_signal_generator()
        self.risk_calculator = get_risk_calculator()
        logger.info("TradingService initialized using SHARED signal generator")

    def get_live_data(self, instrument: str = "NIFTY") -> Dict:
        """
        Fetch live market data using yfinance
        """
        try:
            import yfinance as yf
            import pandas as pd

            symbol_map = {"NIFTY": "^NSEI", "BANKNIFTY": "^NSEBANK"}
            symbol = symbol_map.get(instrument, "^NSEI")

            # Fetch recent data
            data = yf.download(symbol, period="5d", interval="5m", progress=False, auto_adjust=True)

            if data.empty:
                return {"error": "No data available"}

            if isinstance(data.columns, pd.MultiIndex):
                data.columns = data.columns.get_level_values(0)
            data.columns = [str(c).lower() for c in data.columns]

            latest = data.iloc[-1]
            prev_day = data.resample('D').agg({'high': 'max', 'low': 'min', 'close': 'last', 'open': 'first'}).dropna().iloc[-2]

            return {
                "instrument": instrument,
                "timestamp": str(data.index[-1]),
                "ltp": float(latest['close']),
                "open": float(latest['open']),
                "high": float(data.iloc[-60:]['high'].max()) if len(data) >= 60 else float(latest['high']),
                "low": float(data.iloc[-60:]['low'].min()) if len(data) >= 60 else float(latest['low']),
                "prev_close": float(prev_day['close']),
                "prev_high": float(prev_day['high']),
                "prev_low": float(prev_day['low']),
                "change": float(latest['close'] - prev_day['close']),
                "change_pct": float((latest['close'] - prev_day['close']) / prev_day['close'] * 100),
            }
        except Exception as e:
            logger.error(f"Error fetching live data: {e}")
            return {"error": str(e)}

    def get_historical_data(self, instrument: str = "NIFTY", period: str = "60d", interval: str = "5m") -> 'pd.DataFrame':
        """
        Fetch historical data for technical analysis.

        For intraday trading, uses 5-minute interval data by default.
        yfinance limits: 5m data available for max ~60 days
        """
        try:
            import yfinance as yf
            import pandas as pd

            symbol_map = {"NIFTY": "^NSEI", "BANKNIFTY": "^NSEBANK"}
            symbol = symbol_map.get(instrument, "^NSEI")

            # For 5-minute data, yfinance limits to ~60 days
            # Adjust period if needed for intraday intervals
            if interval in ["1m", "2m", "5m", "15m", "30m", "60m", "90m", "1h"]:
                # yfinance limits intraday data to 60 days max
                if period in ["90d", "120d", "180d", "1y"]:
                    period = "60d"
                    logger.debug(f"Adjusted period to 60d for {interval} interval data")

            data = yf.download(symbol, period=period, interval=interval, progress=False, auto_adjust=True)

            if isinstance(data.columns, pd.MultiIndex):
                data.columns = data.columns.get_level_values(0)
            data.columns = [str(c).lower() for c in data.columns]

            logger.debug(f"Fetched {len(data)} bars of {interval} data for {instrument}")
            return data
        except Exception as e:
            logger.error(f"Error fetching historical data: {e}")
            import pandas as pd
            return pd.DataFrame()

    def get_cpr_signal(self, instrument: str = "NIFTY") -> Dict:
        """
        Get CPR signal for instrument using SHARED signal generator
        """
        try:
            live_data = self.get_live_data(instrument)
            if "error" in live_data:
                return {"signal": "NEUTRAL", "error": live_data["error"]}

            # Use SHARED signal generator
            result = self.signal_generator.get_cpr_signal(
                current_price=live_data['ltp'],
                prev_high=live_data['prev_high'],
                prev_low=live_data['prev_low'],
                prev_close=live_data['prev_close']
            )

            return {
                "signal": result.details.get('raw_signal', result.signal),
                "confidence": result.confidence,
                **result.details
            }
        except Exception as e:
            logger.error(f"Error in CPR signal: {e}")
            return {"signal": "NEUTRAL", "error": str(e)}

    def get_technical_signal(self, instrument: str = "NIFTY") -> Dict:
        """
        Get technical indicators signal using SHARED signal generator
        """
        try:
            # Fetch data for technical analysis
            data = self.get_historical_data(instrument, period="60d")

            if len(data) < 50:
                return {"signal": "NEUTRAL", "error": "Insufficient data"}

            # Use SHARED signal generator
            result = self.signal_generator.get_technical_signal(data)

            return {
                "signal": result.details.get('raw_signal', result.signal),
                "score": result.details.get('score', 0),
                "confidence": result.confidence,
                **result.details
            }
        except Exception as e:
            logger.error(f"Error in technical signal: {e}")
            return {"signal": "NEUTRAL", "error": str(e)}

    def get_news_signal(self, instrument: str = "NIFTY") -> Dict:
        """
        Get news sentiment signal using SHARED signal generator
        """
        try:
            # Use SHARED signal generator (live news, no simulation)
            result = self.signal_generator.get_news_signal()

            signal = result.signal
            if signal == 'NEUTRAL':
                signal = 'HOLD'  # UI expects HOLD

            return {
                "signal": signal,
                "confidence": result.confidence,
                **result.details
            }
        except Exception as e:
            logger.error(f"Error in news signal: {e}")
            return {"signal": "HOLD", "error": str(e)}

    def get_combined_signal(self, instrument: str = "NIFTY") -> Dict:
        """
        Get combined signal from CPR, Technical, and News using SHARED signal generator
        Uses 3/3 signal agreement rule
        """
        try:
            # Get live data
            live_data = self.get_live_data(instrument)
            if "error" in live_data:
                return {"signal": "HOLD", "error": live_data["error"]}

            # Get historical data for technical analysis
            hist_data = self.get_historical_data(instrument, period="60d")

            # Get all 3 signals using SHARED signal generator
            cpr_result = self.signal_generator.get_cpr_signal(
                current_price=live_data['ltp'],
                prev_high=live_data['prev_high'],
                prev_low=live_data['prev_low'],
                prev_close=live_data['prev_close']
            )

            tech_result = self.signal_generator.get_technical_signal(hist_data)

            news_result = self.signal_generator.get_news_signal()

            # Get combined signal using SHARED logic
            combined = self.signal_generator.get_combined_signal(
                cpr_signal=cpr_result,
                technical_signal=tech_result,
                news_signal=news_result,
                entry_price=live_data['ltp'],
                instrument=instrument,
                data=hist_data
            )

            return combined

        except Exception as e:
            logger.error(f"Error in combined signal: {e}")
            return {"signal": "HOLD", "error": str(e)}

    def create_pending_trade(self, instrument: str, combined_signal: Dict, min_agreement: int = 3, force: bool = False) -> Dict:
        """
        Create a pending trade for user confirmation
        Enforces 3/3 signal agreement rule (unless force=True for manual override)
        """
        agreement_count = combined_signal.get('agreement_count', 0)
        direction = combined_signal.get('direction', 'NEUTRAL')

        # Enforce minimum agreement (3/3 rule) unless force is True
        if not force and agreement_count < min_agreement:
            return {
                "status": "no_trade",
                "reason": f"Insufficient signal agreement: {agreement_count}/3 (need {min_agreement}/3)",
                "agreement": f"{agreement_count}/3",
                "signals": {
                    "cpr": combined_signal.get('signals', {}).get('cpr', {}).get('signal'),
                    "technical": combined_signal.get('signals', {}).get('technical', {}).get('signal'),
                    "news": combined_signal.get('signals', {}).get('news', {}).get('signal'),
                }
            }

        if combined_signal['signal'] not in ['BUY', 'STRONG_BUY', 'SELL', 'STRONG_SELL']:
            return {"status": "no_trade", "reason": "No clear signal"}

        trade_type = 'LONG' if 'BUY' in combined_signal['signal'] else 'SHORT'

        cpr_details = combined_signal.get('signals', {}).get('cpr', {})
        tech_details = combined_signal.get('signals', {}).get('technical', {})
        news_details = combined_signal.get('signals', {}).get('news', {})

        return {
            "status": "pending",
            "trade": {
                "instrument": instrument,
                "instrument_type": 'FUTURES',
                "trade_type": trade_type,
                "entry_price": combined_signal.get('entry_price', 0),
                "stop_loss": combined_signal.get('stop_loss', 0),
                "target1": combined_signal.get('target1', 0),
                "target2": combined_signal.get('target2', 0),
                "quantity": 25 if instrument == "NIFTY" else 15,  # Updated lot sizes
                "risk_reward": round(combined_signal.get('risk_reward', 1.67), 2),
                "cpr_signal": cpr_details.get('signal', 'NEUTRAL'),
                "cpr_details": cpr_details,
                "technical_signal": tech_details.get('signal', 'NEUTRAL'),
                "technical_score": tech_details.get('score', 0),
                "technical_details": tech_details,
                "news_signal": news_details.get('signal', 'HOLD'),
                "news_sentiment": news_details.get('sentiment_score', 0),
                "news_details": news_details,
                "atr": combined_signal.get('atr'),
                "sl_points": combined_signal.get('sl_points'),
                "target_points": combined_signal.get('target_points'),
            }
        }


# Singleton instance
_trading_service = None

def get_trading_service() -> TradingService:
    global _trading_service
    if _trading_service is None:
        _trading_service = TradingService()
    return _trading_service
