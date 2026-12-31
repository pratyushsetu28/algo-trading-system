"""
Technical Indicators Module
Implements 10 key trading factors for Indian stock market
"""
from dataclasses import dataclass
from typing import Dict, Tuple, Optional
from enum import Enum
import pandas as pd
import numpy as np
from loguru import logger

import sys
sys.path.append('..')
from config.settings import indicator_config


class SignalStrength(Enum):
    """Signal strength levels - Simple BUY/SELL/HOLD"""
    BUY = 1
    HOLD = 0
    SELL = -1


@dataclass
class IndicatorResult:
    """Container for indicator calculation result"""
    name: str
    value: float
    signal: SignalStrength
    weight: float = 1.0
    details: Dict = None

    def to_dict(self) -> Dict:
        return {
            "name": self.name,
            "value": self.value,
            "signal": self.signal.name,
            "signal_value": self.signal.value,
            "weight": self.weight,
            "details": self.details or {}
        }


class TechnicalIndicators:
    """
    Technical Analysis Calculator
    Implements 10 key factors for trade decisions
    """

    def __init__(self, config=None):
        self.config = config or indicator_config

    # ============= Factor 1: RSI =============
    def calculate_rsi(self, df: pd.DataFrame, period: int = None) -> IndicatorResult:
        """
        Calculate Relative Strength Index (RSI)

        RSI = 100 - (100 / (1 + RS))
        RS = Average Gain / Average Loss

        Signals:
        - RSI < 30: Oversold (Bullish)
        - RSI > 70: Overbought (Bearish)
        - RSI divergence: Strong signal
        """
        period = period or self.config.rsi_period
        close = df['close']

        delta = close.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()

        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        current_rsi = rsi.iloc[-1]

        # Determine signal - BUY/SELL/HOLD only
        if current_rsi < self.config.rsi_oversold:
            signal = SignalStrength.BUY
        elif current_rsi > self.config.rsi_overbought:
            signal = SignalStrength.SELL
        else:
            signal = SignalStrength.HOLD

        return IndicatorResult(
            name="RSI",
            value=round(current_rsi, 2),
            signal=signal,
            weight=1.2,  # RSI is important
            details={
                "period": period,
                "overbought": self.config.rsi_overbought,
                "oversold": self.config.rsi_oversold,
                "previous_rsi": round(rsi.iloc[-2], 2) if len(rsi) > 1 else None
            }
        )

    # ============= Factor 2: MACD =============
    def calculate_macd(self, df: pd.DataFrame) -> IndicatorResult:
        """
        Calculate MACD (Moving Average Convergence Divergence)

        MACD Line = EMA(12) - EMA(26)
        Signal Line = EMA(9) of MACD Line
        Histogram = MACD Line - Signal Line

        Signals:
        - MACD crosses above signal: Bullish
        - MACD crosses below signal: Bearish
        - Histogram increasing: Momentum building
        """
        close = df['close']

        ema_fast = close.ewm(span=self.config.macd_fast, adjust=False).mean()
        ema_slow = close.ewm(span=self.config.macd_slow, adjust=False).mean()
        macd_line = ema_fast - ema_slow
        signal_line = macd_line.ewm(span=self.config.macd_signal, adjust=False).mean()
        histogram = macd_line - signal_line

        current_macd = macd_line.iloc[-1]
        current_signal = signal_line.iloc[-1]
        current_hist = histogram.iloc[-1]
        prev_hist = histogram.iloc[-2] if len(histogram) > 1 else 0

        # Determine signal
        if current_macd > current_signal:
            if current_hist > prev_hist:
                signal = SignalStrength.BUY
            else:
                signal = SignalStrength.BUY
        elif current_macd < current_signal:
            if current_hist < prev_hist:
                signal = SignalStrength.SELL
            else:
                signal = SignalStrength.SELL
        else:
            signal = SignalStrength.HOLD

        return IndicatorResult(
            name="MACD",
            value=round(current_macd, 2),
            signal=signal,
            weight=1.3,
            details={
                "macd_line": round(current_macd, 2),
                "signal_line": round(current_signal, 2),
                "histogram": round(current_hist, 2),
                "histogram_trend": "increasing" if current_hist > prev_hist else "decreasing"
            }
        )

    # ============= Factor 3: EMA Crossovers =============
    def calculate_ema_crossover(self, df: pd.DataFrame) -> IndicatorResult:
        """
        Calculate EMA Crossovers (9/21/50/200)

        Signals:
        - Price > all EMAs: Strong bullish
        - 9 EMA > 21 EMA > 50 EMA: Bullish alignment
        - Golden Cross (50 crosses 200): Major bullish
        - Death Cross (50 below 200): Major bearish
        """
        close = df['close']
        current_price = close.iloc[-1]

        ema_9 = close.ewm(span=self.config.ema_fast, adjust=False).mean()
        ema_21 = close.ewm(span=self.config.ema_medium, adjust=False).mean()
        ema_50 = close.ewm(span=self.config.ema_slow, adjust=False).mean()
        ema_200 = close.ewm(span=self.config.ema_trend, adjust=False).mean()

        current_ema_9 = ema_9.iloc[-1]
        current_ema_21 = ema_21.iloc[-1]
        current_ema_50 = ema_50.iloc[-1]
        current_ema_200 = ema_200.iloc[-1]

        # Count bullish alignments
        bullish_count = 0
        if current_price > current_ema_9:
            bullish_count += 1
        if current_ema_9 > current_ema_21:
            bullish_count += 1
        if current_ema_21 > current_ema_50:
            bullish_count += 1
        if current_ema_50 > current_ema_200:
            bullish_count += 1  # Golden cross zone

        # Determine signal
        if bullish_count >= 4:
            signal = SignalStrength.BUY
        elif bullish_count >= 3:
            signal = SignalStrength.BUY
        elif bullish_count <= 1:
            signal = SignalStrength.SELL if bullish_count == 0 else SignalStrength.SELL
        else:
            signal = SignalStrength.HOLD

        return IndicatorResult(
            name="EMA_Crossover",
            value=bullish_count,
            signal=signal,
            weight=1.4,  # EMA crossover is very important
            details={
                "price": round(current_price, 2),
                "ema_9": round(current_ema_9, 2),
                "ema_21": round(current_ema_21, 2),
                "ema_50": round(current_ema_50, 2),
                "ema_200": round(current_ema_200, 2),
                "bullish_alignments": bullish_count,
                "above_200_ema": current_price > current_ema_200
            }
        )

    # ============= Factor 4: Bollinger Bands =============
    def calculate_bollinger_bands(self, df: pd.DataFrame) -> IndicatorResult:
        """
        Calculate Bollinger Bands

        Middle Band = SMA(20)
        Upper Band = SMA + (2 * Std)
        Lower Band = SMA - (2 * Std)

        Signals:
        - Price at lower band: Potential reversal up
        - Price at upper band: Potential reversal down
        - Band squeeze: Big move coming
        """
        close = df['close']
        current_price = close.iloc[-1]

        sma = close.rolling(window=self.config.bb_period).mean()
        std = close.rolling(window=self.config.bb_period).std()

        upper_band = sma + (self.config.bb_std * std)
        lower_band = sma - (self.config.bb_std * std)

        current_upper = upper_band.iloc[-1]
        current_lower = lower_band.iloc[-1]
        current_sma = sma.iloc[-1]

        # Calculate band width (squeeze indicator)
        band_width = (current_upper - current_lower) / current_sma
        avg_width = ((upper_band - lower_band) / sma).rolling(20).mean().iloc[-1]

        # Calculate %B (position within bands)
        percent_b = (current_price - current_lower) / (current_upper - current_lower)

        # Determine signal
        if percent_b < 0.2:  # Near lower band
            signal = SignalStrength.BUY
            if percent_b < 0:
                signal = SignalStrength.BUY
        elif percent_b > 0.8:  # Near upper band
            signal = SignalStrength.SELL
            if percent_b > 1:
                signal = SignalStrength.SELL
        else:
            signal = SignalStrength.HOLD

        return IndicatorResult(
            name="Bollinger_Bands",
            value=round(percent_b, 2),
            signal=signal,
            weight=1.0,
            details={
                "upper_band": round(current_upper, 2),
                "middle_band": round(current_sma, 2),
                "lower_band": round(current_lower, 2),
                "percent_b": round(percent_b, 2),
                "band_width": round(band_width, 4),
                "squeeze": band_width < avg_width * 0.8  # Band squeeze
            }
        )

    # ============= Factor 5: ATR (Volatility) =============
    def calculate_atr(self, df: pd.DataFrame) -> IndicatorResult:
        """
        Calculate Average True Range (ATR)

        True Range = max(High-Low, |High-PrevClose|, |Low-PrevClose|)
        ATR = SMA of True Range

        Used for:
        - Stop loss placement
        - Position sizing
        - Volatility assessment
        """
        high = df['high']
        low = df['low']
        close = df['close']

        tr1 = high - low
        tr2 = abs(high - close.shift(1))
        tr3 = abs(low - close.shift(1))

        true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        atr = true_range.rolling(window=self.config.atr_period).mean()

        current_atr = atr.iloc[-1]
        current_price = close.iloc[-1]
        atr_percent = (current_atr / current_price) * 100

        # Average ATR for comparison
        avg_atr = atr.rolling(50).mean().iloc[-1] if len(atr) > 50 else current_atr

        # Determine signal (high volatility = neutral, low = better for entries)
        if current_atr > avg_atr * 1.5:
            signal = SignalStrength.HOLD  # High volatility - be cautious
        elif current_atr < avg_atr * 0.7:
            signal = SignalStrength.BUY  # Low volatility - good for breakouts
        else:
            signal = SignalStrength.HOLD

        return IndicatorResult(
            name="ATR",
            value=round(current_atr, 2),
            signal=signal,
            weight=0.8,
            details={
                "atr": round(current_atr, 2),
                "atr_percent": round(atr_percent, 2),
                "avg_atr": round(avg_atr, 2),
                "volatility": "HIGH" if current_atr > avg_atr * 1.2 else "LOW" if current_atr < avg_atr * 0.8 else "NORMAL",
                "suggested_stop_loss": round(current_atr * 1.5, 2)  # 1.5x ATR for SL
            }
        )

    # ============= Factor 6: Stochastic Oscillator =============
    def calculate_stochastic(self, df: pd.DataFrame) -> IndicatorResult:
        """
        Calculate Stochastic Oscillator

        %K = (Close - Lowest Low) / (Highest High - Lowest Low) * 100
        %D = SMA of %K

        Signals:
        - %K < 20 and crosses above %D: Bullish
        - %K > 80 and crosses below %D: Bearish
        """
        high = df['high']
        low = df['low']
        close = df['close']

        lowest_low = low.rolling(window=self.config.stoch_k).min()
        highest_high = high.rolling(window=self.config.stoch_k).max()

        stoch_k = ((close - lowest_low) / (highest_high - lowest_low)) * 100
        stoch_d = stoch_k.rolling(window=self.config.stoch_d).mean()

        current_k = stoch_k.iloc[-1]
        current_d = stoch_d.iloc[-1]
        prev_k = stoch_k.iloc[-2] if len(stoch_k) > 1 else current_k

        # Determine signal
        if current_k < self.config.stoch_oversold:
            if current_k > prev_k:  # Turning up from oversold
                signal = SignalStrength.BUY
            else:
                signal = SignalStrength.BUY
        elif current_k > self.config.stoch_overbought:
            if current_k < prev_k:  # Turning down from overbought
                signal = SignalStrength.SELL
            else:
                signal = SignalStrength.SELL
        else:
            signal = SignalStrength.HOLD

        return IndicatorResult(
            name="Stochastic",
            value=round(current_k, 2),
            signal=signal,
            weight=1.0,
            details={
                "stoch_k": round(current_k, 2),
                "stoch_d": round(current_d, 2),
                "overbought": self.config.stoch_overbought,
                "oversold": self.config.stoch_oversold,
                "k_above_d": current_k > current_d
            }
        )

    # ============= Factor 7: ADX (Trend Strength) =============
    def calculate_adx(self, df: pd.DataFrame) -> IndicatorResult:
        """
        Calculate Average Directional Index (ADX)

        ADX > 25: Strong trend
        ADX < 20: Weak trend / ranging

        +DI > -DI: Bullish trend
        -DI > +DI: Bearish trend
        """
        high = df['high']
        low = df['low']
        close = df['close']
        period = self.config.adx_period

        # Calculate +DM and -DM
        plus_dm = high.diff()
        minus_dm = -low.diff()

        plus_dm[plus_dm < 0] = 0
        minus_dm[minus_dm < 0] = 0

        # When +DM > -DM, -DM = 0 and vice versa
        plus_dm[(plus_dm <= minus_dm)] = 0
        minus_dm[(minus_dm <= plus_dm)] = 0

        # Calculate TR
        tr1 = high - low
        tr2 = abs(high - close.shift(1))
        tr3 = abs(low - close.shift(1))
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

        # Smoothed values
        atr = tr.rolling(window=period).mean()
        plus_di = 100 * (plus_dm.rolling(window=period).mean() / atr)
        minus_di = 100 * (minus_dm.rolling(window=period).mean() / atr)

        # Calculate DX and ADX
        dx = 100 * abs(plus_di - minus_di) / (plus_di + minus_di)
        adx = dx.rolling(window=period).mean()

        current_adx = adx.iloc[-1]
        current_plus_di = plus_di.iloc[-1]
        current_minus_di = minus_di.iloc[-1]

        # Determine signal
        if current_adx > self.config.adx_strong_trend:
            if current_plus_di > current_minus_di:
                signal = SignalStrength.BUY
            else:
                signal = SignalStrength.SELL
        elif current_adx > 20:
            if current_plus_di > current_minus_di:
                signal = SignalStrength.BUY
            else:
                signal = SignalStrength.SELL
        else:
            signal = SignalStrength.HOLD  # No clear trend

        return IndicatorResult(
            name="ADX",
            value=round(current_adx, 2),
            signal=signal,
            weight=1.1,
            details={
                "adx": round(current_adx, 2),
                "plus_di": round(current_plus_di, 2),
                "minus_di": round(current_minus_di, 2),
                "trend_strength": "STRONG" if current_adx > 25 else "WEAK" if current_adx < 20 else "MODERATE",
                "trend_direction": "BULLISH" if current_plus_di > current_minus_di else "BEARISH"
            }
        )

    # ============= Factor 8: VWAP =============
    def calculate_vwap(self, df: pd.DataFrame) -> IndicatorResult:
        """
        Calculate VWAP (Volume Weighted Average Price)

        VWAP = Cumulative(Price * Volume) / Cumulative(Volume)

        Signals:
        - Price > VWAP: Bullish (institutional buying)
        - Price < VWAP: Bearish (institutional selling)
        """
        if 'volume' not in df.columns:
            return IndicatorResult(
                name="VWAP",
                value=0,
                signal=SignalStrength.HOLD,
                weight=0,
                details={"error": "Volume data not available"}
            )

        typical_price = (df['high'] + df['low'] + df['close']) / 3
        vwap = (typical_price * df['volume']).cumsum() / df['volume'].cumsum()

        current_vwap = vwap.iloc[-1]
        current_price = df['close'].iloc[-1]

        # Calculate distance from VWAP
        vwap_diff_pct = ((current_price - current_vwap) / current_vwap) * 100

        # Determine signal
        if vwap_diff_pct > 1:  # More than 1% above VWAP
            signal = SignalStrength.BUY
            if vwap_diff_pct > 2:
                signal = SignalStrength.BUY
        elif vwap_diff_pct < -1:  # More than 1% below VWAP
            signal = SignalStrength.SELL
            if vwap_diff_pct < -2:
                signal = SignalStrength.SELL
        else:
            signal = SignalStrength.HOLD

        return IndicatorResult(
            name="VWAP",
            value=round(current_vwap, 2),
            signal=signal,
            weight=1.2,  # VWAP important for intraday
            details={
                "vwap": round(current_vwap, 2),
                "current_price": round(current_price, 2),
                "diff_percent": round(vwap_diff_pct, 2),
                "price_position": "ABOVE" if current_price > current_vwap else "BELOW"
            }
        )

    # ============= Factor 9: Volume Analysis =============
    def calculate_volume_analysis(self, df: pd.DataFrame) -> IndicatorResult:
        """
        Analyze volume patterns

        Volume spike + price up: Bullish
        Volume spike + price down: Bearish
        Decreasing volume in trend: Trend weakening
        """
        if 'volume' not in df.columns:
            return IndicatorResult(
                name="Volume",
                value=0,
                signal=SignalStrength.HOLD,
                weight=0,
                details={"error": "Volume data not available"}
            )

        volume = df['volume']
        close = df['close']

        current_volume = volume.iloc[-1]
        avg_volume = volume.rolling(window=self.config.volume_ma_period).mean().iloc[-1]

        # Prevent division by zero when volume data is unavailable (e.g., indices)
        if pd.isna(avg_volume) or avg_volume == 0:
            volume_ratio = 1.0  # Default to neutral ratio
        else:
            volume_ratio = current_volume / avg_volume

        price_change = close.iloc[-1] - close.iloc[-2]
        price_change_pct = (price_change / close.iloc[-2]) * 100

        # OBV (On Balance Volume) trend
        obv = (np.sign(close.diff()) * volume).cumsum()
        obv_trend = obv.iloc[-1] > obv.iloc[-5] if len(obv) > 5 else True

        # Determine signal
        is_volume_spike = volume_ratio > self.config.volume_spike_threshold

        if is_volume_spike:
            if price_change > 0:
                signal = SignalStrength.BUY
            else:
                signal = SignalStrength.SELL
        elif obv_trend and price_change > 0:
            signal = SignalStrength.BUY
        elif not obv_trend and price_change < 0:
            signal = SignalStrength.SELL
        else:
            signal = SignalStrength.HOLD

        return IndicatorResult(
            name="Volume",
            value=round(volume_ratio, 2),
            signal=signal,
            weight=1.1,
            details={
                "current_volume": int(current_volume),
                "avg_volume": int(avg_volume),
                "volume_ratio": round(volume_ratio, 2),
                "is_spike": is_volume_spike,
                "obv_trend": "UP" if obv_trend else "DOWN",
                "price_change_pct": round(price_change_pct, 2)
            }
        )

    # ============= Factor 10: SuperTrend =============
    def calculate_supertrend(self, df: pd.DataFrame) -> IndicatorResult:
        """
        Calculate SuperTrend indicator

        SuperTrend = ATR-based trailing stop
        Price > SuperTrend: Bullish
        Price < SuperTrend: Bearish
        """
        high = df['high']
        low = df['low']
        close = df['close']

        period = self.config.supertrend_period
        multiplier = self.config.supertrend_multiplier

        # Calculate ATR
        tr1 = high - low
        tr2 = abs(high - close.shift(1))
        tr3 = abs(low - close.shift(1))
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        atr = tr.rolling(window=period).mean()

        # Calculate basic bands
        hl2 = (high + low) / 2
        upper_band = hl2 + (multiplier * atr)
        lower_band = hl2 - (multiplier * atr)

        # Initialize SuperTrend
        supertrend = pd.Series(index=df.index, dtype=float)
        direction = pd.Series(index=df.index, dtype=int)

        supertrend.iloc[period] = upper_band.iloc[period]
        direction.iloc[period] = -1

        for i in range(period + 1, len(df)):
            if close.iloc[i] > supertrend.iloc[i-1]:
                supertrend.iloc[i] = max(lower_band.iloc[i], supertrend.iloc[i-1]) if direction.iloc[i-1] == 1 else lower_band.iloc[i]
                direction.iloc[i] = 1
            else:
                supertrend.iloc[i] = min(upper_band.iloc[i], supertrend.iloc[i-1]) if direction.iloc[i-1] == -1 else upper_band.iloc[i]
                direction.iloc[i] = -1

        current_supertrend = supertrend.iloc[-1]
        current_direction = direction.iloc[-1]
        current_price = close.iloc[-1]

        # Determine signal
        if current_direction == 1:
            signal = SignalStrength.BUY
            if current_price > current_supertrend * 1.02:  # 2% above
                signal = SignalStrength.BUY
        else:
            signal = SignalStrength.SELL
            if current_price < current_supertrend * 0.98:  # 2% below
                signal = SignalStrength.SELL

        return IndicatorResult(
            name="SuperTrend",
            value=round(current_supertrend, 2),
            signal=signal,
            weight=1.3,  # SuperTrend is very reliable
            details={
                "supertrend": round(current_supertrend, 2),
                "direction": "BULLISH" if current_direction == 1 else "BEARISH",
                "current_price": round(current_price, 2),
                "distance_pct": round(((current_price - current_supertrend) / current_supertrend) * 100, 2)
            }
        )

    # ============= Combined Analysis =============
    def analyze_all(self, df: pd.DataFrame) -> Dict:
        """
        Run all 10 indicators and provide combined analysis

        Returns:
            Dict with all indicator results and overall signal
        """
        results = {}
        total_score = 0
        total_weight = 0

        # Calculate all indicators
        indicators = [
            self.calculate_rsi(df),
            self.calculate_macd(df),
            self.calculate_ema_crossover(df),
            self.calculate_bollinger_bands(df),
            self.calculate_atr(df),
            self.calculate_stochastic(df),
            self.calculate_adx(df),
            self.calculate_vwap(df),
            self.calculate_volume_analysis(df),
            self.calculate_supertrend(df)
        ]

        for indicator in indicators:
            results[indicator.name] = indicator.to_dict()
            if indicator.weight > 0:
                total_score += indicator.signal.value * indicator.weight
                total_weight += indicator.weight

        # Calculate weighted average score (-2 to +2)
        avg_score = total_score / total_weight if total_weight > 0 else 0

        # Determine overall signal
        # Lowered thresholds for intraday trading (scores typically range -0.5 to +0.5)
        if avg_score >= 0.6:
            overall_signal = "STRONG_BUY"
        elif avg_score >= 0.15:
            overall_signal = "BUY"
        elif avg_score <= -0.6:
            overall_signal = "STRONG_SELL"
        elif avg_score <= -0.15:
            overall_signal = "SELL"
        else:
            overall_signal = "HOLD"

        # Count bullish/bearish signals
        bullish_count = sum(1 for i in indicators if i.signal.value > 0)
        bearish_count = sum(1 for i in indicators if i.signal.value < 0)

        return {
            "indicators": results,
            "summary": {
                "overall_signal": overall_signal,
                "weighted_score": round(avg_score, 2),
                "bullish_indicators": bullish_count,
                "bearish_indicators": bearish_count,
                "neutral_indicators": len(indicators) - bullish_count - bearish_count,
                "confidence": round(abs(avg_score) / 2, 2)  # 0 to 1 scale
            }
        }


# Convenience function
def analyze_stock(df: pd.DataFrame) -> Dict:
    """Quick analysis function"""
    analyzer = TechnicalIndicators()
    return analyzer.analyze_all(df)


if __name__ == "__main__":
    # Test with sample data
    import yfinance as yf

    # Fetch sample data
    print("Fetching RELIANCE data for testing...")
    data = yf.download("RELIANCE.NS", period="6mo", interval="1d")
    data.columns = [c.lower() for c in data.columns]

    analyzer = TechnicalIndicators()
    results = analyzer.analyze_all(data)

    print("\n" + "=" * 60)
    print("TECHNICAL ANALYSIS - RELIANCE")
    print("=" * 60)

    for name, indicator in results["indicators"].items():
        print(f"\n{name}:")
        print(f"  Value: {indicator['value']}")
        print(f"  Signal: {indicator['signal']}")

    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    summary = results["summary"]
    print(f"Overall Signal: {summary['overall_signal']}")
    print(f"Weighted Score: {summary['weighted_score']}")
    print(f"Bullish Indicators: {summary['bullish_indicators']}")
    print(f"Bearish Indicators: {summary['bearish_indicators']}")
    print(f"Confidence: {summary['confidence']:.0%}")
