"""
CPR (Central Pivot Range) Strategy Module
Calculates CPR levels and generates trading signals
"""
from dataclasses import dataclass
from typing import Dict, Optional, Tuple
from enum import Enum
import pandas as pd
import numpy as np
from loguru import logger

import sys
sys.path.append('..')
from config.settings import cpr_config


class CPRSignal(Enum):
    """CPR Trading Signals - Simple BUY/SELL/HOLD

    Based on professional CPR trading strategy:
    - BUY: Price above TC (Top Central) - bullish breakout
    - SELL: Price below BC (Bottom Central) - bearish breakdown
    - HOLD: Price inside CPR - wait for breakout/breakdown

    Sources:
    - Zerodha Varsity: https://zerodha.com/varsity/chapter/the-central-pivot-range/
    - 5paisa Guide: https://www.5paisa.com/stock-market-guide/stock-share-market/what-is-cpr-in-trading
    """
    BUY = "BUY"
    SELL = "SELL"
    HOLD = "HOLD"


class CPRDayType(Enum):
    """Type of trading day based on CPR width"""
    TRENDING = "TRENDING"      # Narrow CPR - expect big moves
    SIDEWAYS = "SIDEWAYS"      # Wide CPR - range-bound
    NORMAL = "NORMAL"          # Average CPR width


@dataclass
class CPRLevels:
    """Container for all CPR and pivot levels"""
    # Central Pivot Range
    pivot: float
    tc: float  # Top Central
    bc: float  # Bottom Central

    # Support levels
    s1: float
    s2: float
    s3: float

    # Resistance levels
    r1: float
    r2: float
    r3: float

    # CPR characteristics
    cpr_width: float
    cpr_width_pct: float
    day_type: CPRDayType
    is_virgin_cpr: bool = False  # True if yesterday's CPR wasn't tested

    def to_dict(self) -> Dict:
        """Convert to dictionary"""
        return {
            "pivot": self.pivot,
            "tc": self.tc,
            "bc": self.bc,
            "s1": self.s1,
            "s2": self.s2,
            "s3": self.s3,
            "r1": self.r1,
            "r2": self.r2,
            "r3": self.r3,
            "cpr_width": self.cpr_width,
            "cpr_width_pct": self.cpr_width_pct,
            "day_type": self.day_type.value,
            "is_virgin_cpr": self.is_virgin_cpr
        }


class CPRCalculator:
    """
    Central Pivot Range Calculator

    CPR is calculated using previous day's OHLC:
    - Pivot = (High + Low + Close) / 3
    - BC (Bottom Central) = (High + Low) / 2
    - TC (Top Central) = (Pivot - BC) + Pivot = 2 * Pivot - BC

    Support/Resistance levels:
    - S1 = (2 * Pivot) - High
    - R1 = (2 * Pivot) - Low
    - S2 = Pivot - (High - Low)
    - R2 = Pivot + (High - Low)
    - S3 = Low - 2 * (High - Pivot)
    - R3 = High + 2 * (Pivot - Low)
    """

    def __init__(self, config=None):
        self.config = config or cpr_config

    def calculate_cpr(
        self,
        high: float,
        low: float,
        close: float,
        current_price: float = None
    ) -> CPRLevels:
        """
        Calculate CPR levels from previous day's OHLC

        Args:
            high: Previous day's high
            low: Previous day's low
            close: Previous day's close
            current_price: Current price for context

        Returns:
            CPRLevels with all calculated levels
        """
        # Central Pivot Range
        pivot = (high + low + close) / 3
        bc = (high + low) / 2
        tc = (2 * pivot) - bc

        # Ensure TC > BC (swap if needed)
        if tc < bc:
            tc, bc = bc, tc

        # Support levels
        s1 = (2 * pivot) - high
        s2 = pivot - (high - low)
        s3 = low - 2 * (high - pivot)

        # Resistance levels
        r1 = (2 * pivot) - low
        r2 = pivot + (high - low)
        r3 = high + 2 * (pivot - low)

        # CPR width analysis
        cpr_width = abs(tc - bc)
        cpr_width_pct = cpr_width / pivot if pivot > 0 else 0

        # Determine day type based on CPR width
        if cpr_width_pct <= self.config.narrow_cpr_threshold:
            day_type = CPRDayType.TRENDING
        elif cpr_width_pct >= self.config.wide_cpr_threshold:
            day_type = CPRDayType.SIDEWAYS
        else:
            day_type = CPRDayType.NORMAL

        return CPRLevels(
            pivot=round(pivot, 2),
            tc=round(tc, 2),
            bc=round(bc, 2),
            s1=round(s1, 2),
            s2=round(s2, 2),
            s3=round(s3, 2),
            r1=round(r1, 2),
            r2=round(r2, 2),
            r3=round(r3, 2),
            cpr_width=round(cpr_width, 2),
            cpr_width_pct=round(cpr_width_pct, 4),
            day_type=day_type
        )

    def calculate_cpr_from_df(self, df: pd.DataFrame) -> CPRLevels:
        """
        Calculate CPR from a DataFrame with OHLC data
        Uses the last complete candle

        Args:
            df: DataFrame with columns 'high', 'low', 'close'

        Returns:
            CPRLevels
        """
        if df.empty or len(df) < 1:
            raise ValueError("DataFrame must have at least 1 row")

        last_row = df.iloc[-1]
        return self.calculate_cpr(
            high=last_row['high'],
            low=last_row['low'],
            close=last_row['close']
        )

    def get_signal(
        self,
        current_price: float,
        cpr_levels: CPRLevels,
        previous_close: float = None
    ) -> Tuple[CPRSignal, Dict]:
        """
        Generate trading signal based on price position relative to CPR.

        Professional CPR Strategy (based on industry best practices):
        ============================================================

        ENTRY RULES:
        - BUY: Price above TC (Top Central) = Bullish breakout confirmed
        - SELL: Price below BC (Bottom Central) = Bearish breakdown confirmed
        - HOLD: Price inside CPR = Accumulation zone, wait for breakout

        STOP LOSS RULES:
        - BUY trades: Stop loss at BC (Bottom Central) or just below CPR
        - SELL trades: Stop loss at TC (Top Central) or just above CPR
        - On TRENDING days (narrow CPR): Use opposite CPR boundary as SL

        TARGET RULES:
        - BUY targets: R1 (first target), R2 (extended target)
        - SELL targets: S1 (first target), S2 (extended target)

        CPR WIDTH INTERPRETATION:
        - Narrow CPR (<0.3%): Expect TRENDING day - good for breakout trades
        - Wide CPR (>1%): Expect SIDEWAYS day - use range trading or avoid

        VIRGIN CPR RULE:
        - If price didn't touch CPR yesterday, it acts as strong S/R
        - ~40% probability price won't break it

        Sources:
        - Zerodha Varsity: https://zerodha.com/varsity/chapter/the-central-pivot-range/
        - Angel One: https://www.angelone.in/knowledge-center/share-market/what-is-cpr-in-trading

        Args:
            current_price: Current market price
            cpr_levels: Calculated CPR levels
            previous_close: Previous close for gap analysis

        Returns:
            Tuple of (signal, analysis_dict)
        """
        signal = CPRSignal.HOLD
        analysis = {
            "position": "",
            "nearest_support": 0,
            "nearest_resistance": 0,
            "stop_loss": 0,
            "target1": 0,
            "target2": 0,
            "risk_reward": 0,
            "confidence": 0.5,
            "day_type": cpr_levels.day_type.value,
            "cpr_width_pct": cpr_levels.cpr_width_pct,
            "reasoning": []
        }

        tc = cpr_levels.tc
        bc = cpr_levels.bc
        pivot = cpr_levels.pivot

        # Determine price position relative to CPR
        if current_price > tc:
            # ===== BULLISH: Price above Top Central =====
            analysis["position"] = "ABOVE_CPR"
            analysis["nearest_support"] = tc
            analysis["nearest_resistance"] = cpr_levels.r1

            # BUY signal - price has broken above CPR (bullish)
            signal = CPRSignal.BUY

            # Stop Loss: At BC (Bottom Central) for trending days, Pivot for normal
            if cpr_levels.day_type == CPRDayType.TRENDING:
                analysis["stop_loss"] = bc  # Wider SL for trending day momentum
                analysis["reasoning"].append("Narrow CPR = TRENDING day expected")
                analysis["confidence"] = 0.75  # Higher confidence on trending days
            else:
                analysis["stop_loss"] = pivot  # Tighter SL on normal/sideways days
                analysis["confidence"] = 0.6

            # Targets: R1 and R2 resistance levels
            analysis["target1"] = cpr_levels.r1
            analysis["target2"] = cpr_levels.r2

            # Calculate breakout strength (how far above TC)
            breakout_pct = ((current_price - tc) / tc) * 100
            analysis["reasoning"].append(f"Price {breakout_pct:.2f}% above TC ({tc:.2f})")

            # Bonus confidence if price is well above TC (confirmed breakout)
            if breakout_pct > 0.1:  # More than 0.1% above TC
                analysis["confidence"] = min(analysis["confidence"] + 0.1, 0.9)
                analysis["reasoning"].append("Strong breakout confirmation")

        elif current_price < bc:
            # ===== BEARISH: Price below Bottom Central =====
            analysis["position"] = "BELOW_CPR"
            analysis["nearest_support"] = cpr_levels.s1
            analysis["nearest_resistance"] = bc

            # SELL signal - price has broken below CPR (bearish)
            signal = CPRSignal.SELL

            # Stop Loss: At TC (Top Central) for trending days, Pivot for normal
            if cpr_levels.day_type == CPRDayType.TRENDING:
                analysis["stop_loss"] = tc  # Wider SL for trending day momentum
                analysis["reasoning"].append("Narrow CPR = TRENDING day expected")
                analysis["confidence"] = 0.75
            else:
                analysis["stop_loss"] = pivot
                analysis["confidence"] = 0.6

            # Targets: S1 and S2 support levels
            analysis["target1"] = cpr_levels.s1
            analysis["target2"] = cpr_levels.s2

            # Calculate breakdown strength (how far below BC)
            breakdown_pct = ((bc - current_price) / bc) * 100
            analysis["reasoning"].append(f"Price {breakdown_pct:.2f}% below BC ({bc:.2f})")

            # Bonus confidence if price is well below BC (confirmed breakdown)
            if breakdown_pct > 0.1:
                analysis["confidence"] = min(analysis["confidence"] + 0.1, 0.9)
                analysis["reasoning"].append("Strong breakdown confirmation")

        else:
            # ===== NEUTRAL: Price inside CPR range =====
            analysis["position"] = "INSIDE_CPR"
            analysis["nearest_support"] = bc
            analysis["nearest_resistance"] = tc
            signal = CPRSignal.HOLD
            analysis["confidence"] = 0.3  # Low confidence when inside CPR

            # Determine bias based on position within CPR
            if current_price > pivot:
                analysis["reasoning"].append("Inside CPR, above pivot - slight bullish bias")
                analysis["stop_loss"] = bc
                analysis["target1"] = tc
            else:
                analysis["reasoning"].append("Inside CPR, below pivot - slight bearish bias")
                analysis["stop_loss"] = tc
                analysis["target1"] = bc

            # Wide CPR warning - expect sideways action
            if cpr_levels.day_type == CPRDayType.SIDEWAYS:
                analysis["reasoning"].append("Wide CPR = SIDEWAYS day expected - avoid breakout trades")
                analysis["confidence"] = 0.2

        # Calculate risk-reward ratio
        if signal == CPRSignal.BUY:
            risk = current_price - analysis["stop_loss"]
            reward = analysis["target1"] - current_price
            if risk > 0:
                analysis["risk_reward"] = round(reward / risk, 2)
        elif signal == CPRSignal.SELL:
            risk = analysis["stop_loss"] - current_price
            reward = current_price - analysis["target1"]
            if risk > 0:
                analysis["risk_reward"] = round(reward / risk, 2)

        # Gap analysis if previous close provided
        if previous_close:
            gap = ((current_price - previous_close) / previous_close) * 100
            if abs(gap) > 0.5:  # More than 0.5% gap
                gap_type = "GAP_UP" if gap > 0 else "GAP_DOWN"
                analysis["reasoning"].append(f"{gap_type}: {gap:.2f}%")

                # Gap confirmation: gap direction should match signal
                if gap > 0.5 and signal == CPRSignal.BUY:
                    analysis["confidence"] = min(analysis["confidence"] + 0.05, 0.9)
                    analysis["reasoning"].append("Gap UP confirms bullish signal")
                elif gap < -0.5 and signal == CPRSignal.SELL:
                    analysis["confidence"] = min(analysis["confidence"] + 0.05, 0.9)
                    analysis["reasoning"].append("Gap DOWN confirms bearish signal")

        return signal, analysis

    def calculate_intraday_levels(
        self,
        cpr_levels: CPRLevels,
        current_price: float
    ) -> Dict:
        """
        Calculate actionable intraday levels for trading

        Args:
            cpr_levels: CPR levels
            current_price: Current price

        Returns:
            Dict with entry, stop-loss, and target levels
        """
        levels = {
            "buy_entry": None,
            "buy_stop_loss": None,
            "buy_target1": None,
            "buy_target2": None,
            "sell_entry": None,
            "sell_stop_loss": None,
            "sell_target1": None,
            "sell_target2": None
        }

        tc = cpr_levels.tc
        bc = cpr_levels.bc

        # Buy setup: Entry above TC
        levels["buy_entry"] = tc * 1.001  # 0.1% above TC for confirmation
        levels["buy_stop_loss"] = bc  # Stop at BC
        levels["buy_target1"] = cpr_levels.r1
        levels["buy_target2"] = cpr_levels.r2

        # Sell setup: Entry below BC
        levels["sell_entry"] = bc * 0.999  # 0.1% below BC for confirmation
        levels["sell_stop_loss"] = tc  # Stop at TC
        levels["sell_target1"] = cpr_levels.s1
        levels["sell_target2"] = cpr_levels.s2

        return levels

    def check_virgin_cpr(
        self,
        cpr_levels: CPRLevels,
        intraday_data: pd.DataFrame
    ) -> bool:
        """
        Check if CPR is virgin (untested) throughout the day
        Virgin CPR = Strong support/resistance for next day

        Args:
            cpr_levels: Today's CPR levels
            intraday_data: Today's intraday candles

        Returns:
            True if CPR was not tested (virgin)
        """
        if intraday_data.empty:
            return True

        tc = cpr_levels.tc
        bc = cpr_levels.bc

        # Check if any candle touched the CPR range
        for _, candle in intraday_data.iterrows():
            high = candle['high']
            low = candle['low']

            # If price entered CPR range
            if low <= tc and high >= bc:
                return False

        return True


def calculate_weekly_cpr(weekly_df: pd.DataFrame) -> CPRLevels:
    """
    Calculate Weekly CPR for swing trading context

    Args:
        weekly_df: Weekly OHLC data

    Returns:
        Weekly CPR levels
    """
    calculator = CPRCalculator()
    return calculator.calculate_cpr_from_df(weekly_df)


def calculate_monthly_cpr(monthly_df: pd.DataFrame) -> CPRLevels:
    """
    Calculate Monthly CPR for positional context

    Args:
        monthly_df: Monthly OHLC data

    Returns:
        Monthly CPR levels
    """
    calculator = CPRCalculator()
    return calculator.calculate_cpr_from_df(monthly_df)


# Example usage and testing
if __name__ == "__main__":
    # Test CPR calculation
    calculator = CPRCalculator()

    # Sample data (RELIANCE)
    prev_high = 2450.0
    prev_low = 2380.0
    prev_close = 2420.0
    current_price = 2460.0

    cpr = calculator.calculate_cpr(prev_high, prev_low, prev_close, current_price)

    print("=" * 50)
    print("CPR LEVELS")
    print("=" * 50)
    print(f"Top Central (TC): {cpr.tc}")
    print(f"Pivot: {cpr.pivot}")
    print(f"Bottom Central (BC): {cpr.bc}")
    print(f"\nResistance Levels:")
    print(f"  R1: {cpr.r1}")
    print(f"  R2: {cpr.r2}")
    print(f"  R3: {cpr.r3}")
    print(f"\nSupport Levels:")
    print(f"  S1: {cpr.s1}")
    print(f"  S2: {cpr.s2}")
    print(f"  S3: {cpr.s3}")
    print(f"\nCPR Width: {cpr.cpr_width} ({cpr.cpr_width_pct:.2%})")
    print(f"Day Type: {cpr.day_type.value}")

    # Get signal
    signal, analysis = calculator.get_signal(current_price, cpr, prev_close)

    print("\n" + "=" * 50)
    print("TRADING SIGNAL")
    print("=" * 50)
    print(f"Signal: {signal.value}")
    print(f"Position: {analysis['position']}")
    print(f"Stop Loss: {analysis['stop_loss']}")
    print(f"Target 1: {analysis['target1']}")
    print(f"Target 2: {analysis['target2']}")
    print(f"Risk/Reward: {analysis['risk_reward']}")
    print(f"Reasoning: {', '.join(analysis['reasoning'])}")
