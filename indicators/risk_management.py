"""
Risk Management Calculator
===========================
Centralized ATR and SL/Target calculation for the entire trading system.
Single source of truth - used by scanner, backtest, and live trading.

ATR-based Strategy (TIGHTER for Intraday):
- Stop Loss: 1.0x ATR (tighter for intraday trading)
- Target 1: 1.5x ATR (partial exit - P1: 33%)
- Target 2: 2.5x ATR (trailing exit - P2: 33%)
- Risk:Reward = 1:1.5 (initial), can go higher with trailing

Exit Strategy (INTRADAY - All Trades Settle by EOD):
- P1 (33%): Exit at Target 1 or Stop Loss
- P2 (33%): Trail from T1 to T2 or trailing SL
- P3 (34%): Exit at market close (3:20 PM IST)
- ALL trades MUST be closed by 3:20 PM IST (no positional holding)

Market Close: 3:20 PM IST (15:20)
"""
from typing import Dict, Tuple, Optional, List
from dataclasses import dataclass, field
from enum import Enum
import pandas as pd
import numpy as np
from loguru import logger


class ExitMode(Enum):
    """Trade exit modes"""
    INTRADAY = "intraday"      # Exit by 3:20 PM (old behavior)
    POSITIONAL = "positional"  # Hold until SL/Target hit (new default)


@dataclass
class SLTargetConfig:
    """Configuration for SL/Target calculation - ATR-BASED for Intraday Trading

    ATR-Based Intraday Strategy (using 5-minute ATR):
    - SL: 1.25x ATR (~30-45 points for NIFTY)
    - T1: 2.0x ATR (~50-70 points) - Risk:Reward = 1:1.6
    - T2: 3.0x ATR (~75-105 points) - Risk:Reward = 1:2.4

    This adapts dynamically to current market volatility.
    """
    # FIXED POINT-BASED SL/Target (fallback when use_fixed_points=True)
    fixed_sl_nifty: float = 40          # 40 points SL for NIFTY intraday
    fixed_target1_nifty: float = 60     # 60 points T1 (1.5x risk)
    fixed_target2_nifty: float = 100    # 100 points T2 (2.5x risk)
    fixed_sl_banknifty: float = 100     # 100 points SL for BANKNIFTY
    fixed_target1_banknifty: float = 150  # 150 points T1
    fixed_target2_banknifty: float = 250  # 250 points T2

    # ATR multipliers for 5-minute intraday data (BALANCED HIGH RETURNS)
    # 5-min ATR is typically 20-25 points for NIFTY
    #
    # ITERATION 5 - BALANCED HIGH RETURNS STRATEGY:
    # Problem with Iter 4: 1.5x ATR SL (30pts) was too tight - 75% SL exits
    # Solution: Wider SL (2.0x) but higher targets (5.0x) for 1:2.5 R:R
    #
    # - SL: 2.0x ATR - Wide enough to avoid noise (~40 pts)
    # - T1: 5.0x ATR - Risk:Reward = 1:2.5 (100 pts target)
    # - T2: 7.0x ATR - Risk:Reward = 1:3.5 (140 pts for runners)
    #
    # This gives ~40pts SL, ~100pts T1, ~140pts T2 for NIFTY (at 20pt ATR)
    # NO trailing stop - let winners run to full T1
    atr_sl_multiplier: float = 2.0       # SL = 2.0x ATR (~40 pts) - Wide to avoid noise
    atr_target_multiplier: float = 5.0   # T1 = 5.0x ATR (~100 pts), R:R = 1:2.5
    atr_target2_multiplier: float = 7.0  # T2 = 7.0x ATR (~140 pts), R:R = 1:3.5

    # Use ATR-based calculation (adapts to volatility) - RECOMMENDED
    use_fixed_points: bool = False

    # TRAILING STOP LOSS - DISABLED FOR HIGH RETURNS STRATEGY
    # Let winners run to full T1 target instead of early trailing exit
    # This maximizes profit per winning trade (1:3 R:R on T1 hit)
    trailing_enabled: bool = False       # DISABLED - let winners hit full T1
    trailing_activation: float = 3.0     # (Not used when disabled)
    trailing_step: float = 1.0           # (Not used when disabled)

    # 3-Position Exit Configuration (P1, P2, P3)
    partial_exit_enabled: bool = True    # Enable partial exits
    p1_exit_percent: float = 0.33        # P1: Exit 33% at Target 1
    p2_exit_percent: float = 0.33        # P2: Exit 33% at Target 2 or trailing SL
    p3_exit_percent: float = 0.34        # P3: Exit 34% at market close (3:20 PM)
    partial_exit_percent: float = 0.33   # Legacy: for backward compatibility

    # Market Close Time (IST)
    market_close_hour: int = 15          # 3 PM IST
    market_close_minute: int = 20        # 3:20 PM IST

    # Exit Mode (default: INTRADAY - mandatory EOD settlement)
    exit_mode: ExitMode = ExitMode.INTRADAY

    # Minimum SL/Target to prevent tiny values on low volatility days
    min_sl_nifty: float = 20        # Minimum 20 points SL for NIFTY
    min_target_nifty: float = 30    # Minimum 30 points target
    min_sl_banknifty: float = 50    # Minimum 50 points SL for BANKNIFTY
    min_target_banknifty: float = 75

    # Default ATR values when calculation fails (5-min intraday values)
    default_atr_nifty: float = 30       # ~30 points for 5-min ATR
    default_atr_banknifty: float = 80   # ~80 points for 5-min ATR


class RiskManagementCalculator:
    """
    Centralized SL/Target calculation using ATR.

    This is the SINGLE SOURCE OF TRUTH for:
    - ATR calculation
    - Stop Loss calculation
    - Target calculation
    - Risk-Reward ratio

    Used by:
    - run_scanner.py
    - dashboard/services.py
    - run_combined_backtest.py
    - trading/orchestrator.py
    """

    def __init__(self, config: SLTargetConfig = None):
        self.config = config or SLTargetConfig()

    def calculate_atr(
        self,
        instrument: str = "NIFTY",
        period: int = 14,
        data: pd.DataFrame = None
    ) -> float:
        """
        Calculate Average True Range (ATR) using 5-MINUTE INTRADAY data.

        IMPORTANT: This ALWAYS fetches fresh 5-min data for ATR calculation.
        Any passed 'data' parameter is IGNORED to ensure we use intraday data.

        This gives much tighter SL/Target levels suitable for intraday trading
        compared to daily ATR (~30-45 pts vs ~190 pts).

        Args:
            instrument: "NIFTY" or "BANKNIFTY"
            period: ATR period (default 14 bars of 5-min data)
            data: IGNORED - always fetches fresh 5-min data

        Returns:
            ATR value in points (typically 25-45 points for 5-min data)
        """
        try:
            # ALWAYS fetch fresh 5-MINUTE INTRADAY data from yfinance
            # Ignore any passed data to ensure we use intraday (not daily) data
            import yfinance as yf

            symbol_map = {"NIFTY": "^NSEI", "BANKNIFTY": "^NSEBANK"}
            symbol = symbol_map.get(instrument, "^NSEI")

            # Fetch 5-min intraday data (last 2 days for tighter ATR)
            logger.debug(f"Fetching 5-min ATR data for {instrument}...")
            intraday_data = yf.download(symbol, period="3d", interval="5m", progress=False, auto_adjust=True)

            if intraday_data.empty or len(intraday_data) < period:
                logger.warning(f"Insufficient 5-min data for {instrument}, using default ATR")
                return self._get_default_atr(instrument)

            data = intraday_data

            # Flatten columns if MultiIndex (yfinance issue)
            if isinstance(data.columns, pd.MultiIndex):
                data.columns = data.columns.get_level_values(0)
            data.columns = [str(c).lower() for c in data.columns]

            # Calculate True Range
            high = data['high']
            low = data['low']
            prev_close = data['close'].shift(1)

            # True Range = max(H-L, |H-Pc|, |L-Pc|)
            tr1 = high - low
            tr2 = abs(high - prev_close)
            tr3 = abs(low - prev_close)

            true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

            # ATR = Rolling mean of True Range
            atr = true_range.rolling(window=period).mean().iloc[-1]

            if pd.isna(atr) or atr <= 0:
                return self._get_default_atr(instrument)

            return round(float(atr), 2)

        except Exception as e:
            logger.warning(f"Error calculating ATR for {instrument}: {e}")
            return self._get_default_atr(instrument)

    def _get_default_atr(self, instrument: str) -> float:
        """Get default ATR value when calculation fails"""
        if instrument == "BANKNIFTY":
            return self.config.default_atr_banknifty
        return self.config.default_atr_nifty

    def _get_min_sl(self, instrument: str) -> float:
        """Get minimum SL points for instrument"""
        if instrument == "BANKNIFTY":
            return self.config.min_sl_banknifty
        return self.config.min_sl_nifty

    def _get_min_target(self, instrument: str) -> float:
        """Get minimum target points for instrument"""
        if instrument == "BANKNIFTY":
            return self.config.min_target_banknifty
        return self.config.min_target_nifty

    def calculate_sl_target(
        self,
        entry_price: float,
        direction: str,  # 'BUY' or 'SELL'
        instrument: str = "NIFTY",
        atr: float = None,
        data: pd.DataFrame = None
    ) -> Dict:
        """
        Calculate Stop Loss and Target levels.

        Uses FIXED POINTS for intraday trading (default) or ATR-based calculation.

        Fixed Point Levels (Intraday):
        - NIFTY: SL=40pts, T1=60pts, T2=100pts
        - BANKNIFTY: SL=100pts, T1=150pts, T2=250pts

        Args:
            entry_price: Entry price for the trade
            direction: 'BUY' for long, 'SELL' for short
            instrument: "NIFTY" or "BANKNIFTY"
            atr: Pre-calculated ATR. If None, calculates automatically.
            data: Optional DataFrame for ATR calculation.

        Returns:
            Dict with sl_points, target_points, stop_loss, target1, target2,
            risk_reward, trailing config, partial exit config
        """
        # Calculate ATR (still needed for trailing SL calculations)
        if atr is None:
            atr = self.calculate_atr(instrument, data=data)

        # Use FIXED POINTS for intraday trading (tighter, more practical levels)
        if self.config.use_fixed_points:
            if instrument == "BANKNIFTY":
                sl_points = self.config.fixed_sl_banknifty          # 100 pts
                target1_points = self.config.fixed_target1_banknifty  # 150 pts
                target2_points = self.config.fixed_target2_banknifty  # 250 pts
            else:  # NIFTY
                sl_points = self.config.fixed_sl_nifty              # 40 pts
                target1_points = self.config.fixed_target1_nifty      # 60 pts
                target2_points = self.config.fixed_target2_nifty      # 100 pts

            logger.debug(f"Using FIXED points for {instrument}: SL={sl_points}, T1={target1_points}, T2={target2_points}")
        else:
            # ATR-based calculation (for positional/swing trades)
            sl_points = round(atr * self.config.atr_sl_multiplier)
            target1_points = round(atr * self.config.atr_target_multiplier)
            target2_points = round(atr * self.config.atr_target2_multiplier)

            # Enforce minimum values
            sl_points = max(sl_points, self._get_min_sl(instrument))
            target1_points = max(target1_points, self._get_min_target(instrument))

        # Calculate actual SL and Target prices based on direction
        is_long = 'BUY' in direction.upper()

        if is_long:
            stop_loss = round(entry_price - sl_points, 2)
            target1 = round(entry_price + target1_points, 2)
            target2 = round(entry_price + target2_points, 2)
            # Trailing activation price (1x ATR profit)
            trail_activation_price = round(entry_price + (atr * self.config.trailing_activation), 2)
        else:
            stop_loss = round(entry_price + sl_points, 2)
            target1 = round(entry_price - target1_points, 2)
            target2 = round(entry_price - target2_points, 2)
            # Trailing activation price (1x ATR profit)
            trail_activation_price = round(entry_price - (atr * self.config.trailing_activation), 2)

        # Risk-Reward ratio (initial)
        risk_reward = target1_points / sl_points if sl_points > 0 else 1.67

        # Trailing step in points
        trailing_step_points = round(atr * self.config.trailing_step, 2)

        return {
            'atr': atr,
            'sl_points': sl_points,
            'target_points': target1_points,  # For backward compatibility
            'target1_points': target1_points,
            'target2_points': target2_points,
            'stop_loss': stop_loss,
            'target1': target1,
            'target2': target2,
            'risk_reward': round(risk_reward, 2),
            'direction': 'LONG' if is_long else 'SHORT',
            # Trailing SL configuration
            'trailing_enabled': self.config.trailing_enabled,
            'trailing_activation_price': trail_activation_price,
            'trailing_step_points': trailing_step_points,
            # Partial exit configuration
            'partial_exit_enabled': self.config.partial_exit_enabled,
            'partial_exit_percent': self.config.partial_exit_percent,
            # Exit mode
            'exit_mode': self.config.exit_mode.value,
        }

    def calculate_trailing_sl(
        self,
        entry_price: float,
        current_price: float,
        current_sl: float,
        direction: str,
        atr: float,
        highest_price: float = None,  # Highest price since entry (for LONG)
        lowest_price: float = None,   # Lowest price since entry (for SHORT)
    ) -> Dict:
        """
        Calculate new trailing stop loss based on price movement.

        The trailing SL moves in steps when price moves favorably:
        - For LONG: Trail SL up when price makes new highs
        - For SHORT: Trail SL down when price makes new lows

        Args:
            entry_price: Original entry price
            current_price: Current market price
            current_sl: Current stop loss price
            direction: 'BUY'/'LONG' or 'SELL'/'SHORT'
            atr: ATR value for step calculation
            highest_price: Highest price since entry (for LONG trades)
            lowest_price: Lowest price since entry (for SHORT trades)

        Returns:
            Dict with new_sl, sl_updated, profit_locked
        """
        is_long = 'BUY' in direction.upper() or 'LONG' in direction.upper()
        trailing_step = round(atr * self.config.trailing_step, 2)
        activation_distance = round(atr * self.config.trailing_activation, 2)

        # Track price for trailing
        if is_long:
            track_price = highest_price if highest_price else current_price
            profit_from_entry = track_price - entry_price

            # Check if trailing should activate (1x ATR profit)
            if profit_from_entry < activation_distance:
                return {
                    'new_sl': current_sl,
                    'sl_updated': False,
                    'profit_locked': 0,
                    'trailing_active': False,
                }

            # Calculate new trailing SL
            # SL trails below the highest price by SL distance (1.5x ATR)
            sl_distance = round(atr * self.config.atr_sl_multiplier, 2)
            potential_new_sl = round(track_price - sl_distance, 2)

            # Only move SL up, never down
            if potential_new_sl > current_sl:
                new_sl = potential_new_sl
                profit_locked = new_sl - entry_price
                return {
                    'new_sl': new_sl,
                    'sl_updated': True,
                    'profit_locked': round(profit_locked, 2),
                    'trailing_active': True,
                }
        else:
            # SHORT position
            track_price = lowest_price if lowest_price else current_price
            profit_from_entry = entry_price - track_price

            # Check if trailing should activate
            if profit_from_entry < activation_distance:
                return {
                    'new_sl': current_sl,
                    'sl_updated': False,
                    'profit_locked': 0,
                    'trailing_active': False,
                }

            # Calculate new trailing SL
            sl_distance = round(atr * self.config.atr_sl_multiplier, 2)
            potential_new_sl = round(track_price + sl_distance, 2)

            # Only move SL down, never up
            if potential_new_sl < current_sl:
                new_sl = potential_new_sl
                profit_locked = entry_price - new_sl
                return {
                    'new_sl': new_sl,
                    'sl_updated': True,
                    'profit_locked': round(profit_locked, 2),
                    'trailing_active': True,
                }

        return {
            'new_sl': current_sl,
            'sl_updated': False,
            'profit_locked': max(0, (current_sl - entry_price) if is_long else (entry_price - current_sl)),
            'trailing_active': True,
        }

    def simulate_trade_exit(
        self,
        entry_price: float,
        direction: str,
        stop_loss: float,
        target1: float,
        target2: float,
        atr: float,
        candle_data: pd.Series,  # Single candle with open, high, low, close
    ) -> Dict:
        """
        Simulate trade exit for a single candle with partial exit and trailing SL.
        Used by backtest to determine exit price and reason.

        IMPROVED: When T1 and T2 are both hit in the same candle, P2 now gets
        a trailing SL exit instead of T2, since realistically the price would
        retrace after hitting T1 before continuing to T2 (or hit trailing SL).

        Returns:
            Dict with exit info for both partial positions
        """
        is_long = 'BUY' in direction.upper() or 'LONG' in direction.upper()

        high = candle_data['high']
        low = candle_data['low']
        close = candle_data['close']
        open_price = candle_data['open']

        result = {
            'position1_exit': None,  # 50% at T1 or SL
            'position1_exit_price': None,
            'position1_exit_reason': None,
            'position2_exit': None,  # Remaining 50% trails
            'position2_exit_price': None,
            'position2_exit_reason': None,
        }

        if is_long:
            # Check SL first (worst case)
            if low <= stop_loss:
                # Both positions exit at SL
                result['position1_exit'] = True
                result['position1_exit_price'] = stop_loss
                result['position1_exit_reason'] = 'STOP_LOSS'
                result['position2_exit'] = True
                result['position2_exit_price'] = stop_loss
                result['position2_exit_reason'] = 'STOP_LOSS'
            # Check T1 for partial exit
            elif high >= target1:
                result['position1_exit'] = True
                result['position1_exit_price'] = target1
                result['position1_exit_reason'] = 'TARGET_1_PARTIAL'

                # Position 2: Check if T2 also hit in same candle
                if high >= target2:
                    # IMPROVED: When both T1 and T2 hit same candle, simulate trailing
                    # P2 likely exits at trailing SL (1.5x ATR below T1) or T2
                    # Estimate based on close price relative to targets
                    trailing_sl_after_t1 = target1 - (1.5 * atr)

                    # If close is above T2, P2 got T2
                    if close >= target2:
                        result['position2_exit'] = True
                        result['position2_exit_price'] = target2
                        result['position2_exit_reason'] = 'TARGET_2'
                    # If low went below trailing SL after T1, P2 exits at trailing
                    elif low <= trailing_sl_after_t1:
                        result['position2_exit'] = True
                        result['position2_exit_price'] = trailing_sl_after_t1
                        result['position2_exit_reason'] = 'TRAILING_SL'
                    else:
                        # Price between T1 and T2, use midpoint estimate
                        # More realistic: trailing SL from highest point
                        highest_estimate = max(target1, high * 0.5 + target1 * 0.5)
                        trailing_sl_est = highest_estimate - (1.5 * atr)
                        result['position2_exit'] = True
                        result['position2_exit_price'] = max(trailing_sl_est, target1)
                        result['position2_exit_reason'] = 'TRAILING_SL'
                else:
                    # T1 hit but not T2 - P2 continues (will exit at close or trail)
                    # Estimate trailing SL based on high
                    trailing_sl = high - (1.5 * atr)
                    if low <= trailing_sl and trailing_sl > entry_price:
                        result['position2_exit'] = True
                        result['position2_exit_price'] = trailing_sl
                        result['position2_exit_reason'] = 'TRAILING_SL'
        else:
            # SHORT position
            if high >= stop_loss:
                result['position1_exit'] = True
                result['position1_exit_price'] = stop_loss
                result['position1_exit_reason'] = 'STOP_LOSS'
                result['position2_exit'] = True
                result['position2_exit_price'] = stop_loss
                result['position2_exit_reason'] = 'STOP_LOSS'
            elif low <= target1:
                result['position1_exit'] = True
                result['position1_exit_price'] = target1
                result['position1_exit_reason'] = 'TARGET_1_PARTIAL'

                # Position 2: Check if T2 also hit in same candle
                if low <= target2:
                    # IMPROVED: When both T1 and T2 hit same candle, simulate trailing
                    trailing_sl_after_t1 = target1 + (1.5 * atr)

                    # If close is below T2, P2 got T2
                    if close <= target2:
                        result['position2_exit'] = True
                        result['position2_exit_price'] = target2
                        result['position2_exit_reason'] = 'TARGET_2'
                    # If high went above trailing SL after T1, P2 exits at trailing
                    elif high >= trailing_sl_after_t1:
                        result['position2_exit'] = True
                        result['position2_exit_price'] = trailing_sl_after_t1
                        result['position2_exit_reason'] = 'TRAILING_SL'
                    else:
                        # Price between T1 and T2, use trailing estimate
                        lowest_estimate = min(target1, low * 0.5 + target1 * 0.5)
                        trailing_sl_est = lowest_estimate + (1.5 * atr)
                        result['position2_exit'] = True
                        result['position2_exit_price'] = min(trailing_sl_est, target1)
                        result['position2_exit_reason'] = 'TRAILING_SL'
                else:
                    # T1 hit but not T2 - P2 continues with trailing
                    trailing_sl = low + (1.5 * atr)
                    if high >= trailing_sl and trailing_sl < entry_price:
                        result['position2_exit'] = True
                        result['position2_exit_price'] = trailing_sl
                        result['position2_exit_reason'] = 'TRAILING_SL'

        return result

    def simulate_trade_exit_5min(
        self,
        entry_price: float,
        direction: str,
        stop_loss: float,
        target1: float,
        target2: float,
        atr: float,
        trade_date: pd.Timestamp,
        instrument: str = "NIFTY",
        intraday_data: pd.DataFrame = None,  # Optional pre-fetched 5-min data
    ) -> Dict:
        """
        PRIMARY EXIT SIMULATION METHOD - Uses 5-minute intraday data.

        This is the PRODUCTION method for exit simulation. Always uses 5-min data
        for accurate P1/P2/P3 exit price determination.

        3-Position Exit Strategy (ALL trades settle by EOD):
        - P1 (33%): Exit at Target 1 or Stop Loss
        - P2 (33%): Trail from T1 to T2 or trailing SL
        - P3 (34%): Exit at market close (3:20 PM IST)

        Args:
            entry_price: Entry price for the trade
            direction: 'BUY' or 'SELL'
            stop_loss: Initial stop loss price
            target1: Target 1 price (partial exit)
            target2: Target 2 price (extended target)
            atr: ATR value for trailing calculations
            trade_date: Date of the trade
            instrument: "NIFTY" or "BANKNIFTY"
            intraday_data: Optional pre-fetched 5-min DataFrame with OHLC

        Returns:
            Dict with exit info for all 3 positions (P1, P2, P3)

        NOTE: yfinance 5-min data is limited to last 60 days. For older dates,
              pass pre-fetched intraday_data or the method will raise an error.
        """
        is_long = 'BUY' in direction.upper() or 'LONG' in direction.upper()

        result = {
            'position1_exit': None,
            'position1_exit_price': None,
            'position1_exit_reason': None,
            'position1_exit_time': None,
            'position2_exit': None,
            'position2_exit_price': None,
            'position2_exit_reason': None,
            'position2_exit_time': None,
            'position3_exit': None,
            'position3_exit_price': None,
            'position3_exit_reason': None,
            'position3_exit_time': None,
        }

        # Fetch 5-minute intraday data if not provided
        if intraday_data is None:
            try:
                import yfinance as yf
                from datetime import timedelta

                symbol_map = {"NIFTY": "^NSEI", "BANKNIFTY": "^NSEBANK"}
                symbol = symbol_map.get(instrument, "^NSEI")

                # Fetch 5-min data for the trade date (need to fetch a range due to yfinance limitations)
                start_date = trade_date - timedelta(days=2)
                end_date = trade_date + timedelta(days=2)

                logger.info(f"Fetching 5-min data for {trade_date.date()} exit simulation...")
                intraday_data = yf.download(
                    symbol,
                    start=start_date,
                    end=end_date,
                    interval='5m',
                    progress=False,
                    auto_adjust=True
                )

                if intraday_data.empty:
                    raise ValueError(f"No 5-min intraday data available for {trade_date}. "
                                   f"yfinance only provides 5-min data for last 60 days.")

            except Exception as e:
                logger.error(f"Failed to fetch 5-min data for {trade_date}: {e}")
                raise ValueError(f"5-min data required for exit simulation but unavailable: {e}")

        # Flatten columns if MultiIndex
        if isinstance(intraday_data.columns, pd.MultiIndex):
            intraday_data.columns = intraday_data.columns.get_level_values(0)
        intraday_data.columns = [str(c).lower() for c in intraday_data.columns]

        # Filter for the trade date only
        if hasattr(trade_date, 'date'):
            trade_date_only = trade_date.date()
        else:
            trade_date_only = pd.Timestamp(trade_date).date()

        # Filter bars for this trade date
        day_bars = intraday_data[intraday_data.index.date == trade_date_only]

        if day_bars.empty:
            return None

        # Market close time (3:20 PM IST = 9:50 AM UTC)
        # yfinance returns data in UTC, so we need to convert IST to UTC
        # IST = UTC + 5:30, so 15:20 IST = 09:50 UTC
        market_close_hour_utc = 9   # 3:20 PM IST = 9:50 AM UTC
        market_close_minute_utc = 50

        # Track position states - now 3 positions
        pos1_active = True  # P1: 33% - exits at T1 or SL
        pos2_active = True  # P2: 33% - trails to T2 or trailing SL
        pos3_active = True  # P3: 34% - exits at market close (3:20 PM IST)

        pos2_highest = entry_price if is_long else entry_price  # Track for trailing
        pos2_lowest = entry_price if not is_long else entry_price
        current_trailing_sl = stop_loss  # Trailing SL for position 2

        last_close = entry_price  # Track last close for market close exit
        last_bar_time = None

        # Process each 5-minute bar sequentially
        for bar_time, bar in day_bars.iterrows():
            high = bar['high']
            low = bar['low']
            close = bar['close']
            last_close = close
            last_bar_time = bar_time

            # Check if this is at or after market close time (3:20 PM IST = 9:50 AM UTC)
            bar_hour = bar_time.hour
            bar_minute = bar_time.minute
            is_market_close = (bar_hour > market_close_hour_utc or
                              (bar_hour == market_close_hour_utc and bar_minute >= market_close_minute_utc))

            if is_long:
                # Update position 2 tracking
                if pos2_active:
                    pos2_highest = max(pos2_highest, high)
                    # Update trailing SL (1.5x ATR below highest)
                    potential_trail_sl = pos2_highest - (1.5 * atr)
                    if potential_trail_sl > current_trailing_sl:
                        current_trailing_sl = potential_trail_sl

                # Position 1: Check SL or T1
                if pos1_active:
                    if low <= stop_loss:
                        result['position1_exit'] = True
                        result['position1_exit_price'] = stop_loss
                        result['position1_exit_reason'] = 'STOP_LOSS'
                        result['position1_exit_time'] = bar_time
                        pos1_active = False
                        # If SL hit before T1, P2 and P3 also exit at SL
                        if pos2_active:
                            result['position2_exit'] = True
                            result['position2_exit_price'] = stop_loss
                            result['position2_exit_reason'] = 'STOP_LOSS'
                            result['position2_exit_time'] = bar_time
                            pos2_active = False
                        if pos3_active:
                            result['position3_exit'] = True
                            result['position3_exit_price'] = stop_loss
                            result['position3_exit_reason'] = 'STOP_LOSS'
                            result['position3_exit_time'] = bar_time
                            pos3_active = False
                    elif high >= target1:
                        result['position1_exit'] = True
                        result['position1_exit_price'] = target1
                        result['position1_exit_reason'] = 'TARGET_1'
                        result['position1_exit_time'] = bar_time
                        pos1_active = False

                # Position 2: Check trailing SL or T2 (only after P1 exits)
                if pos2_active and not pos1_active:
                    if low <= current_trailing_sl:
                        result['position2_exit'] = True
                        result['position2_exit_price'] = current_trailing_sl
                        result['position2_exit_reason'] = 'TRAILING_SL'
                        result['position2_exit_time'] = bar_time
                        pos2_active = False
                    elif high >= target2:
                        result['position2_exit'] = True
                        result['position2_exit_price'] = target2
                        result['position2_exit_reason'] = 'TARGET_2'
                        result['position2_exit_time'] = bar_time
                        pos2_active = False

                # Position 3: Exit at market close (3:20 PM) - MANDATORY
                if pos3_active and is_market_close:
                    result['position3_exit'] = True
                    result['position3_exit_price'] = close
                    result['position3_exit_reason'] = 'MARKET_CLOSE'
                    result['position3_exit_time'] = bar_time
                    pos3_active = False
                    # Also close P1 and P2 if still open at market close
                    if pos1_active:
                        result['position1_exit'] = True
                        result['position1_exit_price'] = close
                        result['position1_exit_reason'] = 'MARKET_CLOSE'
                        result['position1_exit_time'] = bar_time
                        pos1_active = False
                    if pos2_active:
                        result['position2_exit'] = True
                        result['position2_exit_price'] = close
                        result['position2_exit_reason'] = 'MARKET_CLOSE'
                        result['position2_exit_time'] = bar_time
                        pos2_active = False

            else:
                # SHORT position
                # Update position 2 tracking
                if pos2_active:
                    pos2_lowest = min(pos2_lowest, low)
                    # Update trailing SL (1.5x ATR above lowest)
                    potential_trail_sl = pos2_lowest + (1.5 * atr)
                    if potential_trail_sl < current_trailing_sl:
                        current_trailing_sl = potential_trail_sl

                # Position 1: Check SL or T1
                if pos1_active:
                    if high >= stop_loss:
                        result['position1_exit'] = True
                        result['position1_exit_price'] = stop_loss
                        result['position1_exit_reason'] = 'STOP_LOSS'
                        result['position1_exit_time'] = bar_time
                        pos1_active = False
                        # If SL hit before T1, P2 and P3 also exit at SL
                        if pos2_active:
                            result['position2_exit'] = True
                            result['position2_exit_price'] = stop_loss
                            result['position2_exit_reason'] = 'STOP_LOSS'
                            result['position2_exit_time'] = bar_time
                            pos2_active = False
                        if pos3_active:
                            result['position3_exit'] = True
                            result['position3_exit_price'] = stop_loss
                            result['position3_exit_reason'] = 'STOP_LOSS'
                            result['position3_exit_time'] = bar_time
                            pos3_active = False
                    elif low <= target1:
                        result['position1_exit'] = True
                        result['position1_exit_price'] = target1
                        result['position1_exit_reason'] = 'TARGET_1'
                        result['position1_exit_time'] = bar_time
                        pos1_active = False

                # Position 2: Check trailing SL or T2 (only after P1 exits)
                if pos2_active and not pos1_active:
                    if high >= current_trailing_sl:
                        result['position2_exit'] = True
                        result['position2_exit_price'] = current_trailing_sl
                        result['position2_exit_reason'] = 'TRAILING_SL'
                        result['position2_exit_time'] = bar_time
                        pos2_active = False
                    elif low <= target2:
                        result['position2_exit'] = True
                        result['position2_exit_price'] = target2
                        result['position2_exit_reason'] = 'TARGET_2'
                        result['position2_exit_time'] = bar_time
                        pos2_active = False

                # Position 3: Exit at market close (3:20 PM) - MANDATORY
                if pos3_active and is_market_close:
                    result['position3_exit'] = True
                    result['position3_exit_price'] = close
                    result['position3_exit_reason'] = 'MARKET_CLOSE'
                    result['position3_exit_time'] = bar_time
                    pos3_active = False
                    # Also close P1 and P2 if still open at market close
                    if pos1_active:
                        result['position1_exit'] = True
                        result['position1_exit_price'] = close
                        result['position1_exit_reason'] = 'MARKET_CLOSE'
                        result['position1_exit_time'] = bar_time
                        pos1_active = False
                    if pos2_active:
                        result['position2_exit'] = True
                        result['position2_exit_price'] = close
                        result['position2_exit_reason'] = 'MARKET_CLOSE'
                        result['position2_exit_time'] = bar_time
                        pos2_active = False

            # If all positions closed, stop processing
            if not pos1_active and not pos2_active and not pos3_active:
                break

        # MANDATORY EOD EXIT: Force close any remaining positions at last close
        # This ensures ALL trades are settled by EOD (no positional holding)
        if pos1_active:
            result['position1_exit'] = True
            result['position1_exit_price'] = last_close
            result['position1_exit_reason'] = 'EOD_CLOSE'
            result['position1_exit_time'] = last_bar_time

        if pos2_active:
            result['position2_exit'] = True
            result['position2_exit_price'] = last_close
            result['position2_exit_reason'] = 'EOD_CLOSE'
            result['position2_exit_time'] = last_bar_time

        if pos3_active:
            result['position3_exit'] = True
            result['position3_exit_price'] = last_close
            result['position3_exit_reason'] = 'EOD_CLOSE'
            result['position3_exit_time'] = last_bar_time

        return result

    def calculate_position_size(
        self,
        capital: float,
        risk_per_trade: float,  # As decimal, e.g., 0.02 for 2%
        sl_points: float,
        instrument: str = "NIFTY"
    ) -> Dict:
        """
        Calculate position size based on risk management.

        Args:
            capital: Available capital
            risk_per_trade: Risk per trade as decimal (0.01 = 1%)
            sl_points: Stop loss in points
            instrument: "NIFTY" or "BANKNIFTY"

        Returns:
            Dict with lots, quantity, risk_amount
        """
        lot_size = 25 if instrument == "NIFTY" else 15  # Updated lot sizes

        # Maximum risk amount
        risk_amount = capital * risk_per_trade

        # Quantity based on risk
        if sl_points > 0:
            quantity = int(risk_amount / sl_points)
        else:
            quantity = lot_size

        # Round to lot size
        lots = max(1, quantity // lot_size)
        actual_quantity = lots * lot_size
        actual_risk = actual_quantity * sl_points

        return {
            'lots': lots,
            'quantity': actual_quantity,
            'lot_size': lot_size,
            'risk_amount': round(actual_risk, 2),
            'risk_percent': round((actual_risk / capital) * 100, 2) if capital > 0 else 0,
        }

    # Backward compatibility alias
    def simulate_trade_exit_with_intraday(self, *args, **kwargs) -> Dict:
        """
        DEPRECATED: Use simulate_trade_exit_5min() instead.
        This alias exists for backward compatibility.
        """
        return self.simulate_trade_exit_5min(*args, **kwargs)


# Singleton instance for easy access
_risk_calculator = None

def get_risk_calculator() -> RiskManagementCalculator:
    """Get singleton instance of RiskManagementCalculator"""
    global _risk_calculator
    if _risk_calculator is None:
        _risk_calculator = RiskManagementCalculator()
    return _risk_calculator


# Convenience functions for direct import
def calculate_atr(instrument: str = "NIFTY", period: int = 14, data: pd.DataFrame = None) -> float:
    """Convenience function to calculate ATR"""
    return get_risk_calculator().calculate_atr(instrument, period, data)


def calculate_sl_target(
    entry_price: float,
    direction: str,
    instrument: str = "NIFTY",
    atr: float = None,
    data: pd.DataFrame = None
) -> Dict:
    """Convenience function to calculate SL/Target"""
    return get_risk_calculator().calculate_sl_target(entry_price, direction, instrument, atr, data)
