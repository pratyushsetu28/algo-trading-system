"""
F&O Strategy Module for Options and Futures Trading
====================================================
Provides sophisticated strategy selection based on market conditions.

Strategies:
1. FUTURES_LONG/SHORT - Directional futures trading
2. CALL_BUY/PUT_BUY - Directional option buying (limited risk)
3. CALL_SELL/PUT_SELL - Premium collection (high risk)
4. BULL_CALL_SPREAD - Buy call + Sell higher call (limited risk/reward)
5. BEAR_PUT_SPREAD - Buy put + Sell lower put (limited risk/reward)
6. IRON_CONDOR - Sell OTM call spread + Sell OTM put spread (sideways)
7. LONG_STRADDLE - Buy ATM call + ATM put (high volatility expected)
8. SHORT_STRADDLE - Sell ATM call + ATM put (low volatility expected)
9. STRANGLE - Buy OTM call + OTM put (cheaper than straddle)
"""
from enum import Enum
from dataclasses import dataclass
from typing import Optional, List, Dict
import pandas as pd
from loguru import logger


class FnOStrategy(Enum):
    """F&O Trading Strategies"""
    # Directional Futures
    FUTURES_LONG = "FUTURES_LONG"
    FUTURES_SHORT = "FUTURES_SHORT"

    # Directional Options (Limited Risk)
    CALL_BUY = "CALL_BUY"
    PUT_BUY = "PUT_BUY"

    # Premium Collection (High Risk - requires margin)
    CALL_SELL = "CALL_SELL"
    PUT_SELL = "PUT_SELL"

    # Vertical Spreads (Limited Risk & Reward)
    BULL_CALL_SPREAD = "BULL_CALL_SPREAD"  # Bullish
    BEAR_PUT_SPREAD = "BEAR_PUT_SPREAD"    # Bearish
    BULL_PUT_SPREAD = "BULL_PUT_SPREAD"    # Bullish (credit spread)
    BEAR_CALL_SPREAD = "BEAR_CALL_SPREAD"  # Bearish (credit spread)

    # Volatility Strategies
    LONG_STRADDLE = "LONG_STRADDLE"    # Buy ATM call + ATM put (expect big move)
    SHORT_STRADDLE = "SHORT_STRADDLE"  # Sell ATM call + ATM put (expect no move)
    LONG_STRANGLE = "LONG_STRANGLE"    # Buy OTM call + OTM put (cheaper)
    SHORT_STRANGLE = "SHORT_STRANGLE"  # Sell OTM call + OTM put

    # Advanced Strategies
    IRON_CONDOR = "IRON_CONDOR"        # Sell call spread + put spread (range-bound)
    IRON_BUTTERFLY = "IRON_BUTTERFLY"  # Tighter version of iron condor

    # Hold
    HOLD = "HOLD"


class MarketRegime(Enum):
    """Market condition types"""
    STRONG_TREND_UP = "STRONG_TREND_UP"      # ADX > 30, price above EMA
    STRONG_TREND_DOWN = "STRONG_TREND_DOWN"  # ADX > 30, price below EMA
    WEAK_TREND_UP = "WEAK_TREND_UP"          # ADX 20-30, price above EMA
    WEAK_TREND_DOWN = "WEAK_TREND_DOWN"      # ADX 20-30, price below EMA
    SIDEWAYS = "SIDEWAYS"                     # ADX < 20
    HIGH_VOLATILITY = "HIGH_VOLATILITY"       # VIX > 20
    LOW_VOLATILITY = "LOW_VOLATILITY"         # VIX < 15


class StrikeSelection(Enum):
    """Option strike selection"""
    ATM = "ATM"      # At-the-money
    OTM_1 = "OTM_1"  # 1 strike out-of-the-money
    OTM_2 = "OTM_2"  # 2 strikes out-of-the-money
    OTM_3 = "OTM_3"  # 3 strikes out-of-the-money
    ITM_1 = "ITM_1"  # 1 strike in-the-money
    ITM_2 = "ITM_2"  # 2 strikes in-the-money


@dataclass
class FnOSignal:
    """F&O Strategy Signal"""
    strategy: FnOStrategy
    confidence: float  # 0-1
    strike_selection: StrikeSelection
    quantity: int  # Number of lots
    max_loss: float  # Maximum loss in INR
    expected_return: float  # Expected profit in INR
    risk_reward: float
    reason: str
    market_regime: MarketRegime
    vix_level: float
    entry_conditions: Dict
    exit_conditions: Dict


class FnOStrategySelector:
    """
    Selects optimal F&O strategy based on market conditions
    """

    # VIX thresholds for India VIX
    VIX_LOW = 12
    VIX_MEDIUM = 15
    VIX_HIGH = 20
    VIX_EXTREME = 25

    # ADX thresholds for trend strength
    ADX_WEAK = 20
    ADX_MEDIUM = 25
    ADX_STRONG = 30

    # CPR width thresholds
    CPR_NARROW = 0.005  # 0.5%
    CPR_MEDIUM = 0.012  # 1.2%
    CPR_WIDE = 0.020    # 2.0%

    def __init__(self):
        self.strategy_rules = self._build_strategy_rules()

    def _build_strategy_rules(self) -> Dict:
        """
        Build comprehensive strategy selection rules.

        Returns dictionary mapping market conditions to optimal strategies.
        """
        return {
            # Strong Trending Markets
            (MarketRegime.STRONG_TREND_UP, "low_vix"): {
                "strategy": FnOStrategy.CALL_BUY,
                "strike": StrikeSelection.ATM,
                "reason": "Strong uptrend + low VIX = Buy ATM calls for leverage"
            },
            (MarketRegime.STRONG_TREND_UP, "high_vix"): {
                "strategy": FnOStrategy.BULL_CALL_SPREAD,
                "strike": StrikeSelection.ATM,
                "reason": "Strong uptrend + high VIX = Spread to reduce premium cost"
            },
            (MarketRegime.STRONG_TREND_DOWN, "low_vix"): {
                "strategy": FnOStrategy.PUT_BUY,
                "strike": StrikeSelection.ATM,
                "reason": "Strong downtrend + low VIX = Buy ATM puts"
            },
            (MarketRegime.STRONG_TREND_DOWN, "high_vix"): {
                "strategy": FnOStrategy.BEAR_PUT_SPREAD,
                "strike": StrikeSelection.ATM,
                "reason": "Strong downtrend + high VIX = Spread to reduce premium cost"
            },

            # Weak Trending Markets
            (MarketRegime.WEAK_TREND_UP, "low_vix"): {
                "strategy": FnOStrategy.BULL_PUT_SPREAD,
                "strike": StrikeSelection.OTM_2,
                "reason": "Weak uptrend = Sell OTM put spread for premium"
            },
            (MarketRegime.WEAK_TREND_DOWN, "low_vix"): {
                "strategy": FnOStrategy.BEAR_CALL_SPREAD,
                "strike": StrikeSelection.OTM_2,
                "reason": "Weak downtrend = Sell OTM call spread for premium"
            },

            # Sideways Markets (Best for premium collection)
            (MarketRegime.SIDEWAYS, "low_vix"): {
                "strategy": FnOStrategy.IRON_CONDOR,
                "strike": StrikeSelection.OTM_2,
                "reason": "Sideways + low VIX = Iron condor for range-bound profit"
            },
            (MarketRegime.SIDEWAYS, "high_vix"): {
                "strategy": FnOStrategy.SHORT_STRANGLE,
                "strike": StrikeSelection.OTM_3,
                "reason": "Sideways + high VIX = Sell far OTM strangle for high premium"
            },

            # High Volatility (Expect big moves)
            (MarketRegime.HIGH_VOLATILITY, "any"): {
                "strategy": FnOStrategy.LONG_STRADDLE,
                "strike": StrikeSelection.ATM,
                "reason": "High VIX = Expect breakout, buy straddle"
            },
        }

    def detect_market_regime(
        self,
        adx: float,
        price: float,
        ema_50: float,
        ema_200: float,
        vix: float,
        cpr_width_pct: float
    ) -> MarketRegime:
        """
        Detect current market regime based on multiple indicators.

        Args:
            adx: Average Directional Index (trend strength)
            price: Current price
            ema_50: 50-period EMA
            ema_200: 200-period EMA
            vix: India VIX (volatility index)
            cpr_width_pct: CPR width as percentage

        Returns:
            MarketRegime enum
        """
        # Check volatility first
        if vix > self.VIX_HIGH:
            return MarketRegime.HIGH_VOLATILITY
        elif vix < self.VIX_LOW:
            return MarketRegime.LOW_VOLATILITY

        # Determine trend direction
        bullish = price > ema_50 and ema_50 > ema_200
        bearish = price < ema_50 and ema_50 < ema_200

        # Strong trend (ADX > 30)
        if adx >= self.ADX_STRONG:
            if bullish:
                return MarketRegime.STRONG_TREND_UP
            elif bearish:
                return MarketRegime.STRONG_TREND_DOWN

        # Medium trend (ADX 20-30)
        elif adx >= self.ADX_WEAK:
            if bullish:
                return MarketRegime.WEAK_TREND_UP
            elif bearish:
                return MarketRegime.WEAK_TREND_DOWN

        # Weak trend or sideways
        return MarketRegime.SIDEWAYS

    def select_strategy(
        self,
        signal_direction: str,  # BUY or SELL
        adx: float,
        price: float,
        ema_50: float,
        ema_200: float,
        vix: float,
        cpr_width_pct: float,
        capital: float = 100000,
        risk_per_trade: float = 5000
    ) -> FnOSignal:
        """
        Select optimal F&O strategy based on market conditions.

        Args:
            signal_direction: 'BUY' or 'SELL' from combined signal
            adx: Trend strength
            price: Current price
            ema_50: 50-period EMA
            ema_200: 200-period EMA
            vix: India VIX
            cpr_width_pct: CPR width percentage
            capital: Available capital
            risk_per_trade: Max risk per trade

        Returns:
            FnOSignal with strategy details
        """
        # Detect market regime
        regime = self.detect_market_regime(adx, price, ema_50, ema_200, vix, cpr_width_pct)

        # Determine VIX category
        if vix > self.VIX_HIGH:
            vix_cat = "high_vix"
        elif vix < self.VIX_LOW:
            vix_cat = "low_vix"
        else:
            vix_cat = "medium_vix"

        # Get strategy from rules
        strategy_key = (regime, vix_cat)
        if strategy_key not in self.strategy_rules:
            # Fallback: try with "any" vix
            strategy_key = (regime, "any")

        if strategy_key in self.strategy_rules:
            rule = self.strategy_rules[strategy_key]
        else:
            # Ultimate fallback: HOLD
            return FnOSignal(
                strategy=FnOStrategy.HOLD,
                confidence=0.0,
                strike_selection=StrikeSelection.ATM,
                quantity=0,
                max_loss=0,
                expected_return=0,
                risk_reward=0,
                reason="Market conditions unclear",
                market_regime=regime,
                vix_level=vix,
                entry_conditions={},
                exit_conditions={}
            )

        # Override strategy based on signal direction if needed
        strategy = rule["strategy"]
        strike = rule["strike"]
        reason = rule["reason"]

        # If signal is SELL but strategy is bullish, flip it
        if signal_direction == "SELL":
            if strategy == FnOStrategy.CALL_BUY:
                strategy = FnOStrategy.PUT_BUY
                reason = reason.replace("calls", "puts").replace("uptrend", "downtrend")
            elif strategy == FnOStrategy.BULL_CALL_SPREAD:
                strategy = FnOStrategy.BEAR_PUT_SPREAD
            elif strategy == FnOStrategy.BULL_PUT_SPREAD:
                strategy = FnOStrategy.BEAR_CALL_SPREAD

        # Calculate position sizing
        quantity = self._calculate_quantity(strategy, capital, risk_per_trade, price)
        max_loss = self._calculate_max_loss(strategy, price, quantity)
        expected_return = max_loss * 1.5  # 1.5:1 R:R by default
        risk_reward = expected_return / max_loss if max_loss > 0 else 0

        # Confidence based on regime clarity
        confidence = self._calculate_confidence(regime, adx, vix, cpr_width_pct)

        return FnOSignal(
            strategy=strategy,
            confidence=confidence,
            strike_selection=strike,
            quantity=quantity,
            max_loss=max_loss,
            expected_return=expected_return,
            risk_reward=risk_reward,
            reason=reason,
            market_regime=regime,
            vix_level=vix,
            entry_conditions={
                "adx": adx,
                "vix": vix,
                "cpr_width": cpr_width_pct,
                "regime": regime.value
            },
            exit_conditions={
                "max_hold_days": 3,
                "profit_target_pct": 50,  # 50% profit = exit
                "loss_limit_pct": 100     # 100% loss = exit (option expires worthless)
            }
        )

    def _calculate_quantity(
        self,
        strategy: FnOStrategy,
        capital: float,
        risk_per_trade: float,
        price: float
    ) -> int:
        """Calculate quantity based on risk"""
        # For simplicity, use 1-2 lots
        if strategy in [FnOStrategy.IRON_CONDOR, FnOStrategy.SHORT_STRADDLE]:
            return 1  # Complex strategies = 1 lot
        elif strategy in [FnOStrategy.CALL_BUY, FnOStrategy.PUT_BUY]:
            return 2  # Directional options = 2 lots
        else:
            return 1

    def _calculate_max_loss(
        self,
        strategy: FnOStrategy,
        price: float,
        quantity: int
    ) -> float:
        """Estimate max loss for strategy"""
        # Simplified calculation
        if strategy in [FnOStrategy.CALL_BUY, FnOStrategy.PUT_BUY]:
            # Option buying: max loss = premium paid
            # Estimate premium as 1-2% of spot price
            premium_per_lot = price * 0.015 * 25  # Assuming Nifty lot size
            return premium_per_lot * quantity

        elif strategy in [FnOStrategy.BULL_CALL_SPREAD, FnOStrategy.BEAR_PUT_SPREAD]:
            # Vertical spread: max loss = spread width - premium received
            # Estimate as 2% of spot
            return price * 0.02 * 25 * quantity

        elif strategy in [FnOStrategy.IRON_CONDOR, FnOStrategy.SHORT_STRADDLE]:
            # Limited risk: max loss = width of one side
            return price * 0.03 * 25 * quantity

        else:
            # Default: 5000 per trade
            return 5000.0

    def _calculate_confidence(
        self,
        regime: MarketRegime,
        adx: float,
        vix: float,
        cpr_width_pct: float
    ) -> float:
        """Calculate confidence score 0-1"""
        confidence = 0.5

        # High ADX = high confidence in trend
        if adx > 30:
            confidence += 0.2
        elif adx > 25:
            confidence += 0.1

        # Narrow CPR = trending day
        if cpr_width_pct < self.CPR_NARROW:
            confidence += 0.2
        elif cpr_width_pct < self.CPR_MEDIUM:
            confidence += 0.1

        # Moderate VIX is good (not too high or low)
        if self.VIX_LOW < vix < self.VIX_HIGH:
            confidence += 0.1

        return min(confidence, 1.0)


# Singleton instance
_strategy_selector = None


def get_strategy_selector() -> FnOStrategySelector:
    """Get singleton instance"""
    global _strategy_selector
    if _strategy_selector is None:
        _strategy_selector = FnOStrategySelector()
    return _strategy_selector
