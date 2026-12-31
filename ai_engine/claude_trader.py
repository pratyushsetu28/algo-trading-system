"""
Claude AI Trading Decision Engine
Uses Claude API to analyze market data and make trading decisions
for Nifty and Bank Nifty Options/Futures
"""
import json
from datetime import datetime
from typing import Dict, List, Optional, Any
from dataclasses import dataclass
from enum import Enum
from loguru import logger

try:
    import anthropic
except ImportError:
    logger.warning("anthropic not installed. Install with: pip install anthropic")
    anthropic = None

import sys
sys.path.append('..')
from config.settings import claude_config, trading_config, fno_config


class TradeAction(Enum):
    """Possible trade actions"""
    STRONG_BUY = "STRONG_BUY"
    BUY = "BUY"
    HOLD = "HOLD"
    SELL = "SELL"
    STRONG_SELL = "STRONG_SELL"
    NO_TRADE = "NO_TRADE"


class InstrumentType(Enum):
    """Type of F&O instrument"""
    CALL_OPTION = "CE"
    PUT_OPTION = "PE"
    FUTURE = "FUT"


@dataclass
class TradeDecision:
    """Container for AI trade decision"""
    action: TradeAction
    instrument: str  # NIFTY or BANKNIFTY
    instrument_type: InstrumentType
    strike_price: Optional[float]  # For options
    confidence: float  # 0-1
    entry_price: float
    stop_loss: float
    target1: float
    target2: float
    quantity: int  # Number of lots
    reasoning: str
    risk_reward_ratio: float
    factors_analysis: Dict[str, Any]

    def to_dict(self) -> Dict:
        return {
            "action": self.action.value,
            "instrument": self.instrument,
            "instrument_type": self.instrument_type.value,
            "strike_price": self.strike_price,
            "confidence": self.confidence,
            "entry_price": self.entry_price,
            "stop_loss": self.stop_loss,
            "target1": self.target1,
            "target2": self.target2,
            "quantity": self.quantity,
            "reasoning": self.reasoning,
            "risk_reward_ratio": self.risk_reward_ratio,
            "factors_analysis": self.factors_analysis
        }


class ClaudeTradingEngine:
    """
    AI-powered trading decision engine using Claude
    Analyzes 10 factors + news + CPR to make trade decisions
    """

    SYSTEM_PROMPT = """You are an expert Indian stock market trader specializing in Nifty and Bank Nifty index options and futures trading. You use CPR (Central Pivot Range) strategy combined with technical analysis and news sentiment.

Your role is to analyze the provided market data and make a trading decision. You must be:
1. Conservative - Only recommend trades with high probability setups
2. Risk-aware - Always define clear stop-loss and targets based on CPR levels
3. Disciplined - Follow the daily trading rules strictly

DAILY TRADING RULES (CRITICAL):
- Maximum 1 losing trade per day - if hit, STOP TRADING
- Maximum 2 winning trades per day - if hit, STOP TRADING
- Maximum 3 total trades per day

CPR STRATEGY RULES - OPTIMIZED FOR POSITIONAL:
- Price above Top Central (TC) with strong ADX > 25 = BUY signal
- Price below Bottom Central (BC) with strong ADX > 25 = SELL signal
- Price inside CPR = WAIT for breakout, no trade
- ONLY trade narrow CPR (< 1.2%) = Trending day expected
- Wide CPR = Skip trade, sideways day
- Use ATR-based stop-loss for dynamic risk management

RISK MANAGEMENT - OPTIMIZED:
- Stop-loss should be 1.0x ATR (dynamic based on volatility)
- Target should be 1.5x stop-loss (achievable 1:1.5 R:R)
- Book 50% position at 60% of target, trail remaining
- Max hold period: 3 days (reduce overnight risk)
- Never risk more than 2% of capital per trade

When analyzing, consider ALL 10 factors:
1. RSI - Momentum and overbought/oversold
2. MACD - Trend and momentum
3. EMA Crossovers - Trend direction
4. Bollinger Bands - Volatility and mean reversion
5. ATR - Volatility for position sizing
6. Stochastic - Momentum extremes
7. ADX - Trend strength
8. VWAP - Institutional activity
9. Volume - Confirmation of moves
10. SuperTrend - Trend following

Plus: CPR levels, News sentiment, Market mood

Respond ONLY with a valid JSON object in this exact format:
{
    "action": "BUY|SELL|HOLD|NO_TRADE",
    "instrument": "NIFTY|BANKNIFTY",
    "instrument_type": "CE|PE|FUT",
    "strike_price": <number or null for futures>,
    "confidence": <0.0 to 1.0>,
    "entry_price": <number>,
    "stop_loss": <number>,
    "target1": <number>,
    "target2": <number>,
    "quantity_lots": <integer>,
    "reasoning": "<detailed explanation>",
    "risk_reward_ratio": <number>,
    "factors_summary": {
        "bullish_factors": ["list of bullish factors"],
        "bearish_factors": ["list of bearish factors"],
        "key_levels": {"support": <number>, "resistance": <number>}
    }
}"""

    def __init__(self, config=None):
        self.config = config or claude_config
        self.client = None

        if anthropic and self.config.api_key:
            self.client = anthropic.Anthropic(api_key=self.config.api_key)
        else:
            logger.warning("Claude client not initialized. Check API key.")

    def _build_analysis_prompt(
        self,
        instrument: str,
        current_price: float,
        cpr_data: Dict,
        technical_data: Dict,
        news_sentiment: Dict,
        daily_stats: Dict,
        market_context: Dict = None
    ) -> str:
        """Build the analysis prompt with all market data"""

        prompt = f"""
## TRADING ANALYSIS REQUEST

**Instrument:** {instrument}
**Current Price:** {current_price}
**Time:** {datetime.now().strftime("%Y-%m-%d %H:%M:%S")} IST

---

### TODAY'S TRADING STATUS
- Winning trades today: {daily_stats.get('winning_trades', 0)}
- Losing trades today: {daily_stats.get('losing_trades', 0)}
- Total trades today: {daily_stats.get('total_trades', 0)}
- P&L today: ₹{daily_stats.get('pnl_today', 0):,.2f}
- Can trade: {daily_stats.get('can_trade', True)}

---

### CPR LEVELS (Previous Day)
- **Top Central (TC):** {cpr_data.get('tc', 'N/A')}
- **Pivot:** {cpr_data.get('pivot', 'N/A')}
- **Bottom Central (BC):** {cpr_data.get('bc', 'N/A')}
- **R1:** {cpr_data.get('r1', 'N/A')} | **R2:** {cpr_data.get('r2', 'N/A')}
- **S1:** {cpr_data.get('s1', 'N/A')} | **S2:** {cpr_data.get('s2', 'N/A')}
- **CPR Width:** {cpr_data.get('cpr_width_pct', 0):.2%}
- **Day Type:** {cpr_data.get('day_type', 'NORMAL')}
- **Price Position:** {cpr_data.get('price_position', 'UNKNOWN')}

---

### TECHNICAL INDICATORS (10 FACTORS)

**1. RSI ({technical_data.get('RSI', {}).get('value', 'N/A')}):** {technical_data.get('RSI', {}).get('signal', 'N/A')}

**2. MACD:** {technical_data.get('MACD', {}).get('signal', 'N/A')}
   - MACD Line: {technical_data.get('MACD', {}).get('details', {}).get('macd_line', 'N/A')}
   - Signal Line: {technical_data.get('MACD', {}).get('details', {}).get('signal_line', 'N/A')}
   - Histogram: {technical_data.get('MACD', {}).get('details', {}).get('histogram', 'N/A')}

**3. EMA Crossovers:** {technical_data.get('EMA_Crossover', {}).get('signal', 'N/A')}
   - Price vs EMAs: {technical_data.get('EMA_Crossover', {}).get('details', {}).get('bullish_alignments', 0)}/4 bullish
   - Above 200 EMA: {technical_data.get('EMA_Crossover', {}).get('details', {}).get('above_200_ema', False)}

**4. Bollinger Bands:** {technical_data.get('Bollinger_Bands', {}).get('signal', 'N/A')}
   - %B: {technical_data.get('Bollinger_Bands', {}).get('details', {}).get('percent_b', 'N/A')}
   - Squeeze: {technical_data.get('Bollinger_Bands', {}).get('details', {}).get('squeeze', False)}

**5. ATR (Volatility):** {technical_data.get('ATR', {}).get('value', 'N/A')}
   - Volatility: {technical_data.get('ATR', {}).get('details', {}).get('volatility', 'NORMAL')}
   - Suggested SL: {technical_data.get('ATR', {}).get('details', {}).get('suggested_stop_loss', 'N/A')} points

**6. Stochastic:** {technical_data.get('Stochastic', {}).get('signal', 'N/A')}
   - %K: {technical_data.get('Stochastic', {}).get('details', {}).get('stoch_k', 'N/A')}
   - %D: {technical_data.get('Stochastic', {}).get('details', {}).get('stoch_d', 'N/A')}

**7. ADX (Trend Strength):** {technical_data.get('ADX', {}).get('value', 'N/A')}
   - Trend: {technical_data.get('ADX', {}).get('details', {}).get('trend_strength', 'N/A')}
   - Direction: {technical_data.get('ADX', {}).get('details', {}).get('trend_direction', 'N/A')}

**8. VWAP:** {technical_data.get('VWAP', {}).get('signal', 'N/A')}
   - VWAP: {technical_data.get('VWAP', {}).get('value', 'N/A')}
   - Price Position: {technical_data.get('VWAP', {}).get('details', {}).get('price_position', 'N/A')}

**9. Volume:** {technical_data.get('Volume', {}).get('signal', 'N/A')}
   - Volume Ratio: {technical_data.get('Volume', {}).get('value', 'N/A')}x average
   - Spike: {technical_data.get('Volume', {}).get('details', {}).get('is_spike', False)}

**10. SuperTrend:** {technical_data.get('SuperTrend', {}).get('signal', 'N/A')}
   - Direction: {technical_data.get('SuperTrend', {}).get('details', {}).get('direction', 'N/A')}

---

### OVERALL TECHNICAL SUMMARY
- **Signal:** {technical_data.get('summary', {}).get('overall_signal', 'NEUTRAL')}
- **Weighted Score:** {technical_data.get('summary', {}).get('weighted_score', 0)}
- **Bullish Indicators:** {technical_data.get('summary', {}).get('bullish_indicators', 0)}/10
- **Bearish Indicators:** {technical_data.get('summary', {}).get('bearish_indicators', 0)}/10
- **Technical Confidence:** {technical_data.get('summary', {}).get('confidence', 0):.0%}

---

### NEWS SENTIMENT
- **Overall Sentiment:** {news_sentiment.get('overall_sentiment', 'NEUTRAL')}
- **Sentiment Score:** {news_sentiment.get('sentiment_score', 0)}
- **News Count:** {news_sentiment.get('news_count', 0)}
- **Market Mood:** {news_sentiment.get('market_mood', 'Unknown')}
- **Confidence:** {news_sentiment.get('confidence', 0):.0%}

**Top Headlines:**
"""
        # Add top headlines if available
        headlines = news_sentiment.get('top_headlines', [])
        for i, headline in enumerate(headlines[:5], 1):
            prompt += f"{i}. [{headline.get('sentiment', 'N/A')}] {headline.get('title', 'N/A')[:80]}\n"

        # Add market context if provided
        if market_context:
            prompt += f"""
---

### MARKET CONTEXT
- Nifty: {market_context.get('nifty_price', 'N/A')} ({market_context.get('nifty_change_pct', 0):+.2f}%)
- Bank Nifty: {market_context.get('banknifty_price', 'N/A')} ({market_context.get('banknifty_change_pct', 0):+.2f}%)
- India VIX: {market_context.get('india_vix', 'N/A')}
- Global Cues: {market_context.get('global_cues', 'Mixed')}
"""

        prompt += f"""
---

### LOT SIZE INFORMATION
- NIFTY lot size: {fno_config.nifty_lot_size}
- BANKNIFTY lot size: {fno_config.banknifty_lot_size}
- Max lots per trade: {trading_config.max_lots_per_trade}

---

Based on the above analysis, provide your trading decision as a JSON object.
Remember:
1. If daily limits are hit, action MUST be "NO_TRADE"
2. If confidence < {trading_config.min_confidence}, action should be "HOLD" or "NO_TRADE"
3. Use CPR levels for stop-loss and targets
4. For options, recommend ATM or slightly OTM strikes
5. Ensure risk-reward is at least 1:1.5
"""

        return prompt

    def get_trade_decision(
        self,
        instrument: str,
        current_price: float,
        cpr_data: Dict,
        technical_data: Dict,
        news_sentiment: Dict,
        daily_stats: Dict,
        market_context: Dict = None
    ) -> Optional[TradeDecision]:
        """
        Get trade decision from Claude AI

        Args:
            instrument: NIFTY or BANKNIFTY
            current_price: Current spot price
            cpr_data: CPR levels and analysis
            technical_data: All 10 technical indicators
            news_sentiment: News sentiment analysis
            daily_stats: Today's trading statistics
            market_context: Optional broader market context

        Returns:
            TradeDecision object or None
        """
        if not self.client:
            logger.error("Claude client not initialized")
            return None

        # Check if trading is allowed
        if not daily_stats.get('can_trade', True):
            logger.info("Trading not allowed - daily limits reached")
            return TradeDecision(
                action=TradeAction.NO_TRADE,
                instrument=instrument,
                instrument_type=InstrumentType.CALL_OPTION,
                strike_price=None,
                confidence=0,
                entry_price=current_price,
                stop_loss=0,
                target1=0,
                target2=0,
                quantity=0,
                reasoning="Daily trading limits reached. No more trades allowed today.",
                risk_reward_ratio=0,
                factors_analysis={}
            )

        # Build the analysis prompt
        prompt = self._build_analysis_prompt(
            instrument=instrument,
            current_price=current_price,
            cpr_data=cpr_data,
            technical_data=technical_data,
            news_sentiment=news_sentiment,
            daily_stats=daily_stats,
            market_context=market_context
        )

        try:
            # Call Claude API
            message = self.client.messages.create(
                model=self.config.model,
                max_tokens=self.config.max_tokens,
                temperature=self.config.temperature,
                system=self.SYSTEM_PROMPT,
                messages=[
                    {"role": "user", "content": prompt}
                ]
            )

            # Parse response
            response_text = message.content[0].text

            # Extract JSON from response
            try:
                # Try to find JSON in the response
                json_start = response_text.find('{')
                json_end = response_text.rfind('}') + 1
                if json_start != -1 and json_end > json_start:
                    json_str = response_text[json_start:json_end]
                    decision_data = json.loads(json_str)
                else:
                    logger.error("No JSON found in response")
                    return None
            except json.JSONDecodeError as e:
                logger.error(f"Failed to parse JSON response: {e}")
                logger.debug(f"Response: {response_text}")
                return None

            # Convert to TradeDecision
            action_map = {
                "STRONG_BUY": TradeAction.STRONG_BUY,
                "BUY": TradeAction.BUY,
                "HOLD": TradeAction.HOLD,
                "SELL": TradeAction.SELL,
                "STRONG_SELL": TradeAction.STRONG_SELL,
                "NO_TRADE": TradeAction.NO_TRADE
            }

            instrument_type_map = {
                "CE": InstrumentType.CALL_OPTION,
                "PE": InstrumentType.PUT_OPTION,
                "FUT": InstrumentType.FUTURE
            }

            action = action_map.get(decision_data.get("action", "NO_TRADE"), TradeAction.NO_TRADE)
            inst_type = instrument_type_map.get(decision_data.get("instrument_type", "CE"), InstrumentType.CALL_OPTION)

            return TradeDecision(
                action=action,
                instrument=decision_data.get("instrument", instrument),
                instrument_type=inst_type,
                strike_price=decision_data.get("strike_price"),
                confidence=decision_data.get("confidence", 0),
                entry_price=decision_data.get("entry_price", current_price),
                stop_loss=decision_data.get("stop_loss", 0),
                target1=decision_data.get("target1", 0),
                target2=decision_data.get("target2", 0),
                quantity=decision_data.get("quantity_lots", 1),
                reasoning=decision_data.get("reasoning", ""),
                risk_reward_ratio=decision_data.get("risk_reward_ratio", 0),
                factors_analysis=decision_data.get("factors_summary", {})
            )

        except Exception as e:
            logger.error(f"Error getting trade decision from Claude: {e}")
            return None

    def validate_decision(self, decision: TradeDecision) -> bool:
        """
        Validate a trade decision against trading rules

        Args:
            decision: TradeDecision to validate

        Returns:
            True if valid, False otherwise
        """
        if decision.action == TradeAction.NO_TRADE:
            return True

        # Check confidence threshold
        if decision.confidence < trading_config.min_confidence:
            logger.warning(f"Confidence {decision.confidence} below threshold {trading_config.min_confidence}")
            return False

        # Check risk-reward ratio
        if decision.risk_reward_ratio < 1.5:
            logger.warning(f"Risk-reward {decision.risk_reward_ratio} below minimum 1.5")
            return False

        # Check stop-loss is defined
        if decision.stop_loss <= 0:
            logger.warning("Stop-loss not defined")
            return False

        # Check targets are defined
        if decision.target1 <= 0:
            logger.warning("Target not defined")
            return False

        return True


class TradingDecisionManager:
    """
    High-level manager for trading decisions
    Combines all analysis and manages decision flow
    """

    def __init__(self):
        self.claude_engine = ClaudeTradingEngine()
        self.daily_stats = {
            "winning_trades": 0,
            "losing_trades": 0,
            "total_trades": 0,
            "pnl_today": 0.0,
            "can_trade": True,
            "trades": []
        }
        self._last_reset_date = datetime.now().date()

    def reset_daily_stats(self):
        """Reset daily statistics (call at start of each trading day)"""
        today = datetime.now().date()
        if today != self._last_reset_date:
            self.daily_stats = {
                "winning_trades": 0,
                "losing_trades": 0,
                "total_trades": 0,
                "pnl_today": 0.0,
                "can_trade": True,
                "trades": []
            }
            self._last_reset_date = today
            logger.info("Daily stats reset for new trading day")

    def update_trade_result(self, pnl: float):
        """
        Update daily stats after a trade closes

        Args:
            pnl: Profit/loss from the trade
        """
        self.daily_stats["total_trades"] += 1
        self.daily_stats["pnl_today"] += pnl

        if pnl > 0:
            self.daily_stats["winning_trades"] += 1
        else:
            self.daily_stats["losing_trades"] += 1

        # Check if we should stop trading
        if self.daily_stats["losing_trades"] >= trading_config.max_losing_trades_per_day:
            self.daily_stats["can_trade"] = False
            logger.warning("STOP TRADING: Maximum losing trades reached")
        elif self.daily_stats["winning_trades"] >= trading_config.max_winning_trades_per_day:
            self.daily_stats["can_trade"] = False
            logger.info("STOP TRADING: Maximum winning trades reached - Book profits!")
        elif self.daily_stats["total_trades"] >= trading_config.max_total_trades_per_day:
            self.daily_stats["can_trade"] = False
            logger.info("STOP TRADING: Maximum total trades reached")

    def get_decision(
        self,
        instrument: str,
        current_price: float,
        cpr_data: Dict,
        technical_data: Dict,
        news_sentiment: Dict,
        market_context: Dict = None
    ) -> Optional[TradeDecision]:
        """
        Get a validated trade decision

        Args:
            instrument: NIFTY or BANKNIFTY
            current_price: Current spot price
            cpr_data: CPR levels
            technical_data: Technical analysis results
            news_sentiment: News sentiment
            market_context: Optional market context

        Returns:
            Validated TradeDecision or None
        """
        # Reset stats if new day
        self.reset_daily_stats()

        # Get decision from Claude
        decision = self.claude_engine.get_trade_decision(
            instrument=instrument,
            current_price=current_price,
            cpr_data=cpr_data,
            technical_data=technical_data,
            news_sentiment=news_sentiment,
            daily_stats=self.daily_stats,
            market_context=market_context
        )

        if decision is None:
            return None

        # Validate decision
        if not self.claude_engine.validate_decision(decision):
            logger.info("Decision failed validation, returning NO_TRADE")
            decision.action = TradeAction.NO_TRADE
            decision.reasoning += " [Decision failed validation checks]"

        return decision


# Convenience function
def get_ai_trade_decision(
    instrument: str,
    current_price: float,
    cpr_data: Dict,
    technical_data: Dict,
    news_sentiment: Dict
) -> Optional[TradeDecision]:
    """Quick function to get AI trade decision"""
    manager = TradingDecisionManager()
    return manager.get_decision(
        instrument=instrument,
        current_price=current_price,
        cpr_data=cpr_data,
        technical_data=technical_data,
        news_sentiment=news_sentiment
    )


if __name__ == "__main__":
    # Test with sample data
    print("=" * 60)
    print("CLAUDE TRADING ENGINE TEST")
    print("=" * 60)

    # Sample data
    sample_cpr = {
        "tc": 24550,
        "pivot": 24480,
        "bc": 24410,
        "r1": 24680,
        "r2": 24810,
        "s1": 24350,
        "s2": 24220,
        "cpr_width_pct": 0.0057,
        "day_type": "TRENDING",
        "price_position": "ABOVE_CPR"
    }

    sample_technical = {
        "RSI": {"value": 62, "signal": "NEUTRAL"},
        "MACD": {"signal": "BULLISH", "details": {"macd_line": 45, "signal_line": 38, "histogram": 7}},
        "EMA_Crossover": {"signal": "BULLISH", "details": {"bullish_alignments": 3, "above_200_ema": True}},
        "Bollinger_Bands": {"signal": "NEUTRAL", "details": {"percent_b": 0.65, "squeeze": False}},
        "ATR": {"value": 180, "details": {"volatility": "NORMAL", "suggested_stop_loss": 270}},
        "Stochastic": {"signal": "NEUTRAL", "details": {"stoch_k": 55, "stoch_d": 52}},
        "ADX": {"value": 28, "details": {"trend_strength": "STRONG", "trend_direction": "BULLISH"}},
        "VWAP": {"value": 24450, "signal": "BULLISH", "details": {"price_position": "ABOVE"}},
        "Volume": {"value": 1.2, "signal": "NEUTRAL", "details": {"is_spike": False}},
        "SuperTrend": {"signal": "BULLISH", "details": {"direction": "BULLISH"}},
        "summary": {
            "overall_signal": "BUY",
            "weighted_score": 0.8,
            "bullish_indicators": 6,
            "bearish_indicators": 1,
            "confidence": 0.7
        }
    }

    sample_news = {
        "overall_sentiment": "BULLISH",
        "sentiment_score": 0.35,
        "news_count": 15,
        "market_mood": "Bullish - Positive market sentiment",
        "confidence": 0.6,
        "top_headlines": [
            {"title": "FIIs turn net buyers, Nifty eyes new highs", "sentiment": "BULLISH"},
            {"title": "Banking stocks rally on credit growth data", "sentiment": "BULLISH"}
        ]
    }

    manager = TradingDecisionManager()
    decision = manager.get_decision(
        instrument="NIFTY",
        current_price=24580,
        cpr_data=sample_cpr,
        technical_data=sample_technical,
        news_sentiment=sample_news
    )

    if decision:
        print(f"\nDecision: {decision.action.value}")
        print(f"Instrument: {decision.instrument} {decision.instrument_type.value}")
        print(f"Strike: {decision.strike_price}")
        print(f"Confidence: {decision.confidence:.0%}")
        print(f"Entry: {decision.entry_price}")
        print(f"Stop Loss: {decision.stop_loss}")
        print(f"Target 1: {decision.target1}")
        print(f"Target 2: {decision.target2}")
        print(f"Lots: {decision.quantity}")
        print(f"R:R Ratio: {decision.risk_reward_ratio}")
        print(f"\nReasoning: {decision.reasoning}")
    else:
        print("No decision generated")
