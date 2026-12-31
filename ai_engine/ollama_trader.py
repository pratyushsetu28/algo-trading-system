"""
Ollama-based Trading Decision Engine
=====================================
Uses free open-source LLMs via Ollama for trading analysis.

Supported Models (all FREE):
- llama3.2:3b - Fast, good for quick analysis
- llama3.1:8b - Better reasoning, recommended
- mistral:7b - Good for financial analysis
- mixtral:8x7b - Best quality but slower
- qwen2.5:7b - Good multilingual support
- phi3:medium - Microsoft's compact model
- deepseek-coder:6.7b - Good for structured outputs

Install Ollama: https://ollama.ai
Run model: ollama run llama3.1:8b
"""
import json
from datetime import datetime
from typing import Dict, Optional, Any
from dataclasses import dataclass
from enum import Enum
from loguru import logger
import requests

import sys
sys.path.append('..')
from config.settings import trading_config, fno_config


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
    instrument: str
    instrument_type: InstrumentType
    strike_price: Optional[float]
    confidence: float
    entry_price: float
    stop_loss: float
    target1: float
    target2: float
    risk_reward_ratio: float
    reasoning: str


class OllamaTrader:
    """
    Trading decision engine using Ollama (free local LLMs)

    Setup:
    1. Install Ollama: curl -fsSL https://ollama.com/install.sh | sh
    2. Pull a model: ollama pull llama3.1:8b
    3. Ollama runs on http://localhost:11434 by default

    Models for trading (free):
    - llama3.1:8b (recommended - good balance)
    - mistral:7b (fast, good for analysis)
    - mixtral:8x7b (best quality, needs more RAM)
    """

    def __init__(
        self,
        model: str = "llama3.1:8b",
        base_url: str = "http://localhost:11434",
        timeout: int = 60
    ):
        self.model = model
        self.base_url = base_url
        self.timeout = timeout
        self.api_url = f"{base_url}/api/generate"

        # System prompt for trading
        self.system_prompt = """You are an expert Indian stock market trader specializing in Nifty and Bank Nifty F&O trading.
You analyze CPR (Central Pivot Range), technical indicators, and news sentiment to make trading decisions.

Trading Rules:
- Max 1 losing trade per day = STOP trading
- Max 2 winning trades per day = STOP trading
- Use strict stop loss and target levels
- Risk:Reward should be at least 1:1.5

When analyzing, consider:
1. CPR levels (TC, BC, Pivot) for support/resistance
2. Technical indicators (RSI, MACD, EMA, ADX, SuperTrend)
3. News sentiment (bullish/bearish market mood)
4. First hour market direction

Respond ONLY with a JSON object in this format:
{
    "action": "STRONG_BUY|BUY|HOLD|SELL|STRONG_SELL|NO_TRADE",
    "instrument_type": "FUT|CE|PE",
    "confidence": 0.0-1.0,
    "entry_price": number,
    "stop_loss": number,
    "target1": number,
    "target2": number,
    "reasoning": "brief explanation"
}"""

    def _is_available(self) -> bool:
        """Check if Ollama is running"""
        try:
            response = requests.get(f"{self.base_url}/api/tags", timeout=5)
            return response.status_code == 200
        except:
            return False

    def _call_ollama(self, prompt: str) -> Optional[str]:
        """Call Ollama API"""
        try:
            payload = {
                "model": self.model,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": 0.3,  # Lower for more deterministic
                    "num_predict": 500,
                }
            }

            response = requests.post(
                self.api_url,
                json=payload,
                timeout=self.timeout
            )

            if response.status_code == 200:
                return response.json().get('response', '')
            else:
                logger.error(f"Ollama API error: {response.status_code}")
                return None

        except requests.exceptions.ConnectionError:
            logger.error("Cannot connect to Ollama. Is it running? Start with: ollama serve")
            return None
        except Exception as e:
            logger.error(f"Ollama call failed: {e}")
            return None

    def _parse_response(self, response: str, instrument: str, ltp: float) -> Optional[TradeDecision]:
        """Parse JSON response from LLM"""
        try:
            # Find JSON in response
            start = response.find('{')
            end = response.rfind('}') + 1
            if start == -1 or end == 0:
                logger.error("No JSON found in response")
                return None

            json_str = response[start:end]
            data = json.loads(json_str)

            # Parse action
            action_str = data.get('action', 'HOLD').upper()
            action = TradeAction[action_str] if action_str in TradeAction.__members__ else TradeAction.HOLD

            # Parse instrument type
            inst_type_str = data.get('instrument_type', 'FUT').upper()
            if inst_type_str == 'CE':
                inst_type = InstrumentType.CALL_OPTION
            elif inst_type_str == 'PE':
                inst_type = InstrumentType.PUT_OPTION
            else:
                inst_type = InstrumentType.FUTURE

            # Get prices with defaults
            entry = float(data.get('entry_price', ltp))
            sl = float(data.get('stop_loss', ltp - 50 if action in [TradeAction.BUY, TradeAction.STRONG_BUY] else ltp + 50))
            t1 = float(data.get('target1', ltp + 100 if action in [TradeAction.BUY, TradeAction.STRONG_BUY] else ltp - 100))
            t2 = float(data.get('target2', t1 + 50 if action in [TradeAction.BUY, TradeAction.STRONG_BUY] else t1 - 50))

            # Calculate R:R
            risk = abs(entry - sl)
            reward = abs(t1 - entry)
            rr = reward / risk if risk > 0 else 1.0

            return TradeDecision(
                action=action,
                instrument=instrument,
                instrument_type=inst_type,
                strike_price=None,  # Can be enhanced for options
                confidence=float(data.get('confidence', 0.5)),
                entry_price=entry,
                stop_loss=sl,
                target1=t1,
                target2=t2,
                risk_reward_ratio=round(rr, 2),
                reasoning=data.get('reasoning', 'No reasoning provided')
            )

        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse JSON: {e}")
            return None
        except Exception as e:
            logger.error(f"Error parsing response: {e}")
            return None

    def get_trading_decision(
        self,
        instrument: str,
        market_data: Dict,
        cpr_analysis: Dict,
        technical_analysis: Dict,
        news_analysis: Dict
    ) -> Optional[TradeDecision]:
        """
        Get trading decision from Ollama LLM

        Args:
            instrument: NIFTY or BANKNIFTY
            market_data: Current price and OHLC
            cpr_analysis: CPR levels and signal
            technical_analysis: Technical indicators
            news_analysis: News sentiment

        Returns:
            TradeDecision or None
        """
        if not self._is_available():
            logger.warning("Ollama not available. Install from https://ollama.ai")
            return None

        ltp = market_data.get('ltp', 0)

        # Build analysis prompt
        prompt = f"""{self.system_prompt}

Current Market Analysis for {instrument}:

PRICE DATA:
- LTP: {ltp}
- Change: {market_data.get('change_pct', 0):.2f}%
- Day High: {market_data.get('high', ltp)}
- Day Low: {market_data.get('low', ltp)}

CPR ANALYSIS:
- Signal: {cpr_analysis.get('signal', 'NEUTRAL')}
- Position: {cpr_analysis.get('position', 'Unknown')}
- Day Type: {cpr_analysis.get('day_type', 'Unknown')}
- Levels: TC={cpr_analysis.get('levels', {}).get('tc', 'N/A')}, Pivot={cpr_analysis.get('levels', {}).get('pivot', 'N/A')}, BC={cpr_analysis.get('levels', {}).get('bc', 'N/A')}
- Suggested SL: {cpr_analysis.get('stop_loss', 'N/A')}
- Suggested Target: {cpr_analysis.get('target1', 'N/A')}

TECHNICAL INDICATORS:
- Overall Signal: {technical_analysis.get('signal', 'NEUTRAL')}
- Score: {technical_analysis.get('score', 0)}
- RSI: {technical_analysis.get('indicators', {}).get('rsi', {}).get('value', 'N/A')}
- MACD: {technical_analysis.get('indicators', {}).get('macd', {}).get('signal', 'N/A')}
- ADX: {technical_analysis.get('indicators', {}).get('adx', {}).get('value', 'N/A')} ({technical_analysis.get('indicators', {}).get('adx', {}).get('trend_strength', 'N/A')})
- SuperTrend: {technical_analysis.get('indicators', {}).get('supertrend', {}).get('signal', 'N/A')}
- Buy Signals: {technical_analysis.get('buy_signals', 0)} / Sell Signals: {technical_analysis.get('sell_signals', 0)}

NEWS SENTIMENT:
- Signal: {news_analysis.get('signal', 'HOLD')}
- Market Mood: {news_analysis.get('market_mood', 'Unknown')}
- Sentiment Score: {news_analysis.get('sentiment_score', 0)}
- Bullish News: {news_analysis.get('bullish_count', 0)} / Bearish: {news_analysis.get('bearish_count', 0)}

Based on this analysis, provide your trading recommendation in JSON format."""

        # Call Ollama
        response = self._call_ollama(prompt)
        if not response:
            return None

        # Parse response
        return self._parse_response(response, instrument, ltp)

    def analyze_market(self, instrument: str = "NIFTY") -> Dict:
        """
        Quick market analysis without full trade recommendation
        """
        if not self._is_available():
            return {"error": "Ollama not available"}

        prompt = f"""Analyze the current market conditions for {instrument} briefly.
Focus on:
1. Overall market sentiment
2. Key levels to watch
3. Trading bias (bullish/bearish/neutral)

Keep response under 100 words."""

        response = self._call_ollama(prompt)
        return {
            "instrument": instrument,
            "analysis": response or "Analysis unavailable",
            "model": self.model,
            "timestamp": datetime.now().isoformat()
        }


class HuggingFaceTrader:
    """
    Alternative: Use Hugging Face's free inference API
    Free tier: 1000 requests/day

    Models available for free:
    - microsoft/DialoGPT-medium
    - facebook/blenderbot-400M-distill
    - google/flan-t5-base
    """

    def __init__(self, api_key: str = None):
        self.api_key = api_key or ""
        self.api_url = "https://api-inference.huggingface.co/models/"
        self.model = "google/flan-t5-base"  # Free, good for Q&A

    def get_trading_decision(self, prompt: str) -> Optional[str]:
        """Get response from HuggingFace free API"""
        try:
            headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}

            response = requests.post(
                f"{self.api_url}{self.model}",
                headers=headers,
                json={"inputs": prompt},
                timeout=30
            )

            if response.status_code == 200:
                result = response.json()
                if isinstance(result, list) and len(result) > 0:
                    return result[0].get('generated_text', '')
            return None

        except Exception as e:
            logger.error(f"HuggingFace API error: {e}")
            return None


# Quick test
if __name__ == "__main__":
    print("=" * 60)
    print("OLLAMA TRADER TEST")
    print("=" * 60)

    trader = OllamaTrader(model="llama3.2:3b")  # Use smaller model for test

    if not trader._is_available():
        print("\nOllama is not running!")
        print("To set up:")
        print("  1. Install: curl -fsSL https://ollama.com/install.sh | sh")
        print("  2. Start: ollama serve")
        print("  3. Pull model: ollama pull llama3.1:8b")
    else:
        print("\nOllama is running!")
        print(f"Model: {trader.model}")

        # Test quick analysis
        print("\nTesting quick analysis...")
        result = trader.analyze_market("NIFTY")
        print(f"Analysis: {result}")
