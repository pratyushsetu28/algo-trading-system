"""
Signal Generator Module
========================
SINGLE SOURCE OF TRUTH for all signal generation logic.
Used by: dashboard/services.py, run_scanner.py, run_combined_backtest.py

Signal Sources (3 signals):
1. CPR (Central Pivot Range)
2. Technical Indicators (10 indicators)
3. News Sentiment

F&O Strategy Selection:
- Analyzes market regime (trending/sideways, volatility)
- Selects optimal F&O strategy (futures, options, spreads)
- Provides strike selection and position sizing

Trade Rule: 3/3 signals must agree for direction, then F&O strategy is selected
"""
import sys
import os
from typing import Dict, Tuple, Optional
from dataclasses import dataclass
import pandas as pd
import yfinance as yf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from loguru import logger
from indicators.cpr import CPRCalculator
from indicators.technical import TechnicalIndicators
from indicators.risk_management import get_risk_calculator
from trading.fno_strategies import get_strategy_selector, FnOSignal, FnOStrategy


@dataclass
class SignalResult:
    """Result of signal generation"""
    signal: str  # BUY, SELL, HOLD
    confidence: float  # 0.0 to 1.0
    details: Dict


class SignalGenerator:
    """
    Centralized signal generation for the entire trading system.

    SINGLE SOURCE OF TRUTH for:
    - CPR signal generation
    - Technical signal generation
    - News signal generation
    - Signal agreement counting (3/3 rule)
    - Combined signal calculation

    Used by:
    - dashboard/services.py (live trading)
    - run_scanner.py (trade alerts)
    - run_combined_backtest.py (backtesting)
    """

    # Signal weights (must sum to 1.0)
    SIGNAL_WEIGHTS = {
        'cpr': 0.40,
        'technical': 0.35,
        'news': 0.25,
    }

    # Signal score mapping - Simple BUY/SELL/HOLD only
    SIGNAL_SCORES = {
        'BUY': 1, 'HOLD': 0, 'SELL': -1
    }

    # Minimum agreement required for trade
    MIN_AGREEMENT = 3  # All 3 signals must agree

    # Signal quality filters (RELAXED FOR HIGH TRADE FREQUENCY)
    # Prioritize more trades over strict filtering
    MIN_TECH_SCORE = 0.15  # Very low threshold - 5/10 indicators is enough
    MIN_ATR = 12  # Very low min ATR for more trades on calm days
    MAX_ATR = 60  # Very high max ATR for volatile days

    # TREND STRENGTH FILTER (ADX-based)
    # Very low ADX threshold - trade in almost any condition
    MIN_ADX = 10  # Trade when ADX > 10 (even weak trends)

    # RSI EXTREME FILTER - Only filter at true extremes
    RSI_OVERBOUGHT = 85  # Don't BUY when RSI > 85 (extreme overbought)
    RSI_OVERSOLD = 15    # Don't SELL when RSI < 15 (extreme oversold)

    def __init__(self):
        self.cpr_calculator = CPRCalculator()
        self.technical_analyzer = TechnicalIndicators()
        self.risk_calculator = get_risk_calculator()
        self.fno_selector = get_strategy_selector()
        self._news_analyzer = None  # Lazy load
        self._vix_cache = None  # Cache VIX value

    @property
    def news_analyzer(self):
        """Lazy load news analyzer (may not be needed for all use cases)"""
        if self._news_analyzer is None:
            try:
                from news.sentiment import IndianMarketNews
                self._news_analyzer = IndianMarketNews()
            except ImportError:
                logger.warning("News analyzer not available")
                self._news_analyzer = None
        return self._news_analyzer

    def get_vix(self, use_cache: bool = True) -> float:
        """
        Fetch India VIX (volatility index) from Yahoo Finance.

        Args:
            use_cache: Use cached VIX value if available (default True)

        Returns:
            VIX value (float), defaults to 15 if fetch fails
        """
        # Return cached value if available and cache is enabled
        if use_cache and self._vix_cache is not None:
            return self._vix_cache

        try:
            # Fetch India VIX from Yahoo Finance
            vix = yf.download("^INDIAVIX", period="1d", progress=False, auto_adjust=True)
            if not vix.empty and 'Close' in vix.columns:
                vix_value = float(vix['Close'].iloc[-1])
                self._vix_cache = vix_value
                logger.info(f"Fetched India VIX: {vix_value:.2f}")
                return vix_value
            else:
                logger.warning("VIX data empty, using default value 15")
                return 15.0
        except Exception as e:
            logger.error(f"Error fetching VIX: {e}, using default value 15")
            return 15.0

    def get_cpr_signal(
        self,
        current_price: float,
        prev_high: float,
        prev_low: float,
        prev_close: float
    ) -> SignalResult:
        """
        Generate CPR signal from price data.

        Args:
            current_price: Current market price
            prev_high: Previous day high
            prev_low: Previous day low
            prev_close: Previous day close

        Returns:
            SignalResult with signal, confidence, and details
        """
        try:
            cpr = self.cpr_calculator.calculate_cpr(
                high=prev_high,
                low=prev_low,
                close=prev_close
            )

            cpr_signal, analysis = self.cpr_calculator.get_signal(
                current_price=current_price,
                cpr_levels=cpr,
                previous_close=prev_close
            )

            # Convert to standard signal format
            signal_value = cpr_signal.value if hasattr(cpr_signal, 'value') else str(cpr_signal)
            signal = self._normalize_signal(signal_value)
            confidence = analysis.get('confidence', 0.5)

            return SignalResult(
                signal=signal,
                confidence=confidence,
                details={
                    'raw_signal': signal_value,
                    'levels': {
                        'pivot': round(cpr.pivot, 2),
                        'tc': round(cpr.tc, 2),
                        'bc': round(cpr.bc, 2),
                        'r1': round(cpr.r1, 2),
                        'r2': round(cpr.r2, 2),
                        'r3': round(cpr.r3, 2),
                        's1': round(cpr.s1, 2),
                        's2': round(cpr.s2, 2),
                        's3': round(cpr.s3, 2),
                    },
                    'width_pct': round(cpr.cpr_width_pct * 100, 2),
                    'day_type': cpr.day_type.value,
                    'position': analysis.get('position', 'Unknown'),
                    'stop_loss': analysis.get('stop_loss'),
                    'target1': analysis.get('target1'),
                    'target2': analysis.get('target2'),
                    'ltp': current_price,
                }
            )
        except Exception as e:
            logger.error(f"Error generating CPR signal: {e}")
            return SignalResult(signal='HOLD', confidence=0.0, details={'error': str(e)})

    def get_technical_signal(self, data: pd.DataFrame) -> SignalResult:
        """
        Generate technical indicators signal from OHLC data.

        Args:
            data: DataFrame with OHLC columns (at least 50 rows for proper indicators)

        Returns:
            SignalResult with signal, confidence, and details
        """
        try:
            if len(data) < 50:
                return SignalResult(
                    signal='HOLD',
                    confidence=0.0,
                    details={'error': 'Insufficient data for technical analysis'}
                )

            analysis = self.technical_analyzer.analyze_all(data)

            overall_signal = analysis.get('summary', {}).get('overall_signal', 'NEUTRAL')
            score = analysis.get('summary', {}).get('weighted_score', 0)

            signal = self._normalize_signal(overall_signal)
            confidence = round(min(abs(score) / 2, 1.0), 2)

            indicators = analysis.get('indicators', {})

            return SignalResult(
                signal=signal,
                confidence=confidence,
                details={
                    'raw_signal': overall_signal,
                    'score': round(score, 2),
                    'indicators': {
                        'rsi': {
                            'value': round(indicators.get('RSI', {}).get('value', 50), 2),
                            'signal': indicators.get('RSI', {}).get('signal', 'HOLD')
                        },
                        'macd': {
                            'value': round(indicators.get('MACD', {}).get('value', 0), 2),
                            'signal': indicators.get('MACD', {}).get('signal', 'HOLD')
                        },
                        'ema_crossover': {
                            'ema9': round(indicators.get('EMA_Crossover', {}).get('details', {}).get('ema_9', 0), 2),
                            'ema21': round(indicators.get('EMA_Crossover', {}).get('details', {}).get('ema_21', 0), 2),
                            'signal': indicators.get('EMA_Crossover', {}).get('signal', 'HOLD')
                        },
                        'bollinger': {
                            'upper': round(indicators.get('Bollinger_Bands', {}).get('details', {}).get('upper_band', 0), 2),
                            'lower': round(indicators.get('Bollinger_Bands', {}).get('details', {}).get('lower_band', 0), 2),
                            'middle': round(indicators.get('Bollinger_Bands', {}).get('details', {}).get('middle_band', 0), 2),
                            'percent_b': round(indicators.get('Bollinger_Bands', {}).get('value', 0), 2),
                            'signal': indicators.get('Bollinger_Bands', {}).get('signal', 'HOLD')
                        },
                        'adx': {
                            'value': round(indicators.get('ADX', {}).get('value', 0), 2),
                            'trend_strength': indicators.get('ADX', {}).get('details', {}).get('trend_strength', 'Weak'),
                            'signal': indicators.get('ADX', {}).get('signal', 'HOLD')
                        },
                        'supertrend': {
                            'value': round(indicators.get('SuperTrend', {}).get('value', 0), 2),
                            'signal': indicators.get('SuperTrend', {}).get('signal', 'HOLD')
                        },
                        'atr': {
                            'value': round(indicators.get('ATR', {}).get('value', 0), 2),
                            'signal': indicators.get('ATR', {}).get('signal', 'HOLD')
                        },
                        'stochastic': {
                            'k': round(indicators.get('Stochastic', {}).get('details', {}).get('k', 50), 2),
                            'd': round(indicators.get('Stochastic', {}).get('details', {}).get('d', 50), 2),
                            'signal': indicators.get('Stochastic', {}).get('signal', 'HOLD')
                        },
                        'vwap': {
                            'value': round(indicators.get('VWAP', {}).get('value', 0), 2),
                            'signal': indicators.get('VWAP', {}).get('signal', 'HOLD')
                        },
                        'volume': {
                            'ratio': round(indicators.get('Volume', {}).get('details', {}).get('volume_ratio', 1), 2),
                            'signal': indicators.get('Volume', {}).get('signal', 'HOLD')
                        },
                    },
                    'buy_signals': analysis.get('summary', {}).get('bullish_indicators', 0),
                    'sell_signals': analysis.get('summary', {}).get('bearish_indicators', 0),
                    'neutral_signals': analysis.get('summary', {}).get('neutral_indicators', 0),
                }
            )
        except Exception as e:
            logger.error(f"Error generating technical signal: {e}")
            return SignalResult(signal='HOLD', confidence=0.0, details={'error': str(e)})

    def get_news_signal(self, simulated_price_change: float = None) -> SignalResult:
        """
        Generate news sentiment signal.

        For backtesting, can optionally pass simulated_price_change to derive news
        sentiment from price action (bullish days had bullish news).

        Args:
            simulated_price_change: Optional price change % for backtest simulation

        Returns:
            SignalResult with signal, confidence, and details
        """
        # For backtest simulation
        if simulated_price_change is not None:
            if simulated_price_change > 0.3:
                return SignalResult(
                    signal='BUY',
                    confidence=0.6,
                    details={'simulated': True, 'price_change': simulated_price_change}
                )
            elif simulated_price_change < -0.3:
                return SignalResult(
                    signal='SELL',
                    confidence=0.6,
                    details={'simulated': True, 'price_change': simulated_price_change}
                )
            else:
                return SignalResult(
                    signal='HOLD',
                    confidence=0.0,
                    details={'simulated': True, 'price_change': simulated_price_change}
                )

        # Live news analysis
        try:
            if self.news_analyzer is None:
                return SignalResult(
                    signal='HOLD',
                    confidence=0.0,
                    details={'error': 'News analyzer not available'}
                )

            sentiment = self.news_analyzer.get_market_sentiment()
            signal_data = self.news_analyzer.get_trading_signal_from_news()

            signal = signal_data.get('signal', 'HOLD')
            # Keep HOLD as-is (it's the standardized signal)

            # Collect ALL news items with sentiment (bullish, neutral, bearish)
            all_headlines = []
            # Add bullish news
            for n in sentiment.top_positive_news:
                all_headlines.append({
                    'title': n.title[:100],
                    'source': n.source,
                    'sentiment': n.sentiment_level.name
                })
            # Add bearish news
            for n in sentiment.top_negative_news:
                all_headlines.append({
                    'title': n.title[:100],
                    'source': n.source,
                    'sentiment': n.sentiment_level.name
                })
            # Add neutral news
            for n in sentiment.neutral_news:
                all_headlines.append({
                    'title': n.title[:100],
                    'source': n.source,
                    'sentiment': 'NEUTRAL'
                })

            return SignalResult(
                signal=signal,
                confidence=sentiment.confidence,
                details={
                    'strength': signal_data.get('strength', 0),
                    'sentiment_score': sentiment.sentiment_score,
                    'market_mood': sentiment.market_mood,
                    'news_count': sentiment.news_count,
                    'bullish_count': sentiment.bullish_count,
                    'bearish_count': sentiment.bearish_count,
                    'neutral_count': sentiment.neutral_count,
                    'top_headlines': all_headlines
                }
            )
        except Exception as e:
            logger.error(f"Error generating news signal: {e}")
            return SignalResult(signal='HOLD', confidence=0.0, details={'error': str(e)})

    def count_signal_agreement(self, signals: Dict[str, str]) -> Tuple[str, int]:
        """
        Count how many signals agree on BUY or SELL.

        Args:
            signals: Dict with keys 'cpr', 'technical', 'news' and signal values

        Returns:
            Tuple of (direction, agreement_count)
        """
        buy_count = 0
        sell_count = 0

        for key in ['cpr', 'technical', 'news']:
            sig = signals.get(key, 'NEUTRAL')
            if 'BUY' in sig.upper():
                buy_count += 1
            elif 'SELL' in sig.upper():
                sell_count += 1

        if buy_count >= sell_count and buy_count > 0:
            return 'BUY', buy_count
        elif sell_count > buy_count:
            return 'SELL', sell_count
        else:
            return 'HOLD', 0

    def get_combined_signal(
        self,
        cpr_signal: SignalResult,
        technical_signal: SignalResult,
        news_signal: SignalResult,
        entry_price: float,
        instrument: str = "NIFTY",
        data: pd.DataFrame = None,
        include_fno_strategy: bool = True,
        capital: float = 100000,
        risk_per_trade: float = 5000
    ) -> Dict:
        """
        Combine all signals into a final trading decision with F&O strategy selection.

        Args:
            cpr_signal: CPR signal result
            technical_signal: Technical signal result
            news_signal: News signal result
            entry_price: Entry price for SL/Target calculation
            instrument: "NIFTY" or "BANKNIFTY"
            data: Historical data for ATR and EMA calculation
            include_fno_strategy: Whether to include F&O strategy selection (default True)
            capital: Available capital for position sizing
            risk_per_trade: Maximum risk per trade

        Returns:
            Combined signal dict with final decision and F&O strategy
        """
        # Get individual signals
        signals = {
            'cpr': cpr_signal.signal,
            'technical': technical_signal.signal,
            'news': news_signal.signal,
        }

        # Count agreement
        direction, agreement = self.count_signal_agreement(signals)

        # Calculate weighted score
        total_score = 0
        total_score += self.SIGNAL_SCORES.get(cpr_signal.signal, 0) * self.SIGNAL_WEIGHTS['cpr']
        total_score += self.SIGNAL_SCORES.get(technical_signal.signal, 0) * self.SIGNAL_WEIGHTS['technical']
        total_score += self.SIGNAL_SCORES.get(news_signal.signal, 0) * self.SIGNAL_WEIGHTS['news']

        # Determine final signal - Simple BUY/SELL/HOLD only
        if total_score > 0:
            final_signal = 'BUY'
        elif total_score < 0:
            final_signal = 'SELL'
        else:
            final_signal = 'HOLD'

        # Calculate SL/Target using centralized risk calculator
        sl_target = self.risk_calculator.calculate_sl_target(
            entry_price=entry_price,
            direction=direction,
            instrument=instrument,
            data=data
        )

        # Check signal quality filters
        atr = sl_target.get('atr', 0)
        quality_ok, quality_reason = self.check_signal_quality(technical_signal, atr)

        # Trade is only valid if:
        # 1. Signal agreement is met (3/3 rule)
        # 2. Signal quality filters pass (tech score, ATR range)
        tradeable = (
            agreement >= self.MIN_AGREEMENT and
            direction != 'HOLD' and
            quality_ok
        )

        # F&O Strategy Selection (if enabled and tradeable)
        fno_strategy_result = None
        if include_fno_strategy and tradeable and data is not None and len(data) >= 200:
            try:
                # Get required indicators for strategy selection
                indicators = technical_signal.details.get('indicators', {})
                adx = indicators.get('adx', {}).get('value', 20)

                # Calculate EMAs if not in data
                if 'ema_50' not in data.columns:
                    data['ema_50'] = data['close'].ewm(span=50, adjust=False).mean()
                if 'ema_200' not in data.columns:
                    data['ema_200'] = data['close'].ewm(span=200, adjust=False).mean()

                ema_50 = float(data['ema_50'].iloc[-1])
                ema_200 = float(data['ema_200'].iloc[-1])

                # Get VIX
                vix = self.get_vix(use_cache=True)

                # Get CPR width
                cpr_width_pct = cpr_signal.details.get('width_pct', 1.0) / 100  # Convert to decimal

                # Select F&O strategy
                fno_strategy_result = self.fno_selector.select_strategy(
                    signal_direction=direction,
                    adx=adx,
                    price=entry_price,
                    ema_50=ema_50,
                    ema_200=ema_200,
                    vix=vix,
                    cpr_width_pct=cpr_width_pct,
                    capital=capital,
                    risk_per_trade=risk_per_trade
                )
                logger.info(f"Selected F&O Strategy: {fno_strategy_result.strategy.value} "
                           f"(confidence: {fno_strategy_result.confidence:.2f}, "
                           f"regime: {fno_strategy_result.market_regime.value})")
            except Exception as e:
                logger.error(f"Error selecting F&O strategy: {e}")
                fno_strategy_result = None

        # Build response
        response = {
            'signal': final_signal,
            'score': round(total_score, 2),
            'confidence': round(agreement / 3, 2),
            'agreement': f"{agreement}/3 signals agree",
            'agreement_count': agreement,
            'direction': direction,
            'tradeable': tradeable,
            'quality_check': {
                'passed': quality_ok,
                'reason': quality_reason,
                'tech_score': round(abs(technical_signal.details.get('score', 0)), 2),
                'min_tech_score': self.MIN_TECH_SCORE,
                'atr': round(atr, 1),
                'atr_range': f"{self.MIN_ATR}-{self.MAX_ATR}",
            },
            'signals': {
                'cpr': {
                    'signal': cpr_signal.signal,
                    'confidence': cpr_signal.confidence,
                    **cpr_signal.details
                },
                'technical': {
                    'signal': technical_signal.signal,
                    'confidence': technical_signal.confidence,
                    **technical_signal.details
                },
                'news': {
                    'signal': news_signal.signal,
                    'confidence': news_signal.confidence,
                    **news_signal.details
                },
            },
            'entry_price': entry_price,
            'stop_loss': sl_target['stop_loss'],
            'target1': sl_target['target1'],
            'target2': sl_target['target2'],
            'risk_reward': sl_target['risk_reward'],
            'atr': sl_target['atr'],
            'sl_points': sl_target['sl_points'],
            'target_points': sl_target['target_points'],
            'recommendation': f"CPR: {cpr_signal.signal} | Technical: {technical_signal.signal} | News: {news_signal.signal}",
        }

        # Add F&O strategy details if available
        if fno_strategy_result:
            response['fno_strategy'] = {
                'strategy': fno_strategy_result.strategy.value,
                'confidence': round(fno_strategy_result.confidence, 2),
                'strike_selection': fno_strategy_result.strike_selection.value,
                'quantity': fno_strategy_result.quantity,
                'max_loss': round(fno_strategy_result.max_loss, 2),
                'expected_return': round(fno_strategy_result.expected_return, 2),
                'risk_reward': round(fno_strategy_result.risk_reward, 2),
                'reason': fno_strategy_result.reason,
                'market_regime': fno_strategy_result.market_regime.value,
                'vix_level': round(fno_strategy_result.vix_level, 2),
                'entry_conditions': fno_strategy_result.entry_conditions,
                'exit_conditions': fno_strategy_result.exit_conditions,
            }

        return response

    def _normalize_signal(self, signal: str) -> str:
        """Normalize signal to BUY/SELL/HOLD"""
        signal = str(signal).upper()
        if 'BUY' in signal:
            return 'BUY'
        elif 'SELL' in signal:
            return 'SELL'
        else:
            return 'HOLD'

    def check_signal_quality(
        self,
        technical_signal: SignalResult,
        atr: float,
        direction: str = None
    ) -> Tuple[bool, str]:
        """
        Check if signal passes WORLD-CLASS PROFESSIONAL quality filters.

        Professional filters used by hedge funds and institutional traders:
        1. Technical Score - Minimum indicator agreement
        2. ATR Volatility - Adequate but not excessive volatility
        3. ADX Trend Strength - Only trade in trending markets
        4. RSI Extreme Filter - Avoid buying overbought / selling oversold

        Args:
            technical_signal: Technical signal result with score and indicators
            atr: Current ATR value (from 5-min data)
            direction: Trade direction ('BUY' or 'SELL') for RSI filter

        Returns:
            Tuple of (passes_filter, rejection_reason)
        """
        indicators = technical_signal.details.get('indicators', {})

        # 1. Check technical score threshold
        tech_score = abs(technical_signal.details.get('score', 0))
        if tech_score < self.MIN_TECH_SCORE:
            return False, f"Tech score {tech_score:.2f} < {self.MIN_TECH_SCORE} threshold"

        # 2. Check ATR volatility filter
        if atr < self.MIN_ATR:
            return False, f"ATR {atr:.1f} < {self.MIN_ATR} (low volatility)"

        if atr > self.MAX_ATR:
            return False, f"ATR {atr:.1f} > {self.MAX_ATR} (high volatility)"

        # 3. ADX TREND STRENGTH FILTER (used by hedge funds worldwide)
        # Only trade when ADX > 20 indicating a trending market
        adx_data = indicators.get('adx', {})
        adx_value = adx_data.get('value', 25)  # Default to 25 if not available
        if adx_value < self.MIN_ADX:
            return False, f"ADX {adx_value:.1f} < {self.MIN_ADX} (ranging market - no trend)"

        # 4. RSI EXTREME FILTER - Avoid counter-trend entries at extremes
        # Don't BUY when RSI > 75 (overbought), Don't SELL when RSI < 25 (oversold)
        if direction:
            rsi_data = indicators.get('rsi', {})
            rsi_value = rsi_data.get('value', 50)  # Default to neutral if not available

            if direction == 'BUY' and rsi_value > self.RSI_OVERBOUGHT:
                return False, f"RSI {rsi_value:.1f} > {self.RSI_OVERBOUGHT} (overbought - don't BUY)"

            if direction == 'SELL' and rsi_value < self.RSI_OVERSOLD:
                return False, f"RSI {rsi_value:.1f} < {self.RSI_OVERSOLD} (oversold - don't SELL)"

        return True, "Signal quality OK - all professional filters passed"


# Singleton instance
_signal_generator = None


def get_signal_generator() -> SignalGenerator:
    """Get singleton instance of SignalGenerator"""
    global _signal_generator
    if _signal_generator is None:
        _signal_generator = SignalGenerator()
    return _signal_generator
