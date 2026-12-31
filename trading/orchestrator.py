"""
Main Trading Orchestrator
Coordinates all components for positional trading of Nifty/BankNifty F&O
Uses daily data and holds positions for multiple days
"""
import time
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from enum import Enum
import json
import schedule
from loguru import logger

import sys
sys.path.append('..')

from config.settings import (
    trading_config, fno_config, kite_config
)
from kite_api.client import KiteClient, get_kite_client
from indicators.cpr import CPRCalculator, CPRLevels, CPRSignal
from indicators.technical import TechnicalIndicators
from news.sentiment import IndianMarketNews, SentimentAnalysis
from ai_engine.claude_trader import (
    TradingDecisionManager, TradeDecision, TradeAction, InstrumentType
)


class TradingMode(Enum):
    """Trading mode"""
    PAPER = "PAPER"  # Paper trading (no real orders)
    LIVE = "LIVE"    # Live trading with real orders


class PositionStatus(Enum):
    """Position status"""
    NONE = "NONE"
    OPEN_LONG = "OPEN_LONG"
    OPEN_SHORT = "OPEN_SHORT"


@dataclass
class Position:
    """Current open position"""
    instrument: str
    instrument_type: InstrumentType
    strike_price: Optional[float]
    entry_price: float
    quantity: int
    stop_loss: float
    target: float
    entry_time: datetime
    order_id: str = ""
    status: PositionStatus = PositionStatus.NONE
    pnl: float = 0
    trailing_sl: float = 0

    def to_dict(self) -> Dict:
        return {
            "instrument": self.instrument,
            "instrument_type": self.instrument_type.value,
            "strike_price": self.strike_price,
            "entry_price": self.entry_price,
            "quantity": self.quantity,
            "stop_loss": self.stop_loss,
            "target": self.target,
            "entry_time": self.entry_time.isoformat(),
            "order_id": self.order_id,
            "status": self.status.value,
            "pnl": self.pnl,
            "trailing_sl": self.trailing_sl
        }


@dataclass
class DailyReport:
    """Daily trading report"""
    date: str
    total_trades: int = 0
    winning_trades: int = 0
    losing_trades: int = 0
    total_pnl: float = 0
    max_profit: float = 0
    max_loss: float = 0
    stopped_reason: str = ""
    trades: List[Dict] = field(default_factory=list)

    def to_dict(self) -> Dict:
        return {
            "date": self.date,
            "total_trades": self.total_trades,
            "winning_trades": self.winning_trades,
            "losing_trades": self.losing_trades,
            "total_pnl": round(self.total_pnl, 2),
            "win_rate": round((self.winning_trades / self.total_trades * 100) if self.total_trades > 0 else 0, 1),
            "max_profit": round(self.max_profit, 2),
            "max_loss": round(self.max_loss, 2),
            "stopped_reason": self.stopped_reason,
            "trades": self.trades
        }


class TradingOrchestrator:
    """
    Main orchestrator for the trading system
    Coordinates: Kite API, CPR, Technical Analysis, News, Claude AI
    """

    def __init__(
        self,
        mode: TradingMode = TradingMode.PAPER,
        instruments: List[str] = None
    ):
        self.mode = mode
        self.instruments = instruments or trading_config.instruments

        # Initialize components
        self.kite_client = get_kite_client() if kite_config.api_key else None
        self.cpr_calculator = CPRCalculator()
        self.technical_analyzer = TechnicalIndicators()
        self.news_analyzer = IndianMarketNews()
        self.decision_manager = TradingDecisionManager()

        # State
        self.is_running = False
        self.current_positions: Dict[str, Position] = {}
        self.daily_report = DailyReport(date=datetime.now().strftime("%Y-%m-%d"))
        self._last_report_date = datetime.now().date()

        # Cache
        self._cpr_cache: Dict[str, CPRLevels] = {}
        self._technical_cache: Dict[str, Dict] = {}
        self._news_cache: Optional[Dict] = None
        self._last_news_fetch: Optional[datetime] = None

        logger.info(f"Trading Orchestrator initialized in {mode.value} mode")
        logger.info(f"Instruments: {self.instruments}")

    def _reset_daily_state(self):
        """Reset state for new trading day"""
        today = datetime.now().date()
        if today != self._last_report_date:
            # Save previous day's report
            if self.daily_report.total_trades > 0:
                logger.info(f"Day ended: {self.daily_report.to_dict()}")

            # Reset for new day
            self.daily_report = DailyReport(date=today.strftime("%Y-%m-%d"))
            self.decision_manager.reset_daily_stats()
            self._cpr_cache = {}
            self._technical_cache = {}
            self._last_report_date = today
            logger.info("Daily state reset for new trading day")

    def _is_trading_time(self) -> Tuple[bool, str]:
        """Check if it's valid trading time"""
        now = datetime.now()

        # Weekend check
        if now.weekday() >= 5:
            return False, "Weekend - Market closed"

        # Parse trading hours
        market_open = datetime.strptime(trading_config.market_open, "%H:%M").time()
        trading_start = datetime.strptime(trading_config.trading_start, "%H:%M").time()
        no_new_trades = datetime.strptime(trading_config.no_new_trades_after, "%H:%M").time()
        square_off = datetime.strptime(trading_config.square_off_time, "%H:%M").time()
        market_close = datetime.strptime(trading_config.market_close, "%H:%M").time()

        current_time = now.time()

        if current_time < market_open:
            return False, "Pre-market"
        elif current_time < trading_start:
            return False, "Waiting for initial volatility to settle"
        elif current_time > no_new_trades:
            return False, "No new trades - approaching close"
        elif current_time > market_close:
            return False, "Market closed"
        else:
            return True, "Trading time"

    def _can_take_new_trade(self) -> Tuple[bool, str]:
        """Check if we can take a new trade based on daily limits"""
        stats = self.decision_manager.daily_stats

        if stats["losing_trades"] >= trading_config.max_losing_trades_per_day:
            return False, f"Max losing trades ({trading_config.max_losing_trades_per_day}) reached - STOP"

        if stats["winning_trades"] >= trading_config.max_winning_trades_per_day:
            return False, f"Max winning trades ({trading_config.max_winning_trades_per_day}) reached - Book profits!"

        if stats["total_trades"] >= trading_config.max_total_trades_per_day:
            return False, f"Max total trades ({trading_config.max_total_trades_per_day}) reached"

        # Check max daily loss
        if stats["pnl_today"] <= -trading_config.max_daily_loss:
            return False, f"Max daily loss (₹{trading_config.max_daily_loss}) hit - STOP"

        return True, "Can trade"

    def _get_spot_price(self, instrument: str) -> float:
        """Get current spot price for instrument"""
        if self.kite_client and self.mode == TradingMode.LIVE:
            try:
                ltp = self.kite_client.get_ltp([instrument], "NSE")
                return ltp.get(instrument, 0)
            except Exception as e:
                logger.error(f"Error getting LTP for {instrument}: {e}")
                return 0
        else:
            # Paper trading - return mock price
            # In production, this should fetch from a data source
            logger.warning(f"Using mock price for {instrument}")
            return 24500 if instrument == "NIFTY" else 52000

    def _get_historical_data(self, instrument: str, days: int = 100) -> Optional[Dict]:
        """Get historical data for analysis"""
        if self.kite_client:
            try:
                # Map instrument to tradable symbol
                symbol_map = {
                    "NIFTY": "NIFTY 50",
                    "BANKNIFTY": "NIFTY BANK"
                }
                symbol = symbol_map.get(instrument, instrument)

                df = self.kite_client.get_historical_data(
                    symbol=symbol,
                    interval="day",
                    from_date=datetime.now() - timedelta(days=days),
                    to_date=datetime.now(),
                    exchange="NSE"
                )
                return df
            except Exception as e:
                logger.error(f"Error getting historical data: {e}")
                return None
        return None

    def _calculate_cpr(self, instrument: str) -> Optional[CPRLevels]:
        """Calculate CPR levels for instrument"""
        # Check cache first
        cache_key = f"{instrument}_{datetime.now().strftime('%Y-%m-%d')}"
        if cache_key in self._cpr_cache:
            return self._cpr_cache[cache_key]

        # Get previous day's OHLC
        if self.kite_client:
            ohlc = self.kite_client.get_previous_day_ohlc(instrument, "NSE")
            if ohlc:
                cpr = self.cpr_calculator.calculate_cpr(
                    high=ohlc['high'],
                    low=ohlc['low'],
                    close=ohlc['close']
                )
                self._cpr_cache[cache_key] = cpr
                return cpr

        # Fallback - try historical data
        df = self._get_historical_data(instrument, 5)
        if df is not None and not df.empty:
            cpr = self.cpr_calculator.calculate_cpr_from_df(df.iloc[:-1])  # Exclude today
            self._cpr_cache[cache_key] = cpr
            return cpr

        logger.error(f"Could not calculate CPR for {instrument}")
        return None

    def _get_technical_analysis(self, instrument: str) -> Optional[Dict]:
        """Get technical analysis for instrument"""
        cache_key = f"{instrument}_{datetime.now().strftime('%Y-%m-%d_%H')}"  # Cache for 1 hour

        if cache_key in self._technical_cache:
            return self._technical_cache[cache_key]

        df = self._get_historical_data(instrument, 100)
        if df is not None and not df.empty:
            try:
                analysis = self.technical_analyzer.analyze_all(df)
                self._technical_cache[cache_key] = analysis
                return analysis
            except Exception as e:
                logger.error(f"Technical analysis failed: {e}")

        return None

    def _get_news_sentiment(self) -> Dict:
        """Get news sentiment (cached for 15 mins)"""
        now = datetime.now()

        if (self._news_cache is None or
            self._last_news_fetch is None or
            (now - self._last_news_fetch).seconds > 900):

            try:
                sentiment = self.news_analyzer.get_market_sentiment()
                self._news_cache = sentiment.to_dict()
                self._last_news_fetch = now
            except Exception as e:
                logger.error(f"News sentiment failed: {e}")
                self._news_cache = {
                    "overall_sentiment": "NEUTRAL",
                    "sentiment_score": 0,
                    "news_count": 0,
                    "market_mood": "Unable to fetch news",
                    "confidence": 0
                }

        return self._news_cache

    def _build_trading_symbol(
        self,
        instrument: str,
        instrument_type: InstrumentType,
        strike: float = None
    ) -> str:
        """Build Kite trading symbol for F&O"""
        # Get current expiry (weekly for index options)
        # This is simplified - production should use proper expiry calculation
        today = datetime.now()

        # Find next Thursday (weekly expiry)
        days_until_thursday = (3 - today.weekday()) % 7
        if days_until_thursday == 0 and today.hour >= 15:
            days_until_thursday = 7
        expiry = today + timedelta(days=days_until_thursday)
        expiry_str = expiry.strftime("%y%b").upper()  # e.g., "24NOV"

        if instrument_type == InstrumentType.FUTURE:
            return f"{instrument}{expiry_str}FUT"
        else:
            strike_int = int(strike) if strike else 0
            opt_type = "CE" if instrument_type == InstrumentType.CALL_OPTION else "PE"
            return f"{instrument}{expiry_str}{strike_int}{opt_type}"

    def _execute_order(
        self,
        decision: TradeDecision
    ) -> Optional[str]:
        """Execute order based on decision"""
        if self.mode == TradingMode.PAPER:
            # Paper trading - simulate order
            order_id = f"PAPER_{datetime.now().strftime('%Y%m%d%H%M%S')}"
            logger.info(f"[PAPER] Order placed: {order_id}")
            return order_id

        if not self.kite_client:
            logger.error("Kite client not available for live trading")
            return None

        try:
            # Build trading symbol
            symbol = self._build_trading_symbol(
                decision.instrument,
                decision.instrument_type,
                decision.strike_price
            )

            # Determine transaction type
            if decision.action in [TradeAction.BUY, TradeAction.STRONG_BUY]:
                transaction_type = "BUY"
            else:
                transaction_type = "SELL"

            # Get lot size
            lot_size = (fno_config.nifty_lot_size if decision.instrument == "NIFTY"
                       else fno_config.banknifty_lot_size)
            quantity = decision.quantity * lot_size

            # Place order
            order_id = self.kite_client.place_order(
                symbol=symbol,
                transaction_type=transaction_type,
                quantity=quantity,
                order_type="MARKET",
                product="NRML",  # Positional - can carry forward
                exchange="NFO",
                tag="cpr_algo_positional"
            )

            if order_id:
                logger.info(f"Order placed: {order_id} | {transaction_type} {quantity} {symbol}")

                # Place stop-loss order
                sl_transaction = "SELL" if transaction_type == "BUY" else "BUY"
                sl_order_id = self.kite_client.place_order(
                    symbol=symbol,
                    transaction_type=sl_transaction,
                    quantity=quantity,
                    order_type="SL-M",
                    trigger_price=decision.stop_loss,
                    product="NRML",  # Positional stop loss
                    exchange="NFO",
                    tag="cpr_algo_sl_positional"
                )
                logger.info(f"SL order placed: {sl_order_id}")

            return order_id

        except Exception as e:
            logger.error(f"Order execution failed: {e}")
            return None

    def analyze_instrument(self, instrument: str) -> Optional[TradeDecision]:
        """
        Complete analysis of an instrument

        Args:
            instrument: NIFTY or BANKNIFTY

        Returns:
            TradeDecision or None
        """
        logger.info(f"Analyzing {instrument}...")

        # Get current price
        current_price = self._get_spot_price(instrument)
        if current_price <= 0:
            logger.error(f"Invalid price for {instrument}")
            return None

        # Calculate CPR
        cpr_levels = self._calculate_cpr(instrument)
        if not cpr_levels:
            logger.error(f"CPR calculation failed for {instrument}")
            return None

        # Get CPR signal
        cpr_signal, cpr_analysis = self.cpr_calculator.get_signal(
            current_price=current_price,
            cpr_levels=cpr_levels
        )

        # Prepare CPR data for AI
        cpr_data = cpr_levels.to_dict()
        cpr_data['price_position'] = cpr_analysis.get('position', 'UNKNOWN')

        # Get technical analysis
        technical_data = self._get_technical_analysis(instrument)
        if not technical_data:
            technical_data = {"summary": {"overall_signal": "NEUTRAL", "weighted_score": 0, "confidence": 0}}

        # Get news sentiment
        news_sentiment = self._get_news_sentiment()

        # Market context
        market_context = {
            "nifty_price": self._get_spot_price("NIFTY") if instrument != "NIFTY" else current_price,
            "banknifty_price": self._get_spot_price("BANKNIFTY") if instrument != "BANKNIFTY" else current_price,
            "nifty_change_pct": 0,  # Would need previous close to calculate
            "banknifty_change_pct": 0,
            "india_vix": "N/A",
            "global_cues": "Mixed"
        }

        # Get AI decision
        decision = self.decision_manager.get_decision(
            instrument=instrument,
            current_price=current_price,
            cpr_data=cpr_data,
            technical_data=technical_data,
            news_sentiment=news_sentiment,
            market_context=market_context
        )

        return decision

    def process_trade_signal(self, decision: TradeDecision) -> bool:
        """
        Process a trade signal

        Args:
            decision: TradeDecision from AI

        Returns:
            True if trade was executed, False otherwise
        """
        if decision.action in [TradeAction.NO_TRADE, TradeAction.HOLD]:
            logger.info(f"No trade: {decision.reasoning}")
            return False

        # Check if we have an existing position
        if decision.instrument in self.current_positions:
            logger.info(f"Already have position in {decision.instrument}")
            return False

        # Check daily limits
        can_trade, reason = self._can_take_new_trade()
        if not can_trade:
            logger.warning(f"Cannot trade: {reason}")
            self.daily_report.stopped_reason = reason
            return False

        # Execute order
        order_id = self._execute_order(decision)

        if order_id:
            # Create position record
            position = Position(
                instrument=decision.instrument,
                instrument_type=decision.instrument_type,
                strike_price=decision.strike_price,
                entry_price=decision.entry_price,
                quantity=decision.quantity,
                stop_loss=decision.stop_loss,
                target=decision.target1,
                entry_time=datetime.now(),
                order_id=order_id,
                status=(PositionStatus.OPEN_LONG if decision.action in [TradeAction.BUY, TradeAction.STRONG_BUY]
                       else PositionStatus.OPEN_SHORT),
                trailing_sl=decision.stop_loss
            )

            self.current_positions[decision.instrument] = position

            # Log trade
            trade_record = {
                "time": datetime.now().isoformat(),
                "instrument": decision.instrument,
                "action": decision.action.value,
                "entry_price": decision.entry_price,
                "stop_loss": decision.stop_loss,
                "target": decision.target1,
                "confidence": decision.confidence,
                "reasoning": decision.reasoning[:200]
            }
            self.daily_report.trades.append(trade_record)
            self.daily_report.total_trades += 1

            logger.info(f"Trade opened: {decision.instrument} {decision.action.value} @ {decision.entry_price}")
            return True

        return False

    def monitor_positions(self):
        """Monitor open positions for exit conditions - OPTIMIZED"""
        for instrument, position in list(self.current_positions.items()):
            current_price = self._get_spot_price(instrument)

            if current_price <= 0:
                continue

            # Calculate unrealized P&L
            if position.status == PositionStatus.OPEN_LONG:
                pnl_points = current_price - position.entry_price
            else:
                pnl_points = position.entry_price - current_price

            lot_size = (fno_config.nifty_lot_size if instrument == "NIFTY"
                       else fno_config.banknifty_lot_size)
            position.pnl = pnl_points * position.quantity * lot_size

            # Calculate target and stop loss distances
            target_points = abs(position.target - position.entry_price)
            sl_points = abs(position.entry_price - position.stop_loss)

            # Check exit conditions
            exit_reason = None

            # Stop loss hit
            if position.status == PositionStatus.OPEN_LONG and current_price <= position.stop_loss:
                exit_reason = "Stop Loss Hit"
            elif position.status == PositionStatus.OPEN_SHORT and current_price >= position.stop_loss:
                exit_reason = "Stop Loss Hit"

            # Target hit
            elif position.status == PositionStatus.OPEN_LONG and current_price >= position.target:
                exit_reason = "Target Hit"
            elif position.status == PositionStatus.OPEN_SHORT and current_price <= position.target:
                exit_reason = "Target Hit"

            # OPTIMIZATION 1: Partial profit booking at 60% of target
            elif pnl_points >= (target_points * trading_config.book_partial_at_pct):
                if position.quantity > lot_size:  # Only if we can book partial
                    # Book 50% position
                    partial_qty = int(position.quantity * trading_config.partial_booking_quantity)
                    if partial_qty > 0:
                        logger.info(f"Booking partial profit: {partial_qty} units at {current_price}")
                        position.quantity -= partial_qty

                        # Move SL to breakeven after partial booking
                        if trading_config.trail_after_partial:
                            position.stop_loss = position.entry_price
                            position.trailing_sl = position.entry_price
                            logger.info(f"Moved SL to breakeven after partial booking")

            # OPTIMIZATION 2: Aggressive trailing stop after 50% profit
            if pnl_points >= (target_points * 0.5):
                # Trail more aggressively once in profit
                trail_distance = sl_points * 0.5  # Trail with half the original SL distance

                new_trailing_sl = (current_price - trail_distance
                                  if position.status == PositionStatus.OPEN_LONG
                                  else current_price + trail_distance)

                if position.status == PositionStatus.OPEN_LONG:
                    if new_trailing_sl > position.trailing_sl:
                        position.trailing_sl = new_trailing_sl
                        logger.info(f"Aggressive trailing SL updated to {position.trailing_sl}")
                else:
                    if new_trailing_sl < position.trailing_sl:
                        position.trailing_sl = new_trailing_sl
                        logger.info(f"Aggressive trailing SL updated to {position.trailing_sl}")

                # Check trailing stop
                if position.status == PositionStatus.OPEN_LONG and current_price <= position.trailing_sl:
                    exit_reason = "Trailing Stop Hit"
                elif position.status == PositionStatus.OPEN_SHORT and current_price >= position.trailing_sl:
                    exit_reason = "Trailing Stop Hit"

            # OPTIMIZATION 3: Time-based exit - close on day 3 if not hitting target
            days_held = (datetime.now() - position.entry_time).days
            if days_held >= trading_config.max_position_hold_days:
                exit_reason = f"Max Hold Days ({trading_config.max_position_hold_days})"

            # Exit if needed
            if exit_reason:
                self._close_position(instrument, exit_reason, current_price)

    def _close_position(self, instrument: str, reason: str, exit_price: float):
        """Close a position"""
        if instrument not in self.current_positions:
            return

        position = self.current_positions[instrument]

        # Calculate final P&L
        if position.status == PositionStatus.OPEN_LONG:
            pnl_points = exit_price - position.entry_price
        else:
            pnl_points = position.entry_price - exit_price

        lot_size = (fno_config.nifty_lot_size if instrument == "NIFTY"
                   else fno_config.banknifty_lot_size)
        final_pnl = pnl_points * position.quantity * lot_size

        # Update daily stats
        self.decision_manager.update_trade_result(final_pnl)
        self.daily_report.total_pnl += final_pnl

        if final_pnl > 0:
            self.daily_report.winning_trades += 1
            self.daily_report.max_profit = max(self.daily_report.max_profit, final_pnl)
        else:
            self.daily_report.losing_trades += 1
            self.daily_report.max_loss = min(self.daily_report.max_loss, final_pnl)

        logger.info(f"Position closed: {instrument} | {reason} | P&L: ₹{final_pnl:,.2f}")

        # Remove position
        del self.current_positions[instrument]

    def square_off_all(self):
        """Square off all open positions"""
        for instrument in list(self.current_positions.keys()):
            current_price = self._get_spot_price(instrument)
            self._close_position(instrument, "Square Off (EOD)", current_price)

    def run_single_iteration(self):
        """Run a single iteration of the trading loop"""
        self._reset_daily_state()

        # Check trading time
        can_trade_time, time_reason = self._is_trading_time()

        if not can_trade_time:
            logger.debug(f"Not trading time: {time_reason}")

            # Square off if approaching close
            if "approaching close" in time_reason.lower() and self.current_positions:
                logger.info("Squaring off positions before market close")
                self.square_off_all()
            return

        # Monitor existing positions
        if self.current_positions:
            self.monitor_positions()

        # Check if we can take new trades
        can_trade, trade_reason = self._can_take_new_trade()
        if not can_trade:
            logger.info(f"Trading paused: {trade_reason}")
            return

        # Analyze instruments and look for signals
        for instrument in self.instruments:
            if instrument in self.current_positions:
                continue  # Already have position

            decision = self.analyze_instrument(instrument)
            if decision and decision.action not in [TradeAction.NO_TRADE, TradeAction.HOLD]:
                self.process_trade_signal(decision)

    def start(self, interval_seconds: int = 3600):
        """
        Start the trading loop for positional trading

        Args:
            interval_seconds: How often to check for signals (default: 3600 = 1 hour)
        """
        logger.info(f"Starting positional trading orchestrator in {self.mode.value} mode")
        logger.info(f"Check interval: {interval_seconds} seconds ({interval_seconds/3600:.1f} hours)")

        self.is_running = True

        try:
            while self.is_running:
                self.run_single_iteration()
                time.sleep(interval_seconds)

        except KeyboardInterrupt:
            logger.info("Shutdown requested...")
            self.stop()

    def stop(self):
        """Stop the trading loop"""
        self.is_running = False

        # Square off any open positions
        if self.current_positions:
            logger.info("Squaring off remaining positions...")
            self.square_off_all()

        # Print final report
        logger.info(f"Daily Report: {json.dumps(self.daily_report.to_dict(), indent=2)}")

    def get_status(self) -> Dict:
        """Get current system status"""
        return {
            "mode": self.mode.value,
            "is_running": self.is_running,
            "instruments": self.instruments,
            "open_positions": {k: v.to_dict() for k, v in self.current_positions.items()},
            "daily_stats": self.decision_manager.daily_stats,
            "daily_report": self.daily_report.to_dict()
        }


def create_orchestrator(mode: str = "paper") -> TradingOrchestrator:
    """Factory function to create orchestrator"""
    trading_mode = TradingMode.PAPER if mode.lower() == "paper" else TradingMode.LIVE
    return TradingOrchestrator(mode=trading_mode)


if __name__ == "__main__":
    print("=" * 60)
    print("TRADING ORCHESTRATOR")
    print("=" * 60)

    # Create paper trading orchestrator
    orchestrator = create_orchestrator("paper")

    print(f"\nMode: {orchestrator.mode.value}")
    print(f"Instruments: {orchestrator.instruments}")
    print(f"\nStatus: {json.dumps(orchestrator.get_status(), indent=2)}")

    # Run single analysis
    print("\n" + "-" * 60)
    print("Running single analysis for NIFTY...")

    decision = orchestrator.analyze_instrument("NIFTY")
    if decision:
        print(f"\nDecision: {decision.action.value}")
        print(f"Confidence: {decision.confidence:.0%}")
        print(f"Reasoning: {decision.reasoning[:200]}...")
    else:
        print("No decision generated (API key might be missing)")

    print("\n" + "-" * 60)
    print("To start live trading loop:")
    print("  orchestrator.start(interval_seconds=60)")
