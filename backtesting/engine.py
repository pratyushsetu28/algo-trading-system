"""
Backtesting Engine for Nifty/BankNifty F&O Trading
Simulates CPR strategy with daily trading rules for POSITIONAL trades
Holds positions for multiple days instead of intraday square-off
"""
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from enum import Enum
from loguru import logger
import json

import sys
sys.path.append('..')
from config.settings import backtest_config, trading_config, fno_config
from indicators.cpr import CPRCalculator, CPRLevels, CPRSignal
from indicators.technical import TechnicalIndicators


class TradeType(Enum):
    """Type of trade"""
    LONG = "LONG"
    SHORT = "SHORT"


class TradeStatus(Enum):
    """Status of trade"""
    OPEN = "OPEN"
    CLOSED_PROFIT = "CLOSED_PROFIT"
    CLOSED_LOSS = "CLOSED_LOSS"
    CLOSED_SQUARE_OFF = "CLOSED_SQUARE_OFF"


@dataclass
class BacktestTrade:
    """Single trade in backtest"""
    trade_id: int
    date: datetime
    instrument: str
    trade_type: TradeType
    entry_price: float
    entry_time: str
    stop_loss: float
    target: float
    quantity: int
    exit_price: float = 0
    exit_time: str = ""
    pnl: float = 0
    pnl_points: float = 0
    status: TradeStatus = TradeStatus.OPEN
    exit_reason: str = ""
    cpr_signal: str = ""
    technical_score: float = 0

    def to_dict(self) -> Dict:
        return {
            "trade_id": self.trade_id,
            "date": self.date.strftime("%Y-%m-%d"),
            "instrument": self.instrument,
            "trade_type": self.trade_type.value,
            "entry_price": self.entry_price,
            "entry_time": self.entry_time,
            "stop_loss": self.stop_loss,
            "target": self.target,
            "quantity": self.quantity,
            "exit_price": self.exit_price,
            "exit_time": self.exit_time,
            "pnl": round(self.pnl, 2),
            "pnl_points": round(self.pnl_points, 2),
            "status": self.status.value,
            "exit_reason": self.exit_reason,
            "cpr_signal": self.cpr_signal,
            "technical_score": self.technical_score
        }


@dataclass
class DailyStats:
    """Daily trading statistics"""
    date: datetime
    winning_trades: int = 0
    losing_trades: int = 0
    total_trades: int = 0
    daily_pnl: float = 0
    stopped_reason: str = ""

    def can_trade(self) -> bool:
        """Check if more trades allowed today"""
        if self.losing_trades >= trading_config.max_losing_trades_per_day:
            self.stopped_reason = "Max losing trades reached"
            return False
        if self.winning_trades >= trading_config.max_winning_trades_per_day:
            self.stopped_reason = "Max winning trades reached"
            return False
        if self.total_trades >= trading_config.max_total_trades_per_day:
            self.stopped_reason = "Max total trades reached"
            return False
        return True


@dataclass
class BacktestResult:
    """Complete backtest results"""
    start_date: str
    end_date: str
    initial_capital: float
    final_capital: float
    total_return: float
    total_return_pct: float
    total_trades: int
    winning_trades: int
    losing_trades: int
    win_rate: float
    avg_win: float
    avg_loss: float
    max_drawdown: float
    max_drawdown_pct: float
    profit_factor: float
    sharpe_ratio: float
    trading_days: int
    avg_trades_per_day: float
    max_consecutive_wins: int
    max_consecutive_losses: int
    trades: List[Dict] = field(default_factory=list)
    daily_pnl: List[Dict] = field(default_factory=list)
    equity_curve: List[float] = field(default_factory=list)

    def to_dict(self) -> Dict:
        return {
            "summary": {
                "start_date": self.start_date,
                "end_date": self.end_date,
                "initial_capital": self.initial_capital,
                "final_capital": round(self.final_capital, 2),
                "total_return": round(self.total_return, 2),
                "total_return_pct": round(self.total_return_pct, 2),
                "total_trades": self.total_trades,
                "winning_trades": self.winning_trades,
                "losing_trades": self.losing_trades,
                "win_rate": round(self.win_rate, 2),
                "avg_win": round(self.avg_win, 2),
                "avg_loss": round(self.avg_loss, 2),
                "max_drawdown": round(self.max_drawdown, 2),
                "max_drawdown_pct": round(self.max_drawdown_pct, 2),
                "profit_factor": round(self.profit_factor, 2),
                "sharpe_ratio": round(self.sharpe_ratio, 2),
                "trading_days": self.trading_days,
                "avg_trades_per_day": round(self.avg_trades_per_day, 2),
                "max_consecutive_wins": self.max_consecutive_wins,
                "max_consecutive_losses": self.max_consecutive_losses
            },
            "trades": self.trades,
            "daily_pnl": self.daily_pnl
        }

    def print_summary(self):
        """Print formatted summary"""
        print("\n" + "=" * 60)
        print("BACKTEST RESULTS")
        print("=" * 60)
        print(f"Period: {self.start_date} to {self.end_date}")
        print(f"Trading Days: {self.trading_days}")
        print("-" * 60)
        print(f"Initial Capital: ₹{self.initial_capital:,.2f}")
        print(f"Final Capital:   ₹{self.final_capital:,.2f}")
        print(f"Total Return:    ₹{self.total_return:,.2f} ({self.total_return_pct:+.2f}%)")
        print("-" * 60)
        print(f"Total Trades:    {self.total_trades}")
        print(f"Winning Trades:  {self.winning_trades} ({self.win_rate:.1f}%)")
        print(f"Losing Trades:   {self.losing_trades}")
        print(f"Avg Win:         ₹{self.avg_win:,.2f}")
        print(f"Avg Loss:        ₹{self.avg_loss:,.2f}")
        print("-" * 60)
        print(f"Profit Factor:   {self.profit_factor:.2f}")
        print(f"Sharpe Ratio:    {self.sharpe_ratio:.2f}")
        print(f"Max Drawdown:    ₹{self.max_drawdown:,.2f} ({self.max_drawdown_pct:.2f}%)")
        print("-" * 60)
        print(f"Max Consecutive Wins:   {self.max_consecutive_wins}")
        print(f"Max Consecutive Losses: {self.max_consecutive_losses}")
        print(f"Avg Trades/Day:  {self.avg_trades_per_day:.2f}")
        print("=" * 60)


class CPRBacktester:
    """
    Backtesting engine for CPR strategy on Nifty/BankNifty - POSITIONAL TRADING

    Positional trading features:
    - Holds positions for multiple days (not intraday)
    - ATR-based stop loss for risk management
    - 1:2 Risk-Reward ratio for positive expectancy
    - Trend filter (ADX > 15) to trade in trending markets
    - Monitors positions daily and exits on SL/target/max hold days
    - No square-off at end of day - positions carry forward
    """

    def __init__(
        self,
        initial_capital: float = None,
        commission_pct: float = None,
        slippage_pct: float = None,
        atr_multiplier: float = 0.7,  # ATR multiplier for stop loss (tighter)
        risk_reward_ratio: float = 1.5,  # Target = SL * this ratio
        min_adx: float = 15,  # Minimum ADX for trend strength (relaxed)
        max_cpr_width_pct: float = 0.02,  # Max CPR width (relaxed for more trades)
        require_volume_spike: bool = False,  # Require volume > 1.2x average
        use_trailing_stop: bool = True  # Enable trailing stop for better exits
    ):
        self.initial_capital = initial_capital or backtest_config.initial_capital
        self.commission_pct = commission_pct or backtest_config.commission
        self.slippage_pct = slippage_pct or backtest_config.slippage

        # Optimization parameters
        self.atr_multiplier = atr_multiplier
        self.risk_reward_ratio = risk_reward_ratio
        self.min_adx = min_adx
        self.max_cpr_width_pct = max_cpr_width_pct
        self.require_volume_spike = require_volume_spike
        self.use_trailing_stop = use_trailing_stop

        self.cpr_calculator = CPRCalculator()
        self.technical_analyzer = TechnicalIndicators()

        # State
        self.capital = self.initial_capital
        self.trades: List[BacktestTrade] = []
        self.daily_stats: Dict[str, DailyStats] = {}
        self.equity_curve: List[float] = [self.initial_capital]
        self.trade_counter = 0

    def _get_lot_size(self, instrument: str) -> int:
        """Get lot size for instrument"""
        if instrument == "NIFTY":
            return fno_config.nifty_lot_size
        elif instrument == "BANKNIFTY":
            return fno_config.banknifty_lot_size
        return 25  # Default

    def _calculate_position_size(self, price: float, instrument: str) -> int:
        """Calculate number of lots based on capital

        For backtesting with index spot prices, we assume trading options
        where premium is ~1-2% of spot price
        """
        lot_size = self._get_lot_size(instrument)

        # Assume option premium is ~1.5% of spot price (ATM option approximation)
        option_premium = price * 0.015
        position_value = option_premium * lot_size

        # Max capital per trade (use 20% of capital for options)
        max_capital = self.capital * 0.20
        max_lots = max(1, int(max_capital / position_value))

        # Apply max lots limit
        return min(max_lots, trading_config.max_lots_per_trade)

    def _apply_slippage(self, price: float, is_buy: bool) -> float:
        """Apply slippage to price"""
        if is_buy:
            return price * (1 + self.slippage_pct)
        else:
            return price * (1 - self.slippage_pct)

    def _calculate_commission(self, value: float) -> float:
        """Calculate commission for trade"""
        return value * self.commission_pct

    def _get_daily_stats(self, date: datetime) -> DailyStats:
        """Get or create daily stats"""
        date_key = date.strftime("%Y-%m-%d")
        if date_key not in self.daily_stats:
            self.daily_stats[date_key] = DailyStats(date=date)
        return self.daily_stats[date_key]

    def _calculate_atr(self, data: pd.DataFrame, period: int = 14) -> float:
        """Calculate Average True Range"""
        if len(data) < period + 1:
            return data['high'].iloc[-1] - data['low'].iloc[-1]  # Fallback to day range

        high = data['high'].values
        low = data['low'].values
        close = data['close'].values

        tr_list = []
        for i in range(1, len(data)):
            tr = max(
                high[i] - low[i],
                abs(high[i] - close[i-1]),
                abs(low[i] - close[i-1])
            )
            tr_list.append(tr)

        return np.mean(tr_list[-period:])

    def _calculate_adx(self, data: pd.DataFrame, period: int = 14) -> float:
        """Calculate Average Directional Index for trend strength"""
        if len(data) < period + 1:
            return 0

        high = data['high'].values
        low = data['low'].values
        close = data['close'].values

        plus_dm = []
        minus_dm = []
        tr_list = []

        for i in range(1, len(data)):
            h_diff = high[i] - high[i-1]
            l_diff = low[i-1] - low[i]

            plus_dm.append(h_diff if h_diff > l_diff and h_diff > 0 else 0)
            minus_dm.append(l_diff if l_diff > h_diff and l_diff > 0 else 0)

            tr = max(
                high[i] - low[i],
                abs(high[i] - close[i-1]),
                abs(low[i] - close[i-1])
            )
            tr_list.append(tr)

        # Smooth with EMA
        def smooth(values, n):
            result = [np.mean(values[:n])]
            for v in values[n:]:
                result.append((result[-1] * (n - 1) + v) / n)
            return result

        atr = smooth(tr_list, period)
        plus_di = [100 * dm / tr if tr > 0 else 0 for dm, tr in zip(smooth(plus_dm, period), atr)]
        minus_di = [100 * dm / tr if tr > 0 else 0 for dm, tr in zip(smooth(minus_dm, period), atr)]

        dx = []
        for p, m in zip(plus_di, minus_di):
            if p + m > 0:
                dx.append(100 * abs(p - m) / (p + m))
            else:
                dx.append(0)

        if len(dx) >= period:
            return np.mean(dx[-period:])
        return np.mean(dx) if dx else 0

    def _check_volume_spike(self, data: pd.DataFrame, lookback: int = 20) -> bool:
        """Check if current volume is above average (volume spike)"""
        if len(data) < lookback + 1 or 'volume' not in data.columns:
            return True  # Skip filter if no volume data

        avg_volume = data['volume'].iloc[-(lookback+1):-1].mean()
        current_volume = data['volume'].iloc[-1]

        return current_volume > avg_volume * 1.2  # 20% above average

    def _simulate_positional_trade(
        self,
        date: datetime,
        instrument: str,
        ohlc_data: pd.DataFrame,
        cpr_levels: CPRLevels,
        technical_score: float,
        cpr_signal: CPRSignal,
        atr: float,
        adx: float,
        has_volume_spike: bool
    ) -> Optional[BacktestTrade]:
        """
        Simulate a positional trade based on CPR levels

        This creates a trade that will be held for multiple days
        and monitored in subsequent iterations
        """
        daily_stats = self._get_daily_stats(date)

        if not daily_stats.can_trade():
            return None

        # Filter 1: Check trend strength (ADX filter)
        if adx < self.min_adx:
            return None  # Skip weak trends

        # Filter 2: Check volume spike if required
        if self.require_volume_spike and not has_volume_spike:
            return None

        # Filter 3: Check CPR width (narrow = trending day expected)
        if cpr_levels.cpr_width_pct > self.max_cpr_width_pct:
            return None  # Skip wide CPR (sideways expected)

        # Filter 4: Only take BUY/SELL signals (not HOLD)
        if cpr_signal == CPRSignal.HOLD:
            return None

        # Calculate ATR-based stop loss distance
        sl_distance = atr * self.atr_multiplier
        target_distance = sl_distance * self.risk_reward_ratio

        # Determine trade direction based on CPR signal
        if cpr_signal == CPRSignal.BUY:
            trade_type = TradeType.LONG
            entry_price = self._apply_slippage(cpr_levels.tc * 1.001, True)  # Entry above TC
            stop_loss = entry_price - sl_distance
            target = entry_price + target_distance
        elif cpr_signal == CPRSignal.SELL:
            trade_type = TradeType.SHORT
            entry_price = self._apply_slippage(cpr_levels.bc * 0.999, False)  # Entry below BC
            stop_loss = entry_price + sl_distance
            target = entry_price - target_distance
        else:
            return None  # No trade for HOLD signal

        # Calculate position size
        lots = self._calculate_position_size(entry_price, instrument)
        if lots < 1:
            return None

        lot_size = self._get_lot_size(instrument)
        quantity = lots * lot_size

        # Create trade (OPEN status - will be tracked over multiple days)
        self.trade_counter += 1
        trade = BacktestTrade(
            trade_id=self.trade_counter,
            date=date,
            instrument=instrument,
            trade_type=trade_type,
            entry_price=entry_price,
            entry_time="09:15",  # Entry at market open
            stop_loss=stop_loss,
            target=target,
            quantity=quantity,
            cpr_signal=cpr_signal.value,
            technical_score=technical_score,
            status=TradeStatus.OPEN  # Trade remains open
        )

        # For positional trading, we don't close on the same day
        # The trade will be monitored in subsequent iterations
        # Just update daily stats for entry
        daily_stats.total_trades += 1

        return trade

    def run_backtest(
        self,
        data: pd.DataFrame,
        instrument: str = "NIFTY"
    ) -> BacktestResult:
        """
        Run backtest on historical data for POSITIONAL trading

        Args:
            data: DataFrame with OHLCV data (daily)
            instrument: NIFTY or BANKNIFTY

        Returns:
            BacktestResult with all statistics
        """
        logger.info(f"Starting POSITIONAL backtest for {instrument}")
        logger.info(f"Data range: {data.index[0]} to {data.index[-1]}")
        logger.info(f"Initial capital: ₹{self.initial_capital:,.2f}")

        # Reset state
        self.capital = self.initial_capital
        self.trades = []
        self.daily_stats = {}
        self.equity_curve = [self.initial_capital]
        self.trade_counter = 0

        # Track open positions (for positional trading)
        open_positions: List[BacktestTrade] = []
        all_closed_trades: List[BacktestTrade] = []  # Track ALL closed trades
        max_hold_days = trading_config.max_position_hold_days

        # Need at least 2 days of data
        if len(data) < 2:
            logger.error("Insufficient data for backtest")
            return None

        # Iterate through each trading day
        for i in range(1, len(data)):
            current_date = data.index[i]
            prev_data = data.iloc[:i+1]
            current_data = data.iloc[i:i+1]

            # Get current day's OHLC for monitoring open positions
            day_high = data.iloc[i]['high']
            day_low = data.iloc[i]['low']
            day_close = data.iloc[i]['close']

            # STEP 1: Monitor and update open positions
            positions_to_close = []
            for pos in open_positions:
                days_held = (current_date - pos.date).days

                # Check exit conditions
                if pos.trade_type == TradeType.LONG:
                    # Check stop loss
                    if day_low <= pos.stop_loss:
                        pos.exit_price = self._apply_slippage(pos.stop_loss, False)
                        pos.exit_reason = "Stop Loss Hit"
                        pos.status = TradeStatus.CLOSED_LOSS
                        positions_to_close.append(pos)
                    # Check target
                    elif day_high >= pos.target:
                        pos.exit_price = self._apply_slippage(pos.target, False)
                        pos.exit_reason = "Target Hit"
                        pos.status = TradeStatus.CLOSED_PROFIT
                        positions_to_close.append(pos)
                    # Check max hold period
                    elif days_held >= max_hold_days:
                        pos.exit_price = self._apply_slippage(day_close, False)
                        pos.exit_reason = f"Max Hold Days ({max_hold_days})"
                        pos.status = TradeStatus.CLOSED_SQUARE_OFF
                        positions_to_close.append(pos)
                else:  # SHORT
                    if day_high >= pos.stop_loss:
                        pos.exit_price = self._apply_slippage(pos.stop_loss, True)
                        pos.exit_reason = "Stop Loss Hit"
                        pos.status = TradeStatus.CLOSED_LOSS
                        positions_to_close.append(pos)
                    elif day_low <= pos.target:
                        pos.exit_price = self._apply_slippage(pos.target, True)
                        pos.exit_reason = "Target Hit"
                        pos.status = TradeStatus.CLOSED_PROFIT
                        positions_to_close.append(pos)
                    elif days_held >= max_hold_days:
                        pos.exit_price = self._apply_slippage(day_close, True)
                        pos.exit_reason = f"Max Hold Days ({max_hold_days})"
                        pos.status = TradeStatus.CLOSED_SQUARE_OFF
                        positions_to_close.append(pos)

            # Close positions and update stats
            for pos in positions_to_close:
                pos.exit_time = current_date.strftime("%Y-%m-%d")

                # Calculate P&L
                if pos.trade_type == TradeType.LONG:
                    pos.pnl_points = pos.exit_price - pos.entry_price
                else:
                    pos.pnl_points = pos.entry_price - pos.exit_price

                trade_value = pos.entry_price * pos.quantity
                commission = self._calculate_commission(trade_value) * 2
                pos.pnl = (pos.pnl_points * pos.quantity) - commission

                # Update daily stats for exit day
                daily_stats = self._get_daily_stats(current_date)
                if pos.pnl > 0:
                    daily_stats.winning_trades += 1
                else:
                    daily_stats.losing_trades += 1
                daily_stats.daily_pnl += pos.pnl

                # Update capital
                self.capital += pos.pnl

                # Add to all closed trades
                all_closed_trades.append(pos)

                # Remove from open positions
                open_positions.remove(pos)

            # STEP 2: Look for new trade entry (only if no open position for this instrument)
            if not any(p.instrument == instrument for p in open_positions):
                # Calculate CPR from previous day
                prev_day = data.iloc[i-1]
                cpr_levels = self.cpr_calculator.calculate_cpr(
                    high=prev_day['high'],
                    low=prev_day['low'],
                    close=prev_day['close']
                )

                # Get current price (open of the day)
                current_price = data.iloc[i]['open']

                # Get CPR signal
                cpr_signal, _ = self.cpr_calculator.get_signal(
                    current_price=current_price,
                    cpr_levels=cpr_levels,
                    previous_close=prev_day['close']
                )

                # Calculate ATR and ADX
                atr = self._calculate_atr(data.iloc[:i], period=14)
                adx = self._calculate_adx(data.iloc[:i], period=14)
                has_volume_spike = self._check_volume_spike(prev_data, lookback=20)

                # Calculate technical score
                technical_score = 0
                skip_trade = False
                if len(prev_data) >= 50:
                    try:
                        tech_analysis = self.technical_analyzer.analyze_all(data.iloc[:i])
                        technical_score = tech_analysis['summary']['weighted_score']
                        # Skip technical filter for now - just use CPR signals
                    except Exception as e:
                        logger.debug(f"Technical analysis failed for {current_date}: {e}")

                if not skip_trade:
                    # Try to create new position
                    trade = self._simulate_positional_trade(
                        date=current_date,
                        instrument=instrument,
                        ohlc_data=current_data,
                        cpr_levels=cpr_levels,
                        technical_score=technical_score,
                        cpr_signal=cpr_signal,
                        atr=atr,
                        adx=adx,
                        has_volume_spike=has_volume_spike
                    )

                    if trade:
                        open_positions.append(trade)

            # Update equity curve
            self.equity_curve.append(self.capital)

        # Close any remaining open positions at the end
        for pos in open_positions:
            pos.exit_price = self._apply_slippage(data.iloc[-1]['close'], pos.trade_type == TradeType.SHORT)
            pos.exit_reason = "End of Backtest"
            pos.status = TradeStatus.CLOSED_SQUARE_OFF
            pos.exit_time = data.index[-1].strftime("%Y-%m-%d")

            if pos.trade_type == TradeType.LONG:
                pos.pnl_points = pos.exit_price - pos.entry_price
            else:
                pos.pnl_points = pos.entry_price - pos.exit_price

            trade_value = pos.entry_price * pos.quantity
            commission = self._calculate_commission(trade_value) * 2
            pos.pnl = (pos.pnl_points * pos.quantity) - commission
            self.capital += pos.pnl
            all_closed_trades.append(pos)

        # Collect all closed trades
        self.trades = all_closed_trades

        # Calculate final statistics
        return self._calculate_results(instrument)

    def _calculate_results(self, instrument: str) -> BacktestResult:
        """Calculate backtest statistics"""

        if not self.trades:
            return BacktestResult(
                start_date="",
                end_date="",
                initial_capital=self.initial_capital,
                final_capital=self.capital,
                total_return=0,
                total_return_pct=0,
                total_trades=0,
                winning_trades=0,
                losing_trades=0,
                win_rate=0,
                avg_win=0,
                avg_loss=0,
                max_drawdown=0,
                max_drawdown_pct=0,
                profit_factor=0,
                sharpe_ratio=0,
                trading_days=0,
                avg_trades_per_day=0,
                max_consecutive_wins=0,
                max_consecutive_losses=0
            )

        # Basic stats
        winning_trades = [t for t in self.trades if t.pnl > 0]
        losing_trades = [t for t in self.trades if t.pnl <= 0]

        total_wins = sum(t.pnl for t in winning_trades)
        total_losses = abs(sum(t.pnl for t in losing_trades))

        avg_win = total_wins / len(winning_trades) if winning_trades else 0
        avg_loss = total_losses / len(losing_trades) if losing_trades else 0

        win_rate = (len(winning_trades) / len(self.trades)) * 100 if self.trades else 0
        profit_factor = total_wins / total_losses if total_losses > 0 else float('inf')

        # Drawdown calculation
        equity = np.array(self.equity_curve)
        peak = np.maximum.accumulate(equity)
        drawdown = peak - equity
        max_drawdown = np.max(drawdown)
        max_drawdown_pct = (max_drawdown / self.initial_capital) * 100

        # Sharpe ratio (simplified - daily returns)
        if len(self.equity_curve) > 1:
            returns = np.diff(self.equity_curve) / self.equity_curve[:-1]
            sharpe = np.sqrt(252) * (np.mean(returns) / np.std(returns)) if np.std(returns) > 0 else 0
        else:
            sharpe = 0

        # Consecutive wins/losses
        max_consecutive_wins = 0
        max_consecutive_losses = 0
        current_wins = 0
        current_losses = 0

        for trade in self.trades:
            if trade.pnl > 0:
                current_wins += 1
                current_losses = 0
                max_consecutive_wins = max(max_consecutive_wins, current_wins)
            else:
                current_losses += 1
                current_wins = 0
                max_consecutive_losses = max(max_consecutive_losses, current_losses)

        # Daily P&L
        daily_pnl = [
            {
                "date": date,
                "pnl": stats.daily_pnl,
                "trades": stats.total_trades,
                "wins": stats.winning_trades,
                "losses": stats.losing_trades,
                "stopped_reason": stats.stopped_reason
            }
            for date, stats in self.daily_stats.items()
        ]

        return BacktestResult(
            start_date=self.trades[0].date.strftime("%Y-%m-%d"),
            end_date=self.trades[-1].date.strftime("%Y-%m-%d"),
            initial_capital=self.initial_capital,
            final_capital=self.capital,
            total_return=self.capital - self.initial_capital,
            total_return_pct=((self.capital - self.initial_capital) / self.initial_capital) * 100,
            total_trades=len(self.trades),
            winning_trades=len(winning_trades),
            losing_trades=len(losing_trades),
            win_rate=win_rate,
            avg_win=avg_win,
            avg_loss=avg_loss,
            max_drawdown=max_drawdown,
            max_drawdown_pct=max_drawdown_pct,
            profit_factor=profit_factor,
            sharpe_ratio=sharpe,
            trading_days=len(self.daily_stats),
            avg_trades_per_day=len(self.trades) / len(self.daily_stats) if self.daily_stats else 0,
            max_consecutive_wins=max_consecutive_wins,
            max_consecutive_losses=max_consecutive_losses,
            trades=[t.to_dict() for t in self.trades],
            daily_pnl=daily_pnl,
            equity_curve=self.equity_curve
        )


def run_intraday_backtest(
    daily_data: pd.DataFrame,
    intraday_data: pd.DataFrame,
    banknifty_intraday: pd.DataFrame = None,
    instrument: str = "NIFTY",
    initial_capital: float = 200000
) -> BacktestResult:
    """
    Run backtest using 5-minute intraday data for realistic simulation

    Enhanced with:
    - Market sentiment analysis (wait for first hour)
    - Bank Nifty correlation for confirmation
    - Trade with market trend direction

    Args:
        daily_data: Daily OHLCV for CPR calculation
        intraday_data: 5-minute OHLCV for trade simulation
        banknifty_intraday: 5-minute Bank Nifty data for correlation
        instrument: NIFTY or BANKNIFTY
        initial_capital: Starting capital

    Returns:
        BacktestResult
    """
    from indicators.cpr import CPRCalculator, CPRSignal

    cpr_calc = CPRCalculator()
    capital = initial_capital
    trades = []
    trade_id = 0

    # Group intraday data by date
    intraday_data = intraday_data.copy()
    intraday_data['date'] = intraday_data.index.date

    # Process Bank Nifty data if available
    if banknifty_intraday is not None:
        banknifty_intraday = banknifty_intraday.copy()
        banknifty_intraday['date'] = banknifty_intraday.index.date

    # Daily limits tracking
    daily_wins = {}
    daily_losses = {}

    # Get lot size
    lot_size = 75 if instrument == "NIFTY" else 30  # NIFTY: 75, BANKNIFTY: 30

    for date in intraday_data['date'].unique():
        date_str = str(date)

        # Get previous day's data for CPR
        prev_days = daily_data[daily_data.index.date < date].tail(1)
        if prev_days.empty:
            continue

        prev_day = prev_days.iloc[0]

        # Calculate CPR
        cpr = cpr_calc.calculate_cpr(
            high=prev_day['high'],
            low=prev_day['low'],
            close=prev_day['close']
        )

        # Get today's 5-min candles
        day_candles = intraday_data[intraday_data['date'] == date].copy()
        if len(day_candles) < 15:  # Need enough candles (at least 1 hour)
            continue

        # Initialize daily tracking
        if date_str not in daily_wins:
            daily_wins[date_str] = 0
            daily_losses[date_str] = 0

        # Check daily limits (1 loss = STOP, 2 wins = STOP)
        if daily_losses[date_str] >= 1 or daily_wins[date_str] >= 2:
            continue

        # =============================================================
        # MARKET SENTIMENT ANALYSIS - Wait for first hour (10:15 AM)
        # =============================================================
        first_hour = day_candles.iloc[:12]  # First 60 mins (12 x 5min candles)

        # Calculate first hour trend
        first_hour_open = first_hour['open'].iloc[0]
        first_hour_close = first_hour['close'].iloc[-1]
        first_hour_high = first_hour['high'].max()
        first_hour_low = first_hour['low'].min()
        first_hour_range = first_hour_high - first_hour_low

        # Determine market sentiment from first hour
        first_hour_change = first_hour_close - first_hour_open
        first_hour_change_pct = (first_hour_change / first_hour_open) * 100

        if first_hour_change_pct > 0.2:
            market_sentiment = "BULLISH"
        elif first_hour_change_pct < -0.2:
            market_sentiment = "BEARISH"
        else:
            market_sentiment = "NEUTRAL"

        # =============================================================
        # BANK NIFTY CORRELATION CHECK (if available)
        # =============================================================
        if banknifty_intraday is not None:
            bn_day = banknifty_intraday[banknifty_intraday['date'] == date]
            if len(bn_day) >= 12:
                bn_first_hour = bn_day.iloc[:12]
                bn_open = bn_first_hour['open'].iloc[0]
                bn_close = bn_first_hour['close'].iloc[-1]
                bn_change_pct = ((bn_close - bn_open) / bn_open) * 100

                if bn_change_pct > 0.3:
                    bn_sentiment = "BULLISH"
                elif bn_change_pct < -0.3:
                    bn_sentiment = "BEARISH"
                else:
                    bn_sentiment = "NEUTRAL"

                # Require alignment between NIFTY and BANKNIFTY
                if market_sentiment == "BULLISH" and bn_sentiment == "BEARISH":
                    continue  # Conflicting signals - skip
                if market_sentiment == "BEARISH" and bn_sentiment == "BULLISH":
                    continue  # Conflicting signals - skip

        # =============================================================
        # ENTRY AFTER FIRST HOUR (10:15 AM onwards)
        # =============================================================
        entry_candles = day_candles.iloc[12:]  # Start after first hour
        if len(entry_candles) < 3:
            continue

        # Get CPR signal based on current price (after first hour)
        current_price = entry_candles['open'].iloc[0]
        signal, analysis = cpr_calc.get_signal(current_price, cpr, prev_day['close'])

        # Only take strong signals that ALIGN with market sentiment
        if signal == CPRSignal.STRONG_BUY and market_sentiment == "BEARISH":
            continue  # Don't buy against bearish sentiment
        if signal == CPRSignal.STRONG_SELL and market_sentiment == "BULLISH":
            continue  # Don't sell against bullish sentiment

        if signal not in [CPRSignal.STRONG_BUY, CPRSignal.STRONG_SELL]:
            continue

        # Calculate ATR for stops (using first hour range)
        atr = first_hour_range * 0.5

        # OPTIMIZED: Wider SL (1x ATR, min 50 pts) + Higher R:R (1:2)
        sl_distance = max(atr * 1.0, 50)  # Wider SL to avoid whipsaws
        target_distance = sl_distance * 2.0  # 1:2 R:R for better edge

        # Wait for confirmation candle (should close in our direction)
        confirm_candle = entry_candles.iloc[0]
        if signal == CPRSignal.STRONG_BUY:
            # For BUY, need bullish candle (close > open)
            if confirm_candle['close'] <= confirm_candle['open']:
                continue  # Skip - no confirmation
        else:
            # For SELL, need bearish candle (close < open)
            if confirm_candle['close'] >= confirm_candle['open']:
                continue  # Skip - no confirmation

        # Entry at confirmation candle close (next candle open)
        entry_candle = entry_candles.iloc[1]  # Enter on next candle
        entry_price = entry_candle['open']
        trade_candles = entry_candles.iloc[1:]  # Trade from entry onwards

        if signal == CPRSignal.STRONG_BUY:
            stop_loss = entry_price - sl_distance
            target = entry_price + target_distance
            is_long = True
        else:
            stop_loss = entry_price + sl_distance
            target = entry_price - target_distance
            is_long = False

        # Simulate trade through the day
        exit_price = None
        exit_reason = None

        for idx, candle in trade_candles.iterrows():
            if is_long:
                if candle['low'] <= stop_loss:
                    exit_price = stop_loss
                    exit_reason = "Stop Loss Hit"
                    break
                elif candle['high'] >= target:
                    exit_price = target
                    exit_reason = "Target Hit"
                    break
            else:
                if candle['high'] >= stop_loss:
                    exit_price = stop_loss
                    exit_reason = "Stop Loss Hit"
                    break
                elif candle['low'] <= target:
                    exit_price = target
                    exit_reason = "Target Hit"
                    break

        # Square off at last candle if no exit
        if exit_price is None:
            exit_price = trade_candles['close'].iloc[-1]
            exit_reason = "Square Off"

        # Calculate P&L
        if is_long:
            pnl_points = exit_price - entry_price
        else:
            pnl_points = entry_price - exit_price

        quantity = lot_size  # 1 lot
        pnl = pnl_points * quantity

        # Update daily tracking
        if pnl > 0:
            daily_wins[date_str] += 1
        else:
            daily_losses[date_str] += 1

        # Record trade
        trade_id += 1
        trades.append({
            'trade_id': trade_id,
            'date': date_str,
            'instrument': instrument,
            'trade_type': 'LONG' if is_long else 'SHORT',
            'entry_price': round(entry_price, 2),
            'exit_price': round(exit_price, 2),
            'stop_loss': round(stop_loss, 2),
            'target': round(target, 2),
            'quantity': quantity,
            'pnl': round(pnl, 2),
            'pnl_points': round(pnl_points, 2),
            'exit_reason': exit_reason,
            'cpr_signal': signal.value
        })

        capital += pnl

    # Calculate results
    if not trades:
        return None

    wins = [t for t in trades if t['pnl'] > 0]
    losses = [t for t in trades if t['pnl'] <= 0]

    total_wins = sum(t['pnl'] for t in wins)
    total_losses = abs(sum(t['pnl'] for t in losses))

    return BacktestResult(
        start_date=trades[0]['date'],
        end_date=trades[-1]['date'],
        initial_capital=initial_capital,
        final_capital=capital,
        total_return=capital - initial_capital,
        total_return_pct=((capital - initial_capital) / initial_capital) * 100,
        total_trades=len(trades),
        winning_trades=len(wins),
        losing_trades=len(losses),
        win_rate=(len(wins) / len(trades)) * 100 if trades else 0,
        avg_win=total_wins / len(wins) if wins else 0,
        avg_loss=total_losses / len(losses) if losses else 0,
        max_drawdown=0,  # Simplified
        max_drawdown_pct=0,
        profit_factor=total_wins / total_losses if total_losses > 0 else float('inf'),
        sharpe_ratio=0,
        trading_days=len(set(t['date'] for t in trades)),
        avg_trades_per_day=len(trades) / len(set(t['date'] for t in trades)),
        max_consecutive_wins=0,
        max_consecutive_losses=0,
        trades=trades
    )


def run_quick_backtest(
    data: pd.DataFrame,
    instrument: str = "NIFTY",
    initial_capital: float = 200000,
    atr_multiplier: float = 0.7,
    risk_reward_ratio: float = 1.5,
    min_adx: float = 15,
    max_cpr_width_pct: float = 0.02,
    require_volume_spike: bool = False,
    use_trailing_stop: bool = True
) -> BacktestResult:
    """
    Quick backtest function with optimization parameters

    Args:
        data: OHLCV DataFrame
        instrument: NIFTY or BANKNIFTY
        initial_capital: Starting capital
        atr_multiplier: ATR multiplier for stop loss (default 0.7 - tight)
        risk_reward_ratio: Target = SL * this ratio (default 1.5)
        min_adx: Minimum ADX for trend strength (default 15)
        max_cpr_width_pct: Max CPR width % (default 2%)
        require_volume_spike: Require volume > avg (default False)
        use_trailing_stop: Enable trailing stop for breakeven (default True)

    Returns:
        BacktestResult
    """
    backtester = CPRBacktester(
        initial_capital=initial_capital,
        atr_multiplier=atr_multiplier,
        risk_reward_ratio=risk_reward_ratio,
        min_adx=min_adx,
        max_cpr_width_pct=max_cpr_width_pct,
        require_volume_spike=require_volume_spike,
        use_trailing_stop=use_trailing_stop
    )
    return backtester.run_backtest(data, instrument)


if __name__ == "__main__":
    # Test with sample data
    print("=" * 60)
    print("BACKTEST ENGINE TEST")
    print("=" * 60)

    # Try to fetch real data
    try:
        import yfinance as yf

        print("\nFetching NIFTY data...")
        nifty = yf.download("^NSEI", start="2023-01-01", end="2024-12-31", progress=False)

        if not nifty.empty:
            nifty.columns = [c.lower() for c in nifty.columns]

            backtester = CPRBacktester(initial_capital=200000)
            result = backtester.run_backtest(nifty, "NIFTY")

            if result:
                result.print_summary()

                # Show some trades
                print("\nSample Trades:")
                for trade in result.trades[:5]:
                    print(f"  {trade['date']}: {trade['trade_type']} @ {trade['entry_price']:.2f} -> "
                          f"{trade['exit_price']:.2f} | P&L: ₹{trade['pnl']:,.2f} ({trade['exit_reason']})")
        else:
            print("No data fetched")

    except ImportError:
        print("yfinance not installed. Install with: pip install yfinance")
    except Exception as e:
        print(f"Error: {e}")

        # Use synthetic data for demo
        print("\nUsing synthetic data for demo...")
        dates = pd.date_range(start="2024-01-01", periods=100, freq="D")
        np.random.seed(42)

        price = 24000
        data = []
        for _ in range(100):
            change = np.random.randn() * 100
            high = price + abs(np.random.randn() * 50)
            low = price - abs(np.random.randn() * 50)
            close = price + change
            data.append({
                "open": price,
                "high": high,
                "low": low,
                "close": close,
                "volume": np.random.randint(1000000, 5000000)
            })
            price = close

        df = pd.DataFrame(data, index=dates)

        backtester = CPRBacktester(initial_capital=200000)
        result = backtester.run_backtest(df, "NIFTY")

        if result:
            result.print_summary()
