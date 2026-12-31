#!/usr/bin/env python3
"""
Trade Signal Scanner with Telegram Notifications
=================================================
Monitors market for trade signals and sends Telegram alerts.
Waits for user approval before executing trades.

Uses SHARED signal generator from trading/signals.py (SINGLE SOURCE OF TRUTH)
Same logic as run_combined_backtest.py and dashboard/services.py

Signal Sources (3 signals - NO AI):
1. CPR (Central Pivot Range)
2. Technical Indicators (10 indicators)
3. News Sentiment

Trade Rule: 3/3 signals must agree for a trade

Usage:
    python run_scanner.py

Setup:
    1. Create Telegram bot via @BotFather
    2. Set environment variables:
       export TELEGRAM_BOT_TOKEN='your_bot_token'
       export TELEGRAM_CHAT_ID='your_chat_id'
    3. Run this script during market hours
"""
import os
import sys
import time
import signal
from datetime import datetime, time as dt_time
from typing import Optional

# Setup Django
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'trading_ui.settings')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import django
django.setup()

from loguru import logger
from dashboard.services import get_trading_service
from dashboard.models import PendingTrade, DailyStats
from django.utils import timezone
from notifications.telegram_bot import TelegramNotifier, TelegramBotHandler

# Import SHARED signal generator (SINGLE SOURCE OF TRUTH)
from trading.signals import get_signal_generator


class TradingScanner:
    """
    Scans for trade signals and sends notifications.
    Uses SHARED signal generator from trading/signals.py (SINGLE SOURCE OF TRUTH)
    Same signal logic as run_combined_backtest.py and dashboard/services.py
    """

    def __init__(
        self,
        instruments: list = None,
        scan_interval: int = 60,  # seconds
        min_signal_agreement: int = 3,  # All 3 signals must agree (CPR, Technical, News)
    ):
        self.instruments = instruments or ['NIFTY', 'BANKNIFTY']
        self.scan_interval = scan_interval
        self.min_signal_agreement = min_signal_agreement

        # Use SHARED signal generator (SINGLE SOURCE OF TRUTH)
        self.signal_generator = get_signal_generator()

        # Use TradingService for data fetching
        self.trading_service = get_trading_service()

        # Telegram notifications
        self.notifier = TelegramNotifier()
        self.bot_handler = TelegramBotHandler(self.notifier)

        # Tracking
        self.last_signal = {}  # Prevent duplicate alerts
        self.running = True

        # Market hours (IST)
        self.market_open = dt_time(9, 15)
        self.market_close = dt_time(15, 30)

        logger.info(f"Scanner initialized for {self.instruments}")
        logger.info(f"Telegram enabled: {self.notifier.enabled}")
        logger.info("Using SHARED signal generator from trading/signals.py")

    def is_market_hours(self) -> bool:
        """Check if within market hours"""
        now = datetime.now().time()
        return self.market_open <= now <= self.market_close

    def can_trade_today(self) -> tuple:
        """Check if trading is allowed today"""
        today = timezone.now().date()
        daily_stats, _ = DailyStats.objects.get_or_create(date=today)
        return daily_stats.can_trade()

    def count_signal_agreement(self, signals: dict) -> tuple:
        """
        Count how many signals agree on direction using SHARED signal generator.
        Uses trading/signals.py count_signal_agreement() for consistency.
        Returns: (direction, count)
        """
        # Extract signal strings for shared function
        signal_values = {
            'cpr': signals.get('cpr', {}).get('signal', 'NEUTRAL'),
            'technical': signals.get('technical', {}).get('signal', 'NEUTRAL'),
            'news': signals.get('news', {}).get('signal', 'HOLD'),
        }

        # Use SHARED signal generator for consistent logic
        return self.signal_generator.count_signal_agreement(signal_values)

    def scan_instrument(self, instrument: str) -> Optional[dict]:
        """
        Scan a single instrument for trade signals.
        Uses TradingService.get_combined_signal() which uses SHARED signal generator.
        """
        try:
            # Get combined signal from TradingService (uses SHARED signal generator)
            combined = self.trading_service.get_combined_signal(instrument)
            signals = combined.get('signals', {})

            # Count agreement using SHARED signal generator
            direction, agreement = self.count_signal_agreement(signals)

            # Check if we have enough agreement (3/3 rule)
            if agreement < self.min_signal_agreement:
                return None

            if direction == 'NEUTRAL':
                return None

            # Check if this is a new signal (not duplicate)
            signal_key = f"{instrument}_{direction}_{agreement}"
            if self.last_signal.get(instrument) == signal_key:
                return None  # Same signal as before

            self.last_signal[instrument] = signal_key

            # Use combined signal data (already has SL/Target from shared generator)
            trade_data = {
                'instrument': instrument,
                'trade_type': 'LONG' if direction == 'BUY' else 'SHORT',
                'entry_price': combined.get('entry_price', 0),
                'stop_loss': combined.get('stop_loss', 0),
                'target1': combined.get('target1', 0),
                'target2': combined.get('target2', 0),
                'risk_reward': combined.get('risk_reward', 1.67),
                'atr': combined.get('atr', 0),
                'sl_points': combined.get('sl_points', 0),
                'target_points': combined.get('target_points', 0),
                'cpr_signal': signals.get('cpr', {}).get('signal', 'N/A'),
                'technical_signal': signals.get('technical', {}).get('signal', 'N/A'),
                'news_signal': signals.get('news', {}).get('signal', 'N/A'),
                'agreement': agreement,
                'combined_signal': combined.get('signal', 'N/A'),
            }

            logger.info(f"Trade signal for {instrument}: ATR={trade_data['atr']}, SL={trade_data['sl_points']}pts, Target={trade_data['target_points']}pts")
            return trade_data

        except Exception as e:
            logger.error(f"Error scanning {instrument}: {e}")
            return None

    def create_pending_trade(self, trade_data: dict) -> Optional[int]:
        """Create a pending trade in database"""
        try:
            pending = PendingTrade.objects.create(
                instrument=trade_data['instrument'],
                instrument_type='FUTURES',
                trade_type=trade_data['trade_type'],
                entry_price=trade_data['entry_price'],
                stop_loss=trade_data['stop_loss'],
                target1=trade_data['target1'],
                target2=trade_data.get('target2', trade_data['target1'] * 1.5),
                quantity=25 if trade_data['instrument'] == 'NIFTY' else 15,  # Updated lot sizes
                risk_reward_ratio=trade_data['risk_reward'],
                cpr_signal=trade_data['cpr_signal'],
                technical_signal=trade_data['technical_signal'],
                news_signal=trade_data['news_signal'],
            )
            return pending.id
        except Exception as e:
            logger.error(f"Error creating pending trade: {e}")
            return None

    def run_scan_cycle(self):
        """Run one scan cycle for all instruments"""
        # Check if we can trade
        can_trade, reason = self.can_trade_today()
        if not can_trade:
            logger.info(f"Trading stopped: {reason}")
            return

        # Check market hours
        if not self.is_market_hours():
            logger.debug("Outside market hours")
            return

        logger.info("Running scan cycle...")

        for instrument in self.instruments:
            trade_data = self.scan_instrument(instrument)

            if trade_data:
                logger.info(f"Signal found for {instrument}: {trade_data['trade_type']} ({trade_data['agreement']}/3 agreement)")

                # Create pending trade
                trade_id = self.create_pending_trade(trade_data)
                if trade_id:
                    trade_data['id'] = trade_id

                    # Send Telegram alert
                    self.notifier.send_trade_alert(trade_data)
                    logger.info(f"Trade alert sent for #{trade_id}")

    def process_telegram_commands(self):
        """Process any Telegram commands"""
        if self.notifier.enabled:
            self.bot_handler.poll_and_respond()

    def run(self):
        """Main loop"""
        logger.info("=" * 60)
        logger.info("TRADE SCANNER STARTED")
        logger.info("=" * 60)
        logger.info(f"Instruments: {self.instruments}")
        logger.info(f"Scan interval: {self.scan_interval}s")
        logger.info(f"Min agreement: {self.min_signal_agreement}/3")
        logger.info(f"Market hours: {self.market_open} - {self.market_close}")
        logger.info("Using centralized RiskManagementCalculator")
        logger.info("  SL = 1.5x ATR, Target = 2.5x ATR")
        logger.info("=" * 60)

        # Send startup notification
        if self.notifier.enabled:
            self.notifier.send_message(f"""
🤖 <b>Trade Scanner Started</b>

Scanning: {', '.join(self.instruments)}
Interval: {self.scan_interval}s
Signal Rule: {self.min_signal_agreement}/3 agreement
SL/Target: ATR-based (1.5x/2.5x)

Reply /help for commands
""")

        while self.running:
            try:
                # Run scan
                self.run_scan_cycle()

                # Process Telegram commands
                self.process_telegram_commands()

                # Wait for next cycle
                time.sleep(self.scan_interval)

            except KeyboardInterrupt:
                logger.info("Scanner stopped by user")
                break
            except Exception as e:
                logger.error(f"Scanner error: {e}")
                time.sleep(10)

        # Send shutdown notification
        if self.notifier.enabled:
            self.notifier.send_message("🛑 Trade Scanner Stopped")

        logger.info("Scanner stopped")

    def stop(self):
        """Stop the scanner"""
        self.running = False


def main():
    """Main entry point"""
    # Handle Ctrl+C gracefully
    scanner = TradingScanner(
        instruments=['NIFTY'],  # Start with just NIFTY
        scan_interval=60,  # Scan every minute
        min_signal_agreement=3,
    )

    def signal_handler(signum, frame):
        logger.info("Received shutdown signal")
        scanner.stop()

    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    scanner.run()


if __name__ == "__main__":
    main()
