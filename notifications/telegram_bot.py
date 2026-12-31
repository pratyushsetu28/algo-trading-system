"""
Telegram Trading Bot
====================
Sends trade notifications and receives approval via Telegram.

Setup:
1. Create a bot via @BotFather on Telegram
2. Get your bot token
3. Get your chat_id (send /start to your bot, then use get_updates)
4. Set TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID in .env

Commands:
- /status - Get current market status
- /signals - Get all current signals
- /approve <trade_id> - Approve a pending trade
- /reject <trade_id> - Reject a pending trade
- /pending - List pending trades
- /stop - Stop trading for today
"""
import os
import sys
import asyncio
import requests
from datetime import datetime
from typing import Optional, Dict
from dataclasses import dataclass
from loguru import logger

# Add parent directory for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Load .env file
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass  # python-dotenv not installed


@dataclass
class TelegramConfig:
    """Telegram bot configuration"""
    bot_token: str
    chat_id: str
    enabled: bool = True


class TelegramNotifier:
    """
    Telegram notification service for trading alerts

    Usage:
        notifier = TelegramNotifier(bot_token="YOUR_TOKEN", chat_id="YOUR_CHAT_ID")
        notifier.send_trade_alert(trade_data)
    """

    def __init__(self, bot_token: str = None, chat_id: str = None):
        self.bot_token = bot_token or os.getenv('TELEGRAM_BOT_TOKEN', '')
        self.chat_id = chat_id or os.getenv('TELEGRAM_CHAT_ID', '')
        self.base_url = f"https://api.telegram.org/bot{self.bot_token}"
        self.enabled = bool(self.bot_token and self.chat_id)

        if not self.enabled:
            logger.warning("Telegram notifications disabled - missing bot_token or chat_id")

    def send_message(self, text: str, parse_mode: str = "HTML") -> bool:
        """Send a message to Telegram"""
        if not self.enabled:
            logger.debug(f"Telegram disabled, would send: {text[:100]}...")
            return False

        try:
            url = f"{self.base_url}/sendMessage"
            payload = {
                "chat_id": self.chat_id,
                "text": text,
                "parse_mode": parse_mode,
                "disable_web_page_preview": True,
            }

            response = requests.post(url, json=payload, timeout=10)

            if response.status_code == 200:
                logger.info("Telegram message sent successfully")
                return True
            else:
                logger.error(f"Telegram error: {response.status_code} - {response.text}")
                return False

        except Exception as e:
            logger.error(f"Failed to send Telegram message: {e}")
            return False

    def send_trade_alert(self, trade: Dict) -> bool:
        """
        Send a trade alert notification

        Args:
            trade: Dict with trade details (instrument, type, entry, sl, target, etc.)
        """
        instrument = trade.get('instrument', 'NIFTY')
        trade_type = trade.get('trade_type', 'LONG')
        entry = trade.get('entry_price', 0)
        sl = trade.get('stop_loss', 0)
        target = trade.get('target1', 0)
        rr = trade.get('risk_reward', 0)
        trade_id = trade.get('id', 'N/A')

        # Signals summary
        cpr_signal = trade.get('cpr_signal', 'N/A')
        tech_signal = trade.get('technical_signal', 'N/A')
        news_signal = trade.get('news_signal', 'N/A')
        claude_signal = trade.get('claude_signal', 'N/A')

        emoji = "🟢" if trade_type == "LONG" else "🔴"
        direction = "📈 BULLISH" if trade_type == "LONG" else "📉 BEARISH"

        message = f"""
{emoji} <b>NEW TRADE SIGNAL</b> {emoji}

<b>Instrument:</b> {instrument}
<b>Direction:</b> {direction}

💰 <b>Entry:</b> {entry:.2f}
🛑 <b>Stop Loss:</b> {sl:.2f}
🎯 <b>Target:</b> {target:.2f}
📊 <b>R:R Ratio:</b> 1:{rr:.1f}

<b>Signal Agreement:</b>
• CPR: {cpr_signal}
• Technical: {tech_signal}
• News: {news_signal}
• AI: {claude_signal}

<b>Trade ID:</b> #{trade_id}

Reply with:
/approve {trade_id} - To execute trade
/reject {trade_id} - To skip this trade
"""
        return self.send_message(message)

    def send_trade_executed(self, trade: Dict) -> bool:
        """Send notification when trade is executed"""
        message = f"""
✅ <b>TRADE EXECUTED</b>

<b>{trade.get('instrument', 'NIFTY')}</b> {trade.get('trade_type', 'LONG')}
Entry: {trade.get('entry_price', 0):.2f}
Qty: {trade.get('quantity', 0)}

SL: {trade.get('stop_loss', 0):.2f}
Target: {trade.get('target', 0):.2f}

Trade ID: #{trade.get('id', 'N/A')}
Time: {datetime.now().strftime('%H:%M:%S')}
"""
        return self.send_message(message)

    def send_trade_closed(self, trade: Dict, pnl: float, reason: str) -> bool:
        """Send notification when trade is closed"""
        emoji = "🎉" if pnl > 0 else "💔"
        status = "PROFIT" if pnl > 0 else "LOSS"

        message = f"""
{emoji} <b>TRADE CLOSED - {status}</b>

<b>{trade.get('instrument', 'NIFTY')}</b> {trade.get('trade_type', 'LONG')}

Exit Price: {trade.get('exit_price', 0):.2f}
Exit Reason: {reason}

<b>P&L: {"+" if pnl > 0 else ""}₹{pnl:,.0f}</b>
Points: {trade.get('pnl_points', 0):.1f}

Trade ID: #{trade.get('id', 'N/A')}
"""
        return self.send_message(message)

    def send_daily_summary(self, stats: Dict) -> bool:
        """Send end of day summary"""
        total_pnl = stats.get('total_pnl', 0)
        emoji = "🎉" if total_pnl > 0 else "📊"

        message = f"""
{emoji} <b>DAILY TRADING SUMMARY</b>

📅 Date: {datetime.now().strftime('%d %b %Y')}

Total Trades: {stats.get('total_trades', 0)}
Wins: {stats.get('wins', 0)} ✅
Losses: {stats.get('losses', 0)} ❌

<b>Total P&L: {"+" if total_pnl > 0 else ""}₹{total_pnl:,.0f}</b>

Best Trade: +₹{stats.get('best_trade', 0):,.0f}
Worst Trade: ₹{stats.get('worst_trade', 0):,.0f}
"""
        return self.send_message(message)

    def send_market_status(self, status: Dict) -> bool:
        """Send current market status"""
        message = f"""
📊 <b>MARKET STATUS</b>

<b>{status.get('instrument', 'NIFTY')}</b>
LTP: {status.get('ltp', 0):.2f}
Change: {status.get('change_pct', 0):.2f}%

<b>CPR Position:</b> {status.get('cpr_position', 'N/A')}
<b>Day Type:</b> {status.get('day_type', 'N/A')}

<b>Signals:</b>
• CPR: {status.get('cpr_signal', 'N/A')}
• Technical: {status.get('tech_signal', 'N/A')}
• News: {status.get('news_signal', 'N/A')}

Can Trade: {'✅ Yes' if status.get('can_trade', False) else '❌ No'}
"""
        return self.send_message(message)

    def get_updates(self, offset: int = None) -> list:
        """Get updates (messages) from Telegram"""
        if not self.enabled:
            return []

        try:
            url = f"{self.base_url}/getUpdates"
            params = {"timeout": 30}
            if offset:
                params["offset"] = offset

            response = requests.get(url, params=params, timeout=35)

            if response.status_code == 200:
                data = response.json()
                return data.get("result", [])
            return []

        except Exception as e:
            logger.error(f"Failed to get updates: {e}")
            return []


class TelegramBotHandler:
    """
    Handles Telegram bot commands for trade approval workflow
    """

    def __init__(self, notifier: TelegramNotifier):
        self.notifier = notifier
        self.last_update_id = 0

    def process_command(self, text: str, chat_id: str) -> Optional[str]:
        """Process a command and return response"""
        if not text.startswith('/'):
            return None

        parts = text.split()
        command = parts[0].lower()
        args = parts[1:] if len(parts) > 1 else []

        if command == '/start':
            return self._cmd_start()
        elif command == '/help':
            return self._cmd_help()
        elif command == '/status':
            return self._cmd_status()
        elif command == '/signals':
            return self._cmd_signals()
        elif command == '/pending':
            return self._cmd_pending()
        elif command == '/approve' and args:
            return self._cmd_approve(args[0])
        elif command == '/reject' and args:
            return self._cmd_reject(args[0])
        elif command == '/stop':
            return self._cmd_stop()
        else:
            return "Unknown command. Use /help for available commands."

    def _cmd_start(self) -> str:
        return """
🤖 <b>Algo Trading Bot Active</b>

I'll send you trade alerts when good opportunities arise.

Commands:
/status - Market status
/signals - Current signals
/pending - Pending trades
/approve [id] - Approve trade
/reject [id] - Reject trade
/help - Show help

Stay tuned for alerts! 📊
"""

    def _cmd_help(self) -> str:
        return """
<b>Available Commands:</b>

/status - Get current market status
/signals - Get all current signals
/pending - List pending trades
/approve [trade_id] - Approve a pending trade
/reject [trade_id] - Reject a pending trade
/stop - Stop trading for today

<b>Trade Alerts:</b>
When a trade signal is generated, I'll send you an alert with entry, SL, and target. Reply with /approve or /reject.
"""

    def _cmd_status(self) -> str:
        try:
            from dashboard.services import get_trading_service
            service = get_trading_service()

            # Get all combined signals for complete status
            combined = service.get_combined_signal('NIFTY')
            signals = combined.get('signals', {})

            live = service.get_live_data('NIFTY')
            cpr = signals.get('cpr', {})
            tech = signals.get('technical', {})
            news = signals.get('news', {})

            # Determine signal emoji
            combined_signal = combined.get('signal', 'NEUTRAL')
            signal_emoji = "🟢" if combined_signal == "BUY" else "🔴" if combined_signal == "SELL" else "⚪"

            return f"""
📊 <b>NIFTY Status</b>

<b>LTP:</b> {live.get('ltp', 0):.2f}
<b>Change:</b> {live.get('change_pct', 0):+.2f}%

<b>CPR Analysis:</b>
• Signal: {cpr.get('signal', 'N/A')}
• Position: {cpr.get('position', 'N/A')}
• Day Type: {cpr.get('day_type', 'N/A')}

<b>All Signals (3/3 rule):</b>
• CPR: {cpr.get('signal', 'N/A')}
• Technical: {tech.get('signal', 'N/A')}
• News: {news.get('signal', 'N/A')}

{signal_emoji} <b>Combined:</b> {combined_signal}
<b>Agreement:</b> {combined.get('agreement', 'N/A')}
"""
        except Exception as e:
            return f"Error getting status: {e}"

    def _cmd_signals(self) -> str:
        try:
            from dashboard.services import get_trading_service
            service = get_trading_service()

            combined = service.get_combined_signal('NIFTY')
            signals = combined.get('signals', {})

            cpr = signals.get('cpr', {})
            tech = signals.get('technical', {})
            news = signals.get('news', {})

            # Determine signal emoji
            combined_signal = combined.get('signal', 'NEUTRAL')
            signal_emoji = "🟢" if combined_signal == "BUY" else "🔴" if combined_signal == "SELL" else "⚪"

            return f"""
📊 <b>NIFTY Signals (3/3 Rule)</b>

{signal_emoji} <b>Combined:</b> {combined_signal}
<b>Agreement:</b> {combined.get('agreement', 'N/A')}

<b>Individual Signals:</b>
• CPR: {cpr.get('signal', 'N/A')}
• Technical: {tech.get('signal', 'N/A')}
• News: {news.get('signal', 'N/A')}

<b>Risk Management:</b>
• Entry: {combined.get('entry_price', 0):.2f}
• SL: {combined.get('stop_loss', 0):.2f} (1.5x ATR)
• T1: {combined.get('target1', 0):.2f} (2.5x ATR)
• T2: {combined.get('target2', 0):.2f} (4x ATR)
"""
        except Exception as e:
            return f"Error getting signals: {e}"

    def _cmd_pending(self) -> str:
        try:
            import django
            django.setup()
            from dashboard.models import PendingTrade

            pending = PendingTrade.objects.filter(status='PENDING').order_by('-created_at')[:5]

            if not pending:
                return "No pending trades."

            msg = "<b>Pending Trades:</b>\n\n"
            for t in pending:
                msg += f"#{t.id} {t.instrument} {t.trade_type} @ {t.entry_price:.2f}\n"
                msg += f"   SL: {t.stop_loss:.2f} | T: {t.target1:.2f}\n\n"

            return msg
        except Exception as e:
            return f"Error: {e}"

    def _cmd_approve(self, trade_id: str) -> str:
        try:
            import django
            django.setup()
            from dashboard.models import PendingTrade, ExecutedTrade, DailyStats
            from django.utils import timezone

            trade = PendingTrade.objects.get(id=int(trade_id))

            if trade.status != 'PENDING':
                return f"Trade #{trade_id} is not pending (status: {trade.status})"

            # Check daily limits
            today = timezone.now().date()
            daily_stats, _ = DailyStats.objects.get_or_create(date=today)
            can_trade, reason = daily_stats.can_trade()

            if not can_trade:
                return f"Cannot trade: {reason}"

            # Approve trade
            trade.status = 'APPROVED'
            trade.confirmed_at = timezone.now()
            trade.save()

            # Create executed trade
            ExecutedTrade.objects.create(
                pending_trade=trade,
                instrument=trade.instrument,
                instrument_type=trade.instrument_type,
                trade_type=trade.trade_type,
                entry_price=trade.entry_price,
                entry_time=timezone.now(),
                stop_loss=trade.stop_loss,
                target=trade.target1,
                quantity=trade.quantity,
                status='OPEN',
            )

            daily_stats.total_trades += 1
            daily_stats.save()

            return f"✅ Trade #{trade_id} APPROVED and executed!"

        except PendingTrade.DoesNotExist:
            return f"Trade #{trade_id} not found"
        except Exception as e:
            return f"Error: {e}"

    def _cmd_reject(self, trade_id: str) -> str:
        try:
            import django
            django.setup()
            from dashboard.models import PendingTrade

            trade = PendingTrade.objects.get(id=int(trade_id))
            trade.status = 'REJECTED'
            trade.save()

            return f"❌ Trade #{trade_id} rejected"

        except PendingTrade.DoesNotExist:
            return f"Trade #{trade_id} not found"
        except Exception as e:
            return f"Error: {e}"

    def _cmd_stop(self) -> str:
        try:
            import django
            django.setup()
            from dashboard.models import DailyStats
            from django.utils import timezone

            today = timezone.now().date()
            daily_stats, _ = DailyStats.objects.get_or_create(date=today)
            daily_stats.trading_stopped = True
            daily_stats.save()

            return "🛑 Trading stopped for today"
        except Exception as e:
            return f"Error: {e}"

    def poll_and_respond(self):
        """Poll for updates and respond to commands"""
        updates = self.notifier.get_updates(offset=self.last_update_id + 1)

        for update in updates:
            self.last_update_id = update.get("update_id", self.last_update_id)

            message = update.get("message", {})
            text = message.get("text", "")
            chat_id = message.get("chat", {}).get("id")

            if text and chat_id:
                response = self.process_command(text, str(chat_id))
                if response:
                    self.notifier.send_message(response)


# Test function
if __name__ == "__main__":
    print("=" * 60)
    print("TELEGRAM NOTIFIER TEST")
    print("=" * 60)

    # Check if tokens are set
    bot_token = os.getenv('TELEGRAM_BOT_TOKEN', '')
    chat_id = os.getenv('TELEGRAM_CHAT_ID', '')

    if not bot_token or not chat_id:
        print("\nTo use Telegram notifications:")
        print("1. Create a bot via @BotFather on Telegram")
        print("2. Set environment variables:")
        print("   export TELEGRAM_BOT_TOKEN='your_bot_token'")
        print("   export TELEGRAM_CHAT_ID='your_chat_id'")
        print("\nTo get your chat_id:")
        print("   1. Send /start to your bot")
        print("   2. Visit: https://api.telegram.org/bot<TOKEN>/getUpdates")
        print("   3. Look for 'chat':{'id': YOUR_CHAT_ID}")
    else:
        notifier = TelegramNotifier()
        print(f"Telegram enabled: {notifier.enabled}")

        # Send test message
        if notifier.enabled:
            notifier.send_message("🤖 Algo Trading Bot is online!")
            print("Test message sent!")
