#!/usr/bin/env python3
"""
Algo Trading System - Main Entry Point
=======================================
Nifty & Bank Nifty Options/Futures Trading using:
- CPR (Central Pivot Range) Strategy
- 10 Technical Indicators
- News Sentiment Analysis
- Claude AI for Decision Making

Trading Rules:
- Max 1 losing trade/day → STOP
- Max 2 winning trades/day → STOP
- Max 3 total trades/day

Author: Algo Trading Bot
"""
import argparse
import sys
from datetime import datetime
import pandas as pd
from loguru import logger

# Configure logging
logger.remove()
logger.add(
    sys.stdout,
    format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{message}</cyan>",
    level="INFO"
)
logger.add(
    "logs/trading_{time:YYYY-MM-DD}.log",
    rotation="1 day",
    retention="30 days",
    level="DEBUG"
)


def run_backtest(args):
    """Run backtesting"""
    print("\n" + "=" * 60)
    print("BACKTEST MODE")
    print("=" * 60)

    try:
        import yfinance as yf
        from backtesting import CPRBacktester, run_quick_backtest

        instrument = args.instrument.upper()
        symbol_map = {
            "NIFTY": "^NSEI",
            "BANKNIFTY": "^NSEBANK"
        }

        symbol = symbol_map.get(instrument, "^NSEI")

        print(f"\nFetching historical data for {instrument}...")
        data = yf.download(
            symbol,
            start=args.start_date,
            end=args.end_date,
            progress=False,
            auto_adjust=True
        )

        if data.empty:
            print("Error: No data fetched. Check internet connection.")
            return

        # Handle multi-level columns from yfinance
        if isinstance(data.columns, pd.MultiIndex):
            data.columns = data.columns.get_level_values(0)
        data.columns = [str(c).lower() for c in data.columns]
        print(f"Data fetched: {len(data)} days")

        # Run backtest
        result = run_quick_backtest(
            data=data,
            instrument=instrument,
            initial_capital=args.capital
        )

        if result:
            result.print_summary()

            if args.show_trades:
                print("\n--- Recent Trades ---")
                for trade in result.trades[-10:]:
                    status = "✓" if trade['pnl'] > 0 else "✗"
                    print(f"{status} {trade['date']}: {trade['trade_type']} @ {trade['entry_price']:.2f} "
                          f"→ {trade['exit_price']:.2f} | P&L: ₹{trade['pnl']:,.2f}")

    except ImportError as e:
        print(f"Missing dependency: {e}")
        print("Install with: pip install yfinance")


def run_analysis(args):
    """Run single analysis without trading"""
    print("\n" + "=" * 60)
    print("ANALYSIS MODE")
    print("=" * 60)

    from trading import create_orchestrator

    orchestrator = create_orchestrator("paper")
    instrument = args.instrument.upper()

    print(f"\nAnalyzing {instrument}...")
    decision = orchestrator.analyze_instrument(instrument)

    if decision:
        print(f"\n{'=' * 40}")
        print(f"TRADE DECISION: {decision.action.value}")
        print(f"{'=' * 40}")
        print(f"Instrument: {decision.instrument} {decision.instrument_type.value}")
        if decision.strike_price:
            print(f"Strike: {decision.strike_price}")
        print(f"Confidence: {decision.confidence:.0%}")
        print(f"Entry: {decision.entry_price}")
        print(f"Stop Loss: {decision.stop_loss}")
        print(f"Target 1: {decision.target1}")
        print(f"Target 2: {decision.target2}")
        print(f"Risk:Reward: 1:{decision.risk_reward_ratio:.1f}")
        print(f"\nReasoning:\n{decision.reasoning}")
    else:
        print("No decision generated. Check API configuration.")


def run_paper_trading(args):
    """Run paper trading"""
    print("\n" + "=" * 60)
    print("PAPER TRADING MODE")
    print("=" * 60)
    print("Press Ctrl+C to stop\n")

    from trading import create_orchestrator

    orchestrator = create_orchestrator("paper")

    try:
        orchestrator.start(interval_seconds=args.interval)
    except KeyboardInterrupt:
        print("\nStopping...")
        orchestrator.stop()


def run_live_trading(args):
    """Run live trading (requires confirmation)"""
    print("\n" + "=" * 60)
    print("⚠️  LIVE TRADING MODE ⚠️")
    print("=" * 60)

    print("\nWARNING: This will execute REAL trades using your Zerodha account!")
    print("Make sure you have:")
    print("  1. Set KITE_API_KEY and KITE_API_SECRET in .env")
    print("  2. Generated a valid access token")
    print("  3. Sufficient margin in your account")
    print("  4. Understood the risks involved")

    confirm = input("\nType 'CONFIRM' to proceed: ")

    if confirm != "CONFIRM":
        print("Live trading cancelled.")
        return

    from trading import create_orchestrator

    orchestrator = create_orchestrator("live")

    try:
        orchestrator.start(interval_seconds=args.interval)
    except KeyboardInterrupt:
        print("\nStopping...")
        orchestrator.stop()


def show_status(args):
    """Show system status"""
    print("\n" + "=" * 60)
    print("SYSTEM STATUS")
    print("=" * 60)

    from config import trading_config, fno_config

    print(f"\nTrading Configuration:")
    print(f"  Instruments: {trading_config.instruments}")
    print(f"  Capital: ₹{trading_config.capital:,.2f}")
    print(f"  Max Loss/Trade: ₹{trading_config.max_loss_per_trade:,.2f}")
    print(f"  Max Daily Loss: ₹{trading_config.max_daily_loss:,.2f}")

    print(f"\nDaily Limits:")
    print(f"  Max Losing Trades: {trading_config.max_losing_trades_per_day}")
    print(f"  Max Winning Trades: {trading_config.max_winning_trades_per_day}")
    print(f"  Max Total Trades: {trading_config.max_total_trades_per_day}")

    print(f"\nF&O Configuration:")
    print(f"  NIFTY Lot Size: {fno_config.nifty_lot_size}")
    print(f"  BANKNIFTY Lot Size: {fno_config.banknifty_lot_size}")

    print(f"\nTrading Hours:")
    print(f"  Trading Start: {trading_config.trading_start}")
    print(f"  No New Trades After: {trading_config.no_new_trades_after}")
    print(f"  Square Off: {trading_config.square_off_time}")


def calculate_cpr(args):
    """Calculate CPR levels"""
    print("\n" + "=" * 60)
    print("CPR CALCULATOR")
    print("=" * 60)

    from indicators import CPRCalculator

    calculator = CPRCalculator()

    if args.high and args.low and args.close:
        cpr = calculator.calculate_cpr(
            high=args.high,
            low=args.low,
            close=args.close
        )

        print(f"\nInput (Previous Day):")
        print(f"  High: {args.high}")
        print(f"  Low: {args.low}")
        print(f"  Close: {args.close}")

        print(f"\nCPR Levels:")
        print(f"  R3: {cpr.r3}")
        print(f"  R2: {cpr.r2}")
        print(f"  R1: {cpr.r1}")
        print(f"  TC: {cpr.tc} ← Top Central")
        print(f"  Pivot: {cpr.pivot}")
        print(f"  BC: {cpr.bc} ← Bottom Central")
        print(f"  S1: {cpr.s1}")
        print(f"  S2: {cpr.s2}")
        print(f"  S3: {cpr.s3}")

        print(f"\nCPR Analysis:")
        print(f"  Width: {cpr.cpr_width} ({cpr.cpr_width_pct:.2%})")
        print(f"  Day Type: {cpr.day_type.value}")

        if args.current_price:
            signal, analysis = calculator.get_signal(args.current_price, cpr)
            print(f"\nCurrent Price: {args.current_price}")
            print(f"Position: {analysis['position']}")
            print(f"Signal: {signal.value}")
            print(f"Stop Loss: {analysis['stop_loss']}")
            print(f"Target: {analysis['target1']}")
    else:
        print("Please provide --high, --low, and --close values")
        print("Example: python main.py cpr --high 24500 --low 24200 --close 24350")


def main():
    parser = argparse.ArgumentParser(
        description="Algo Trading System for Nifty/BankNifty F&O",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py backtest --instrument NIFTY
  python main.py analyze --instrument BANKNIFTY
  python main.py paper --interval 60
  python main.py cpr --high 24500 --low 24200 --close 24350 --current_price 24400
  python main.py status
        """
    )

    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # Backtest command
    bt_parser = subparsers.add_parser("backtest", help="Run backtesting")
    bt_parser.add_argument("--instrument", default="NIFTY", help="NIFTY or BANKNIFTY")
    bt_parser.add_argument("--start-date", default="2023-01-01", help="Start date (YYYY-MM-DD)")
    bt_parser.add_argument("--end-date", default="2024-12-31", help="End date (YYYY-MM-DD)")
    bt_parser.add_argument("--capital", type=float, default=200000, help="Initial capital")
    bt_parser.add_argument("--show-trades", action="store_true", help="Show recent trades")

    # Analysis command
    analysis_parser = subparsers.add_parser("analyze", help="Run single analysis")
    analysis_parser.add_argument("--instrument", default="NIFTY", help="NIFTY or BANKNIFTY")

    # Paper trading command
    paper_parser = subparsers.add_parser("paper", help="Run paper trading")
    paper_parser.add_argument("--interval", type=int, default=60, help="Check interval in seconds")

    # Live trading command
    live_parser = subparsers.add_parser("live", help="Run live trading (REAL MONEY)")
    live_parser.add_argument("--interval", type=int, default=60, help="Check interval in seconds")

    # Status command
    status_parser = subparsers.add_parser("status", help="Show system status")

    # CPR calculator command
    cpr_parser = subparsers.add_parser("cpr", help="Calculate CPR levels")
    cpr_parser.add_argument("--high", type=float, help="Previous day high")
    cpr_parser.add_argument("--low", type=float, help="Previous day low")
    cpr_parser.add_argument("--close", type=float, help="Previous day close")
    cpr_parser.add_argument("--current_price", type=float, help="Current price for signal")

    args = parser.parse_args()

    if args.command == "backtest":
        run_backtest(args)
    elif args.command == "analyze":
        run_analysis(args)
    elif args.command == "paper":
        run_paper_trading(args)
    elif args.command == "live":
        run_live_trading(args)
    elif args.command == "status":
        show_status(args)
    elif args.command == "cpr":
        calculate_cpr(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
