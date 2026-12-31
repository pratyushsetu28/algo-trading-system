#!/usr/bin/env python3
"""
Run Positional F&O Backtest with Daily Data
Tests the CPR strategy for positional trading (multi-day holds)
"""
import pandas as pd
import yfinance as yf
from datetime import datetime
from backtesting.engine import CPRBacktester
from config.settings import trading_config
from loguru import logger

def main():
    print("=" * 80)
    print("POSITIONAL F&O BACKTESTING - DAILY DATA")
    print("=" * 80)

    # Fetch daily data for NIFTY
    print("\n📊 Fetching NIFTY daily data from Yahoo Finance...")

    try:
        # Fetch 2 years of daily data
        nifty = yf.download("^NSEI", start="2022-01-01", end="2024-12-31", progress=False)

        if nifty.empty:
            print("❌ No data fetched. Please check your internet connection.")
            return

        # Clean column names (handle MultiIndex if present)
        if isinstance(nifty.columns, pd.MultiIndex):
            nifty.columns = [c[0].lower() if isinstance(c, tuple) else c.lower() for c in nifty.columns]
        else:
            nifty.columns = [c.lower() for c in nifty.columns]

        print(f"✅ Data fetched: {len(nifty)} days from {nifty.index[0].date()} to {nifty.index[-1].date()}")
        print(f"   Price range: ₹{nifty['close'].min():.2f} - ₹{nifty['close'].max():.2f}")

        # Run positional backtest
        print("\n🚀 Running POSITIONAL backtest...")
        print("   Strategy: CPR-based positional F&O trading")
        print("   Hold period: Up to 7 days per position")
        print("   Product type: NRML (carry forward)")
        print("   Stop loss: ATR-based (wider for positional)")
        print("   Target: 1.5x risk-reward ratio")

        # USE PRODUCTION SETTINGS FROM config/settings.py
        backtester = CPRBacktester(
            initial_capital=200000,
            atr_multiplier=1.0,  # 1.0x ATR as per production config
            risk_reward_ratio=1.5,  # 1.5x R:R as per production config
            min_adx=trading_config.min_adx_for_entry,  # 25 from production
            max_cpr_width_pct=trading_config.max_cpr_width_pct,  # 0.012 from production
            require_volume_spike=False,
            use_trailing_stop=True
        )

        print(f"   Using production settings:")
        print(f"   - Min ADX: {trading_config.min_adx_for_entry}")
        print(f"   - Max CPR Width: {trading_config.max_cpr_width_pct*100:.2f}%")
        print(f"   - Max Hold Days: {trading_config.max_position_hold_days}")

        result = backtester.run_backtest(nifty, "NIFTY")

        if result and result.total_trades > 0:
            # Print summary
            result.print_summary()

            # Show sample trades
            print("\n📈 Sample Trades (First 10):")
            print("-" * 80)
            for i, trade in enumerate(result.trades[:10], 1):
                pnl_emoji = "✅" if trade['pnl'] > 0 else "❌"
                print(f"{i:2d}. {pnl_emoji} {trade['date']} | {trade['trade_type']:5s} | "
                      f"Entry: {trade['entry_price']:8.2f} | Exit: {trade['exit_price']:8.2f} | "
                      f"P&L: ₹{trade['pnl']:8,.2f} | {trade['exit_reason']}")

            if len(result.trades) > 10:
                print(f"    ... and {len(result.trades) - 10} more trades")

            # Calculate additional positional metrics
            print("\n📊 Positional Trading Metrics:")
            print("-" * 80)

            # Calculate average holding period
            holding_periods = []
            for trade in result.trades:
                entry_date = pd.to_datetime(trade['date'])
                exit_date = pd.to_datetime(trade.get('exit_time', trade['date']))
                days_held = (exit_date - entry_date).days
                holding_periods.append(days_held)

            avg_hold = sum(holding_periods) / len(holding_periods) if holding_periods else 0
            max_hold = max(holding_periods) if holding_periods else 0

            print(f"Average Holding Period: {avg_hold:.1f} days")
            print(f"Maximum Holding Period: {max_hold} days")

            # Exit reason distribution
            exit_reasons = {}
            for trade in result.trades:
                reason = trade.get('exit_reason', 'Unknown')
                exit_reasons[reason] = exit_reasons.get(reason, 0) + 1

            print("\nExit Reason Distribution:")
            for reason, count in sorted(exit_reasons.items(), key=lambda x: x[1], reverse=True):
                pct = (count / len(result.trades)) * 100
                print(f"  {reason:20s}: {count:3d} trades ({pct:5.1f}%)")

            # Performance comparison
            nifty_return = ((nifty['close'].iloc[-1] - nifty['close'].iloc[0]) / nifty['close'].iloc[0]) * 100
            print(f"\n📈 Performance Comparison:")
            print(f"  Strategy Return:      {result.total_return_pct:+.2f}%")
            print(f"  NIFTY Buy & Hold:     {nifty_return:+.2f}%")
            print(f"  Outperformance:       {result.total_return_pct - nifty_return:+.2f}%")

            # Save results
            import json
            output_file = "positional_backtest_results.json"
            with open(output_file, 'w') as f:
                json.dump(result.to_dict(), f, indent=2)
            print(f"\n💾 Results saved to: {output_file}")

        else:
            print("\n⚠️  No trades generated. This could mean:")
            print("   - Market conditions didn't meet entry criteria")
            print("   - Try relaxing filters (ADX, CPR width, etc.)")

    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
