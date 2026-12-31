"""
Trading Dashboard Views
========================
Views for the trading dashboard UI
"""
from django.shortcuts import render, redirect, get_object_or_404
from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
from django.utils import timezone
from django.conf import settings
from datetime import datetime
import json
from loguru import logger

from .models import TradeSignal, PendingTrade, ExecutedTrade, DailyStats
from .services import get_trading_service
from trading.order_executor import get_order_executor
from config.settings import execution_config

# Trading mode: True = paper trading, False = real trading
PAPER_TRADE = execution_config.paper_trade


def dashboard(request):
    """
    Main dashboard view showing all signals and market data
    """
    instrument = request.GET.get('instrument', 'NIFTY')

    # Get pending trades awaiting confirmation
    pending_trades = PendingTrade.objects.filter(status='PENDING').order_by('-created_at')[:5]

    # Get recent executed trades
    recent_trades = ExecutedTrade.objects.all()[:10]

    # Get today's stats
    today = timezone.now().date()
    daily_stats, _ = DailyStats.objects.get_or_create(date=today)
    can_trade, stop_reason = daily_stats.can_trade()

    context = {
        'instrument': instrument,
        'pending_trades': pending_trades,
        'pending_count': pending_trades.count(),
        'recent_trades': recent_trades,
        'daily_stats': daily_stats,
        'can_trade': can_trade,
        'stop_reason': stop_reason,
    }

    return render(request, 'dashboard/index.html', context)


def api_live_data(request):
    """
    API endpoint for live market data
    """
    instrument = request.GET.get('instrument', 'NIFTY')
    service = get_trading_service()

    data = service.get_live_data(instrument)
    return JsonResponse(data)


def api_cpr_signal(request):
    """
    API endpoint for CPR signal
    """
    instrument = request.GET.get('instrument', 'NIFTY')
    service = get_trading_service()

    data = service.get_cpr_signal(instrument)
    return JsonResponse(data)


def api_technical_signal(request):
    """
    API endpoint for technical indicators signal
    """
    instrument = request.GET.get('instrument', 'NIFTY')
    service = get_trading_service()

    data = service.get_technical_signal(instrument)
    return JsonResponse(data)


def api_news_signal(request):
    """
    API endpoint for news sentiment signal
    """
    instrument = request.GET.get('instrument', 'NIFTY')
    service = get_trading_service()

    data = service.get_news_signal(instrument)
    return JsonResponse(data)


def api_claude_signal(request):
    """
    API endpoint for Claude AI signal - DEPRECATED (AI removed)
    Returns empty signal for backward compatibility
    """
    return JsonResponse({
        'signal': 'N/A',
        'message': 'AI signal removed - using 3/3 rule (CPR + Technical + News)'
    })


def api_combined_signal(request):
    """
    API endpoint for combined signal from all sources
    """
    instrument = request.GET.get('instrument', 'NIFTY')
    service = get_trading_service()

    data = service.get_combined_signal(instrument)
    return JsonResponse(data)


def api_all_signals(request):
    """
    API endpoint returning all signals at once for efficiency
    """
    instrument = request.GET.get('instrument', 'NIFTY')
    service = get_trading_service()

    # Get all signals
    live_data = service.get_live_data(instrument)
    cpr = service.get_cpr_signal(instrument)
    technical = service.get_technical_signal(instrument)
    news = service.get_news_signal(instrument)
    combined = service.get_combined_signal(instrument)

    return JsonResponse({
        'timestamp': timezone.now().isoformat(),
        'instrument': instrument,
        'live_data': live_data,
        'signals': {
            'cpr': cpr,
            'technical': technical,
            'news': news,
            'combined': combined,
        }
    })


@csrf_exempt
def api_generate_trade(request):
    """
    Generate a pending trade based on current signals.
    Accepts 'force=true' to bypass signal agreement check for manual trades.
    """
    if request.method != 'POST':
        return JsonResponse({'error': 'POST required'}, status=405)

    instrument = request.POST.get('instrument', 'NIFTY')
    force = request.POST.get('force', 'false').lower() == 'true'
    service = get_trading_service()

    # Get combined signal
    combined = service.get_combined_signal(instrument)

    # Create pending trade - force=True bypasses agreement check
    trade_data = service.create_pending_trade(instrument, combined, force=force)

    if trade_data['status'] == 'pending':
        # Save to database
        trade = trade_data['trade']
        pending = PendingTrade.objects.create(
            instrument=trade['instrument'],
            instrument_type=trade['instrument_type'],
            trade_type=trade['trade_type'],
            strike_price=trade.get('strike_price'),
            entry_price=trade['entry_price'],
            stop_loss=trade['stop_loss'],
            target1=trade['target1'],
            target2=trade.get('target2'),
            quantity=trade['quantity'],
            risk_reward_ratio=trade['risk_reward'],
            cpr_signal=trade['cpr_signal'],
            cpr_details=trade['cpr_details'],
            technical_signal=trade['technical_signal'],
            technical_score=trade['technical_score'],
            technical_details=trade['technical_details'],
            news_signal=trade['news_signal'],
            news_sentiment=trade['news_sentiment'],
            news_details=trade['news_details'],
            # AI signal removed - using N/A for backward compatibility
            claude_signal=trade.get('claude_signal', 'N/A'),
            claude_confidence=trade.get('claude_confidence', 0),
            claude_reasoning=trade.get('claude_reasoning', 'AI signal removed - using 3/3 rule'),
        )
        trade_data['trade_id'] = pending.id

    return JsonResponse(trade_data)


@csrf_exempt
def api_confirm_trade(request, trade_id):
    """
    Confirm or reject a pending trade
    Places real bracket order via Zerodha Kite when approved
    """
    if request.method != 'POST':
        return JsonResponse({'error': 'POST required'}, status=405)

    action = request.POST.get('action', 'reject')
    notes = request.POST.get('notes', '')

    try:
        pending = PendingTrade.objects.get(id=trade_id)

        if action == 'approve':
            # Check daily limits
            today = timezone.now().date()
            daily_stats, _ = DailyStats.objects.get_or_create(date=today)
            can_trade, reason = daily_stats.can_trade()

            if not can_trade:
                return JsonResponse({'error': reason}, status=400)

            # Get order executor (paper_trade mode from settings)
            executor = get_order_executor(paper_trade=PAPER_TRADE)

            # Check if market is open (skip for paper trading)
            if not PAPER_TRADE and not executor.is_market_open():
                return JsonResponse({
                    'error': 'Market is closed. Cannot place orders.',
                    'market_status': executor.get_trading_status()
                }, status=400)

            # Place bracket order
            order_result = executor.place_bracket_order(
                instrument=pending.instrument,
                trade_type=pending.trade_type,
                entry_price=pending.entry_price,
                stop_loss=pending.stop_loss,
                target=pending.target1,
                num_lots=1,  # Default to 1 lot
                tag=f"algo_trade_{pending.id}"
            )

            if order_result['status'] != 'success':
                logger.error(f"Order placement failed: {order_result}")
                return JsonResponse({
                    'error': f"Order failed: {order_result.get('error', 'Unknown error')}",
                    'details': order_result
                }, status=400)

            # Order placed successfully
            pending.status = 'APPROVED'
            pending.confirmed_at = timezone.now()
            pending.user_notes = notes
            pending.save()

            # Create executed trade with order ID
            executed = ExecutedTrade.objects.create(
                pending_trade=pending,
                instrument=pending.instrument,
                instrument_type=pending.instrument_type,
                trade_type=pending.trade_type,
                strike_price=pending.strike_price,
                entry_price=pending.entry_price,
                entry_time=timezone.now(),
                stop_loss=pending.stop_loss,
                target=pending.target1,
                quantity=order_result.get('quantity', pending.quantity),
                status='OPEN',
                entry_order_id=order_result.get('order_id', ''),
            )

            # Update daily stats
            daily_stats.total_trades += 1
            daily_stats.save()

            # Start position monitor if not running
            executor.start_position_monitor(callback=_on_position_update)

            logger.info(f"Trade executed: {executed.id} | Order: {order_result.get('order_id')}")

            return JsonResponse({
                'status': 'approved',
                'executed_trade_id': executed.id,
                'order_id': order_result.get('order_id'),
                'symbol': order_result.get('symbol'),
                'paper_trade': order_result.get('paper_trade', True),
                'message': f"{'Paper' if order_result.get('paper_trade') else 'Real'} order placed: {order_result.get('order_id')}"
            })

        else:
            pending.status = 'REJECTED'
            pending.user_notes = notes
            pending.save()

            return JsonResponse({
                'status': 'rejected',
                'message': 'Trade rejected'
            })

    except PendingTrade.DoesNotExist:
        return JsonResponse({'error': 'Trade not found'}, status=404)
    except Exception as e:
        logger.error(f"Error confirming trade: {e}")
        return JsonResponse({'error': str(e)}, status=500)


def _on_position_update(event_type: str, data: dict):
    """
    Callback for position updates from the monitor
    Updates ExecutedTrade when SL/Target is hit or EOD square-off
    """
    try:
        order_id = data.get('order_id')
        if not order_id:
            return

        # Find the executed trade by order ID
        try:
            trade = ExecutedTrade.objects.get(entry_order_id=order_id)
        except ExecutedTrade.DoesNotExist:
            logger.warning(f"Trade not found for order: {order_id}")
            return

        pnl = data.get('pnl', 0)

        if event_type == 'TARGET':
            trade.status = 'CLOSED_PROFIT'
            trade.exit_reason = 'Target Hit'
        elif event_type == 'STOPLOSS':
            trade.status = 'CLOSED_LOSS'
            trade.exit_reason = 'Stop Loss Hit'
        elif event_type == 'EOD_SQUAREOFF':
            trade.status = 'CLOSED_SQUARE_OFF'
            trade.exit_reason = 'EOD Square Off'
        else:
            trade.exit_reason = event_type

        trade.pnl = pnl
        trade.exit_time = timezone.now()
        trade.save()

        # Update daily stats
        today = timezone.now().date()
        daily_stats, _ = DailyStats.objects.get_or_create(date=today)

        if pnl > 0:
            daily_stats.winning_trades += 1
        else:
            daily_stats.losing_trades += 1

        daily_stats.daily_pnl += pnl
        daily_stats.save()

        logger.info(f"Trade {trade.id} closed: {event_type} | P&L: {pnl}")

    except Exception as e:
        logger.error(f"Error updating position: {e}")


def trade_detail(request, trade_id):
    """
    View for trade confirmation detail
    """
    pending = get_object_or_404(PendingTrade, id=trade_id)

    context = {
        'trade': pending,
        'signals': pending.get_all_signals_summary(),
    }

    return render(request, 'dashboard/trade_detail.html', context)


def pending_trades(request):
    """
    View all pending trades
    """
    trades = PendingTrade.objects.filter(status='PENDING').order_by('-created_at')

    return render(request, 'dashboard/pending_trades.html', {'trades': trades})


def trade_history(request):
    """
    View trade history - includes both executed and rejected trades
    """
    # Get executed trades
    executed_trades = list(ExecutedTrade.objects.all().order_by('-entry_time')[:50])

    # Get rejected trades from PendingTrade
    rejected_trades = list(PendingTrade.objects.filter(status='REJECTED').order_by('-created_at')[:50])

    # Combine and sort by time (most recent first)
    # Create a unified format for display
    all_trades = []

    for trade in executed_trades:
        all_trades.append({
            'id': trade.id,
            'instrument': trade.instrument,
            'trade_type': trade.trade_type,
            'entry_price': trade.entry_price,
            'exit_price': trade.exit_price,
            'stop_loss': trade.stop_loss,
            'target': trade.target,
            'pnl': trade.pnl,
            'status': trade.status,
            'entry_time': trade.entry_time,
            'exit_time': trade.exit_time,
            'is_rejected': False,
        })

    for trade in rejected_trades:
        all_trades.append({
            'id': trade.id,
            'instrument': trade.instrument,
            'trade_type': trade.trade_type,
            'entry_price': trade.entry_price,
            'exit_price': None,
            'stop_loss': trade.stop_loss,
            'target': trade.target1,
            'pnl': 0,
            'status': 'REJECTED',
            'entry_time': trade.created_at,
            'exit_time': None,
            'is_rejected': True,
            'cpr_signal': trade.cpr_signal,
            'technical_signal': trade.technical_signal,
            'news_signal': trade.news_signal,
            'user_notes': trade.user_notes,
        })

    # Sort by time (most recent first)
    all_trades.sort(key=lambda x: x['entry_time'], reverse=True)
    all_trades = all_trades[:50]  # Limit to 50 total

    # Calculate summary stats (only for executed trades)
    total_pnl = sum(t.pnl for t in executed_trades)
    wins = len([t for t in executed_trades if t.pnl > 0])
    losses = len([t for t in executed_trades if t.pnl <= 0 and t.status == 'CLOSED'])
    win_rate = wins / len([t for t in executed_trades if t.status == 'CLOSED']) * 100 if [t for t in executed_trades if t.status == 'CLOSED'] else 0
    rejected_count = len(rejected_trades)

    context = {
        'trades': all_trades,
        'total_pnl': total_pnl,
        'wins': wins,
        'losses': losses,
        'win_rate': win_rate,
        'rejected_count': rejected_count,
    }

    return render(request, 'dashboard/trade_history.html', context)


def api_pending_trades(request):
    """
    API endpoint for pending trades (used to refresh notification dropdown)
    """
    pending_trades = PendingTrade.objects.filter(status='PENDING').order_by('-created_at')[:10]

    trades = []
    for trade in pending_trades:
        trades.append({
            'id': trade.id,
            'instrument': trade.instrument,
            'trade_type': trade.trade_type,
            'entry_price': str(trade.entry_price),
            'stop_loss': str(trade.stop_loss),
            'target1': str(trade.target1),
            'cpr_signal': trade.cpr_signal or 'HOLD',
            'technical_signal': trade.technical_signal or 'HOLD',
            'news_signal': trade.news_signal or 'HOLD',
            'created_at': trade.created_at.isoformat(),
        })

    return JsonResponse({
        'trades': trades,
        'count': len(trades),
    })


def api_chart_data(request):
    """
    API endpoint for chart data (OHLC candlestick data with indicators)
    Always returns 5-minute data for 5 days in IST timezone
    Uses ETF data for volume (since index doesn't have volume)
    """
    import yfinance as yf
    import pandas as pd
    import numpy as np
    import pytz

    instrument = request.GET.get('instrument', 'NIFTY')
    interval = '5m'  # Fixed to 5-minute
    period = '5d'    # Fixed to 5 days

    # Index symbols for price data
    symbol_map = {"NIFTY": "^NSEI", "BANKNIFTY": "^NSEBANK"}
    symbol = symbol_map.get(instrument, "^NSEI")

    # ETF symbols for volume data (ETFs have real volume, indices don't)
    etf_map = {"NIFTY": "NIFTYBEES.NS", "BANKNIFTY": "BANKBEES.NS"}
    etf_symbol = etf_map.get(instrument, "NIFTYBEES.NS")

    # IST timezone
    ist = pytz.timezone('Asia/Kolkata')

    try:
        # Fetch index data for price - get extra for indicator warmup
        data = yf.download(symbol, period='1mo', interval=interval, progress=False, auto_adjust=True)

        # Fetch ETF data for volume (ETFs have actual trading volume)
        etf_data = yf.download(etf_symbol, period='1mo', interval=interval, progress=False, auto_adjust=True)

        if data.empty:
            return JsonResponse({'error': 'No data available'}, status=404)

        # Flatten columns if MultiIndex
        if isinstance(data.columns, pd.MultiIndex):
            data.columns = data.columns.get_level_values(0)
        data.columns = [str(c).lower() for c in data.columns]

        # Process ETF data for volume and merge with index data
        if not etf_data.empty:
            if isinstance(etf_data.columns, pd.MultiIndex):
                etf_data.columns = etf_data.columns.get_level_values(0)
            etf_data.columns = [str(c).lower() for c in etf_data.columns]
            # Merge ETF volume into main data (using index alignment)
            if 'volume' in etf_data.columns:
                data['etf_volume'] = etf_data['volume'].reindex(data.index, method='nearest')

        # Fallback to 0 if no ETF volume
        if 'etf_volume' not in data.columns:
            data['etf_volume'] = 0

        # Calculate technical indicators
        # EMA 9 and 21
        data['ema9'] = data['close'].ewm(span=9, adjust=False).mean()
        data['ema21'] = data['close'].ewm(span=21, adjust=False).mean()

        # Bollinger Bands (20, 2)
        bb_period = 20
        data['bb_mid'] = data['close'].rolling(window=bb_period).mean()
        bb_std = data['close'].rolling(window=bb_period).std()
        data['bb_upper'] = data['bb_mid'] + (bb_std * 2)
        data['bb_lower'] = data['bb_mid'] - (bb_std * 2)

        # SuperTrend (ATR period=10, multiplier=3)
        atr_period = 10
        multiplier = 3
        high = data['high']
        low = data['low']
        close = data['close']

        tr1 = high - low
        tr2 = abs(high - close.shift(1))
        tr3 = abs(low - close.shift(1))
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        atr = tr.rolling(window=atr_period).mean()

        hl2 = (high + low) / 2
        upper_band = hl2 + (multiplier * atr)
        lower_band = hl2 - (multiplier * atr)

        supertrend = pd.Series(index=data.index, dtype=float)
        direction = pd.Series(index=data.index, dtype=int)

        for i in range(atr_period, len(data)):
            if close.iloc[i] > upper_band.iloc[i-1]:
                direction.iloc[i] = 1
            elif close.iloc[i] < lower_band.iloc[i-1]:
                direction.iloc[i] = -1
            else:
                direction.iloc[i] = direction.iloc[i-1] if i > atr_period else 1

            if direction.iloc[i] == 1:
                supertrend.iloc[i] = lower_band.iloc[i]
            else:
                supertrend.iloc[i] = upper_band.iloc[i]

        data['supertrend'] = supertrend
        data['supertrend_direction'] = direction

        # Trim data to 5 days (~390 candles for 5m timeframe)
        # 5 days * 78 candles per day (6.5 hrs * 12 candles/hr)
        if len(data) > 390:
            data = data.tail(390)

        # Convert to list of candles with indicators
        candles = []
        ema9_data = []
        ema21_data = []
        bb_upper_data = []
        bb_lower_data = []
        bb_mid_data = []
        supertrend_data = []
        volume_data = []

        for idx, row in data.iterrows():
            # Get UTC timestamp - frontend localization handles IST display
            if idx.tzinfo is None:
                # If naive datetime, localize to UTC
                utc_time = pytz.utc.localize(idx.to_pydatetime())
            else:
                utc_time = idx.to_pydatetime().astimezone(pytz.utc)

            # Use UTC timestamp - frontend's localization formatters handle IST display
            ts = int(utc_time.timestamp())

            candles.append({
                'time': ts,
                'open': round(float(row['open']), 2),
                'high': round(float(row['high']), 2),
                'low': round(float(row['low']), 2),
                'close': round(float(row['close']), 2),
            })

            # Get volume from merged ETF data (now in row['etf_volume'])
            vol_value = int(row['etf_volume']) if not pd.isna(row['etf_volume']) else 0

            volume_data.append({
                'time': ts,
                'value': vol_value,
                'color': '#00ff88' if row['close'] >= row['open'] else '#ff4757'
            })

            if not pd.isna(row['ema9']):
                ema9_data.append({'time': ts, 'value': round(float(row['ema9']), 2)})
            if not pd.isna(row['ema21']):
                ema21_data.append({'time': ts, 'value': round(float(row['ema21']), 2)})
            if not pd.isna(row['bb_upper']):
                bb_upper_data.append({'time': ts, 'value': round(float(row['bb_upper']), 2)})
            if not pd.isna(row['bb_lower']):
                bb_lower_data.append({'time': ts, 'value': round(float(row['bb_lower']), 2)})
            if not pd.isna(row['bb_mid']):
                bb_mid_data.append({'time': ts, 'value': round(float(row['bb_mid']), 2)})
            if not pd.isna(row['supertrend']):
                st_color = '#00ff88' if row['supertrend_direction'] == 1 else '#ff4757'
                supertrend_data.append({
                    'time': ts,
                    'value': round(float(row['supertrend']), 2),
                    'color': st_color
                })

        # Get CPR levels for overlay
        service = get_trading_service()
        cpr = service.get_cpr_signal(instrument)

        return JsonResponse({
            'instrument': instrument,
            'interval': interval,
            'period': period,
            'candles': candles,
            'volume': volume_data,
            'indicators': {
                'ema9': ema9_data,
                'ema21': ema21_data,
                'bb_upper': bb_upper_data,
                'bb_lower': bb_lower_data,
                'bb_mid': bb_mid_data,
                'supertrend': supertrend_data,
            },
            'cpr_levels': cpr.get('levels', {}),
        })

    except Exception as e:
        logger.error(f"Chart data error: {e}")
        return JsonResponse({'error': str(e)}, status=500)
