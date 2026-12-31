"""
Order Execution Service
========================
Handles real order placement via Zerodha Kite Connect
Supports bracket orders with auto SL/Target management
"""
from datetime import datetime, time
from typing import Dict, Optional, Tuple
from loguru import logger
import threading
import time as time_module

from kite_api.client import get_kite_client, KiteClient
from config.settings import kite_config


class OrderExecutor:
    """
    Executes trades via Zerodha Kite Connect
    - Places bracket orders (entry + SL + target)
    - Monitors position status
    - Auto square-off at EOD
    """

    # Futures lot sizes
    LOT_SIZES = {
        'NIFTY': 25,      # NIFTY futures lot size
        'BANKNIFTY': 15,  # BankNIFTY futures lot size
    }

    # Trading symbols for current month futures
    FUTURES_SYMBOLS = {
        'NIFTY': 'NIFTY',      # Will be resolved to current month
        'BANKNIFTY': 'BANKNIFTY',
    }

    def __init__(self, paper_trade: bool = True):
        """
        Initialize order executor

        Args:
            paper_trade: If True, simulates orders without real execution
        """
        self.paper_trade = paper_trade
        self.kite: KiteClient = get_kite_client()
        self._active_orders = {}  # order_id -> order details
        self._positions = {}      # symbol -> position details
        self._monitor_thread = None
        self._stop_monitor = threading.Event()

    def get_futures_symbol(self, instrument: str) -> str:
        """
        Get current month futures trading symbol

        Args:
            instrument: NIFTY or BANKNIFTY

        Returns:
            Trading symbol like NIFTY24NOVFUT
        """
        now = datetime.now()
        month_map = {
            1: 'JAN', 2: 'FEB', 3: 'MAR', 4: 'APR',
            5: 'MAY', 6: 'JUN', 7: 'JUL', 8: 'AUG',
            9: 'SEP', 10: 'OCT', 11: 'NOV', 12: 'DEC'
        }

        # Check if we're past expiry (last Thursday), use next month
        # For simplicity, using current month
        year = str(now.year)[2:]  # Last 2 digits
        month = month_map[now.month]

        return f"{instrument}{year}{month}FUT"

    def get_lot_size(self, instrument: str) -> int:
        """Get lot size for instrument"""
        return self.LOT_SIZES.get(instrument, 25)

    def calculate_quantity(self, instrument: str, num_lots: int = 1) -> int:
        """Calculate quantity based on lots"""
        return self.get_lot_size(instrument) * num_lots

    def place_bracket_order(
        self,
        instrument: str,
        trade_type: str,  # LONG or SHORT
        entry_price: float,
        stop_loss: float,
        target: float,
        num_lots: int = 1,
        tag: str = "algo_trade"
    ) -> Dict:
        """
        Place a bracket order for futures

        Args:
            instrument: NIFTY or BANKNIFTY
            trade_type: LONG (buy) or SHORT (sell)
            entry_price: Entry price (limit order)
            stop_loss: Stop loss price
            target: Target price
            num_lots: Number of lots to trade
            tag: Order tag for identification

        Returns:
            Order result dict with order_id, status, etc.
        """
        symbol = self.get_futures_symbol(instrument)
        quantity = self.calculate_quantity(instrument, num_lots)

        # Determine transaction type
        transaction_type = "BUY" if trade_type == "LONG" else "SELL"

        # Calculate SL and target points (absolute difference)
        if trade_type == "LONG":
            sl_points = abs(entry_price - stop_loss)
            target_points = abs(target - entry_price)
        else:
            sl_points = abs(stop_loss - entry_price)
            target_points = abs(entry_price - target)

        logger.info(f"Placing bracket order: {transaction_type} {quantity} {symbol} @ {entry_price}")
        logger.info(f"SL: {stop_loss} ({sl_points} pts), Target: {target} ({target_points} pts)")

        if self.paper_trade:
            # Simulate order for paper trading
            order_id = f"PAPER_{datetime.now().strftime('%Y%m%d%H%M%S')}"
            result = {
                'status': 'success',
                'order_id': order_id,
                'symbol': symbol,
                'transaction_type': transaction_type,
                'quantity': quantity,
                'entry_price': entry_price,
                'stop_loss': stop_loss,
                'target': target,
                'sl_points': sl_points,
                'target_points': target_points,
                'paper_trade': True,
                'message': 'Paper trade order placed'
            }

            # Track the order
            self._active_orders[order_id] = {
                'symbol': symbol,
                'instrument': instrument,
                'trade_type': trade_type,
                'transaction_type': transaction_type,
                'quantity': quantity,
                'entry_price': entry_price,
                'stop_loss': stop_loss,
                'target': target,
                'status': 'OPEN',
                'created_at': datetime.now()
            }

            logger.info(f"Paper trade order placed: {order_id}")
            return result

        # Real order execution
        try:
            order_id = self.kite.kite.place_order(
                variety="bo",  # Bracket order
                exchange="NFO",
                tradingsymbol=symbol,
                transaction_type=transaction_type,
                quantity=quantity,
                order_type="LIMIT",
                price=entry_price,
                product="MIS",  # Intraday
                stoploss=sl_points,
                squareoff=target_points,
                validity="DAY",
                tag=tag
            )

            result = {
                'status': 'success',
                'order_id': order_id,
                'symbol': symbol,
                'transaction_type': transaction_type,
                'quantity': quantity,
                'entry_price': entry_price,
                'stop_loss': stop_loss,
                'target': target,
                'sl_points': sl_points,
                'target_points': target_points,
                'paper_trade': False,
                'message': f'Bracket order placed: {order_id}'
            }

            # Track the order
            self._active_orders[order_id] = {
                'symbol': symbol,
                'instrument': instrument,
                'trade_type': trade_type,
                'transaction_type': transaction_type,
                'quantity': quantity,
                'entry_price': entry_price,
                'stop_loss': stop_loss,
                'target': target,
                'status': 'OPEN',
                'created_at': datetime.now()
            }

            logger.info(f"Real bracket order placed: {order_id}")
            return result

        except Exception as e:
            logger.error(f"Failed to place bracket order: {e}")
            return {
                'status': 'error',
                'error': str(e),
                'message': f'Order failed: {e}'
            }

    def place_market_order(
        self,
        instrument: str,
        trade_type: str,
        num_lots: int = 1,
        tag: str = "algo_trade"
    ) -> Dict:
        """
        Place a market order (for immediate execution)

        Args:
            instrument: NIFTY or BANKNIFTY
            trade_type: LONG (buy) or SHORT (sell)
            num_lots: Number of lots
            tag: Order tag

        Returns:
            Order result dict
        """
        symbol = self.get_futures_symbol(instrument)
        quantity = self.calculate_quantity(instrument, num_lots)
        transaction_type = "BUY" if trade_type == "LONG" else "SELL"

        if self.paper_trade:
            order_id = f"PAPER_MKT_{datetime.now().strftime('%Y%m%d%H%M%S')}"
            return {
                'status': 'success',
                'order_id': order_id,
                'symbol': symbol,
                'transaction_type': transaction_type,
                'quantity': quantity,
                'paper_trade': True,
                'message': 'Paper market order placed'
            }

        try:
            order_id = self.kite.place_order(
                symbol=symbol,
                transaction_type=transaction_type,
                quantity=quantity,
                order_type="MARKET",
                product="MIS",
                exchange="NFO",
                tag=tag
            )

            return {
                'status': 'success',
                'order_id': order_id,
                'symbol': symbol,
                'transaction_type': transaction_type,
                'quantity': quantity,
                'paper_trade': False,
                'message': f'Market order placed: {order_id}'
            }

        except Exception as e:
            logger.error(f"Failed to place market order: {e}")
            return {
                'status': 'error',
                'error': str(e),
                'message': f'Order failed: {e}'
            }

    def get_order_status(self, order_id: str) -> Dict:
        """Get status of an order"""
        if self.paper_trade:
            if order_id in self._active_orders:
                return {
                    'status': 'success',
                    'order': self._active_orders[order_id]
                }
            return {'status': 'error', 'error': 'Order not found'}

        try:
            orders = self.kite.get_orders()
            for order in orders:
                if order['order_id'] == order_id:
                    return {'status': 'success', 'order': order}
            return {'status': 'error', 'error': 'Order not found'}
        except Exception as e:
            return {'status': 'error', 'error': str(e)}

    def get_positions(self) -> Dict:
        """Get current positions"""
        if self.paper_trade:
            return {
                'status': 'success',
                'positions': self._positions,
                'active_orders': self._active_orders
            }

        try:
            positions = self.kite.get_positions()
            return {'status': 'success', 'positions': positions}
        except Exception as e:
            return {'status': 'error', 'error': str(e)}

    def cancel_order(self, order_id: str) -> Dict:
        """Cancel an order"""
        if self.paper_trade:
            if order_id in self._active_orders:
                self._active_orders[order_id]['status'] = 'CANCELLED'
                return {'status': 'success', 'message': 'Order cancelled'}
            return {'status': 'error', 'error': 'Order not found'}

        try:
            self.kite.cancel_order(order_id, variety="bo")
            return {'status': 'success', 'message': 'Order cancelled'}
        except Exception as e:
            return {'status': 'error', 'error': str(e)}

    def exit_position(self, order_id: str) -> Dict:
        """
        Exit a position immediately (market order)
        Used for manual exit or EOD square-off
        """
        if order_id not in self._active_orders:
            return {'status': 'error', 'error': 'Order not found'}

        order = self._active_orders[order_id]

        # Reverse the position
        exit_type = "SELL" if order['transaction_type'] == "BUY" else "BUY"

        if self.paper_trade:
            self._active_orders[order_id]['status'] = 'CLOSED'
            self._active_orders[order_id]['exit_time'] = datetime.now()
            return {
                'status': 'success',
                'message': 'Position exited (paper)',
                'exit_type': exit_type
            }

        try:
            # Exit bracket order
            exit_order_id = self.kite.kite.place_order(
                variety="bo",
                exchange="NFO",
                tradingsymbol=order['symbol'],
                transaction_type=exit_type,
                quantity=order['quantity'],
                order_type="MARKET",
                product="MIS",
                parent_order_id=order_id
            )

            self._active_orders[order_id]['status'] = 'CLOSED'
            return {
                'status': 'success',
                'message': f'Position exited: {exit_order_id}',
                'exit_order_id': exit_order_id
            }

        except Exception as e:
            logger.error(f"Failed to exit position: {e}")
            return {'status': 'error', 'error': str(e)}

    def square_off_all(self) -> Dict:
        """Square off all open positions"""
        results = []

        for order_id, order in self._active_orders.items():
            if order['status'] == 'OPEN':
                result = self.exit_position(order_id)
                results.append({
                    'order_id': order_id,
                    'result': result
                })

        return {
            'status': 'success',
            'message': f'Squared off {len(results)} positions',
            'results': results
        }

    def start_position_monitor(self, callback=None):
        """
        Start background thread to monitor positions
        - Checks for SL/Target hits
        - Auto square-off at 3:15 PM

        Args:
            callback: Function to call when position status changes
        """
        if self._monitor_thread and self._monitor_thread.is_alive():
            logger.warning("Position monitor already running")
            return

        self._stop_monitor.clear()
        self._monitor_thread = threading.Thread(
            target=self._monitor_positions,
            args=(callback,),
            daemon=True
        )
        self._monitor_thread.start()
        logger.info("Position monitor started")

    def stop_position_monitor(self):
        """Stop the position monitor"""
        self._stop_monitor.set()
        if self._monitor_thread:
            self._monitor_thread.join(timeout=5)
        logger.info("Position monitor stopped")

    def _monitor_positions(self, callback=None):
        """Background position monitoring loop"""
        EOD_SQUAREOFF_TIME = time(15, 15)  # 3:15 PM

        while not self._stop_monitor.is_set():
            try:
                now = datetime.now()
                current_time = now.time()

                # Check for EOD square-off
                if current_time >= EOD_SQUAREOFF_TIME:
                    logger.info("EOD square-off time reached")
                    result = self.square_off_all()
                    if callback:
                        callback('EOD_SQUAREOFF', result)
                    break  # Stop monitoring after EOD

                # Check position status (for real trading)
                if not self.paper_trade:
                    positions = self.kite.get_positions()
                    if positions:
                        day_positions = positions.get('day', [])
                        for pos in day_positions:
                            # Check for closed positions (SL/Target hit)
                            if pos.get('quantity', 0) == 0:
                                symbol = pos.get('tradingsymbol')
                                pnl = pos.get('pnl', 0)

                                # Find matching order
                                for oid, order in self._active_orders.items():
                                    if order['symbol'] == symbol and order['status'] == 'OPEN':
                                        order['status'] = 'CLOSED'
                                        order['pnl'] = pnl
                                        order['exit_time'] = now

                                        exit_reason = 'TARGET' if pnl > 0 else 'STOPLOSS'
                                        logger.info(f"Position closed: {symbol} - {exit_reason} - P&L: {pnl}")

                                        if callback:
                                            callback(exit_reason, {
                                                'order_id': oid,
                                                'symbol': symbol,
                                                'pnl': pnl
                                            })

                # Sleep for 5 seconds before next check
                time_module.sleep(5)

            except Exception as e:
                logger.error(f"Position monitor error: {e}")
                time_module.sleep(10)

    def is_market_open(self) -> bool:
        """Check if market is currently open"""
        return self.kite.is_market_open()

    def get_trading_status(self) -> str:
        """Get current trading day status"""
        return self.kite.get_trading_day_status()


# Singleton instance
_order_executor = None

def get_order_executor(paper_trade: bool = True) -> OrderExecutor:
    """Get or create OrderExecutor singleton"""
    global _order_executor
    if _order_executor is None:
        _order_executor = OrderExecutor(paper_trade=paper_trade)
    return _order_executor
