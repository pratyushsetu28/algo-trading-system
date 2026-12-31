"""
Zerodha Kite API Client Wrapper
Handles authentication, data fetching, and order management
"""
import time
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any
from loguru import logger
import pandas as pd

try:
    from kiteconnect import KiteConnect, KiteTicker
except ImportError:
    logger.warning("kiteconnect not installed. Install with: pip install kiteconnect")
    KiteConnect = None
    KiteTicker = None

import sys
sys.path.append('..')
from config.settings import kite_config


class KiteClient:
    """
    Wrapper for Zerodha Kite Connect API
    Handles authentication, market data, and order execution
    """

    def __init__(self, api_key: str = None, api_secret: str = None, access_token: str = None):
        self.api_key = api_key or kite_config.api_key
        self.api_secret = api_secret or kite_config.api_secret
        self.access_token = access_token or kite_config.access_token

        self.kite = None
        self.ticker = None
        self._instruments_cache = {}
        self._last_instruments_fetch = None

        if KiteConnect:
            self.kite = KiteConnect(api_key=self.api_key)
            if self.access_token:
                self.kite.set_access_token(self.access_token)
        else:
            logger.error("KiteConnect not available")

    def get_login_url(self) -> str:
        """Get the login URL for Kite Connect authentication"""
        if self.kite:
            return self.kite.login_url()
        return ""

    def generate_session(self, request_token: str) -> Dict:
        """
        Generate session after user login

        Args:
            request_token: Token received after user login redirect

        Returns:
            Session data with access_token
        """
        try:
            data = self.kite.generate_session(request_token, api_secret=self.api_secret)
            self.access_token = data["access_token"]
            self.kite.set_access_token(self.access_token)
            logger.info("Session generated successfully")
            return data
        except Exception as e:
            logger.error(f"Failed to generate session: {e}")
            raise

    def get_profile(self) -> Dict:
        """Get user profile information"""
        try:
            return self.kite.profile()
        except Exception as e:
            logger.error(f"Failed to get profile: {e}")
            return {}

    def get_margins(self) -> Dict:
        """Get account margins"""
        try:
            return self.kite.margins()
        except Exception as e:
            logger.error(f"Failed to get margins: {e}")
            return {}

    def get_available_cash(self) -> float:
        """Get available cash for trading"""
        try:
            margins = self.get_margins()
            if margins and "equity" in margins:
                return margins["equity"].get("available", {}).get("cash", 0)
            return 0
        except Exception as e:
            logger.error(f"Failed to get available cash: {e}")
            return 0

    # ============= Instrument Methods =============

    def get_instruments(self, exchange: str = "NSE") -> pd.DataFrame:
        """
        Get all instruments for an exchange

        Args:
            exchange: NSE, BSE, NFO, etc.

        Returns:
            DataFrame with instrument details
        """
        cache_key = exchange
        now = datetime.now()

        # Cache instruments for 24 hours
        if (cache_key in self._instruments_cache and
            self._last_instruments_fetch and
            (now - self._last_instruments_fetch).seconds < 86400):
            return self._instruments_cache[cache_key]

        try:
            instruments = self.kite.instruments(exchange)
            df = pd.DataFrame(instruments)
            self._instruments_cache[cache_key] = df
            self._last_instruments_fetch = now
            logger.info(f"Fetched {len(df)} instruments from {exchange}")
            return df
        except Exception as e:
            logger.error(f"Failed to get instruments: {e}")
            return pd.DataFrame()

    def get_instrument_token(self, symbol: str, exchange: str = "NSE") -> Optional[int]:
        """
        Get instrument token for a symbol

        Args:
            symbol: Trading symbol (e.g., RELIANCE)
            exchange: Exchange (NSE, BSE)

        Returns:
            Instrument token or None
        """
        try:
            instruments = self.get_instruments(exchange)
            if instruments.empty:
                return None

            match = instruments[instruments["tradingsymbol"] == symbol]
            if not match.empty:
                return int(match.iloc[0]["instrument_token"])
            return None
        except Exception as e:
            logger.error(f"Failed to get instrument token for {symbol}: {e}")
            return None

    # ============= Market Data Methods =============

    def get_quote(self, symbols: List[str], exchange: str = "NSE") -> Dict:
        """
        Get live quotes for symbols

        Args:
            symbols: List of trading symbols
            exchange: Exchange

        Returns:
            Quote data dictionary
        """
        try:
            instrument_list = [f"{exchange}:{s}" for s in symbols]
            return self.kite.quote(instrument_list)
        except Exception as e:
            logger.error(f"Failed to get quotes: {e}")
            return {}

    def get_ltp(self, symbols: List[str], exchange: str = "NSE") -> Dict[str, float]:
        """
        Get Last Traded Price for symbols

        Args:
            symbols: List of trading symbols
            exchange: Exchange

        Returns:
            Dict mapping symbol to LTP
        """
        try:
            instrument_list = [f"{exchange}:{s}" for s in symbols]
            data = self.kite.ltp(instrument_list)
            return {
                s: data.get(f"{exchange}:{s}", {}).get("last_price", 0)
                for s in symbols
            }
        except Exception as e:
            logger.error(f"Failed to get LTP: {e}")
            return {}

    def get_ohlc(self, symbols: List[str], exchange: str = "NSE") -> Dict:
        """
        Get OHLC data for symbols

        Args:
            symbols: List of trading symbols
            exchange: Exchange

        Returns:
            OHLC data dictionary
        """
        try:
            instrument_list = [f"{exchange}:{s}" for s in symbols]
            return self.kite.ohlc(instrument_list)
        except Exception as e:
            logger.error(f"Failed to get OHLC: {e}")
            return {}

    def get_historical_data(
        self,
        symbol: str,
        interval: str = "day",
        from_date: datetime = None,
        to_date: datetime = None,
        exchange: str = "NSE",
        continuous: bool = False,
        oi: bool = False
    ) -> pd.DataFrame:
        """
        Get historical OHLCV data

        Args:
            symbol: Trading symbol
            interval: minute, 3minute, 5minute, 10minute, 15minute, 30minute, 60minute, day
            from_date: Start date
            to_date: End date
            exchange: Exchange
            continuous: For F&O continuous data
            oi: Include Open Interest

        Returns:
            DataFrame with OHLCV data
        """
        try:
            instrument_token = self.get_instrument_token(symbol, exchange)
            if not instrument_token:
                logger.error(f"Instrument token not found for {symbol}")
                return pd.DataFrame()

            if not from_date:
                from_date = datetime.now() - timedelta(days=365)
            if not to_date:
                to_date = datetime.now()

            data = self.kite.historical_data(
                instrument_token,
                from_date,
                to_date,
                interval,
                continuous=continuous,
                oi=oi
            )

            df = pd.DataFrame(data)
            if not df.empty:
                df['date'] = pd.to_datetime(df['date'])
                df.set_index('date', inplace=True)
                df.columns = [c.lower() for c in df.columns]

            logger.info(f"Fetched {len(df)} candles for {symbol}")
            return df

        except Exception as e:
            logger.error(f"Failed to get historical data for {symbol}: {e}")
            return pd.DataFrame()

    def get_previous_day_ohlc(self, symbol: str, exchange: str = "NSE") -> Dict:
        """
        Get previous day's OHLC for CPR calculation

        Args:
            symbol: Trading symbol
            exchange: Exchange

        Returns:
            Dict with high, low, close, open
        """
        try:
            ohlc_data = self.get_ohlc([symbol], exchange)
            key = f"{exchange}:{symbol}"
            if key in ohlc_data:
                ohlc = ohlc_data[key].get("ohlc", {})
                return {
                    "open": ohlc.get("open", 0),
                    "high": ohlc.get("high", 0),
                    "low": ohlc.get("low", 0),
                    "close": ohlc.get("close", 0)
                }
            return {}
        except Exception as e:
            logger.error(f"Failed to get previous day OHLC for {symbol}: {e}")
            return {}

    # ============= Order Management Methods =============

    def place_order(
        self,
        symbol: str,
        transaction_type: str,  # BUY or SELL
        quantity: int,
        order_type: str = "MARKET",  # MARKET, LIMIT, SL, SL-M
        price: float = None,
        trigger_price: float = None,
        product: str = "MIS",  # MIS (intraday), CNC (delivery), NRML (F&O)
        exchange: str = "NSE",
        validity: str = "DAY",
        tag: str = "algo_trade"
    ) -> Optional[str]:
        """
        Place an order

        Args:
            symbol: Trading symbol
            transaction_type: BUY or SELL
            quantity: Number of shares
            order_type: MARKET, LIMIT, SL, SL-M
            price: Limit price (for LIMIT orders)
            trigger_price: Trigger price (for SL orders)
            product: MIS, CNC, or NRML
            exchange: Exchange
            validity: DAY or IOC
            tag: Order tag for identification

        Returns:
            Order ID or None
        """
        try:
            order_params = {
                "tradingsymbol": symbol,
                "exchange": exchange,
                "transaction_type": transaction_type,
                "quantity": quantity,
                "order_type": order_type,
                "product": product,
                "validity": validity,
                "tag": tag
            }

            if price and order_type in ["LIMIT", "SL"]:
                order_params["price"] = price

            if trigger_price and order_type in ["SL", "SL-M"]:
                order_params["trigger_price"] = trigger_price

            order_id = self.kite.place_order(variety="regular", **order_params)
            logger.info(f"Order placed: {order_id} | {transaction_type} {quantity} {symbol}")
            return order_id

        except Exception as e:
            logger.error(f"Failed to place order: {e}")
            return None

    def place_bracket_order(
        self,
        symbol: str,
        transaction_type: str,
        quantity: int,
        price: float,
        stoploss: float,
        target: float,
        trailing_stoploss: float = None,
        exchange: str = "NSE"
    ) -> Optional[str]:
        """
        Place a bracket order with stop-loss and target

        Args:
            symbol: Trading symbol
            transaction_type: BUY or SELL
            quantity: Number of shares
            price: Entry price
            stoploss: Stop-loss points (absolute)
            target: Target points (absolute)
            trailing_stoploss: Trailing stop-loss points
            exchange: Exchange

        Returns:
            Order ID or None
        """
        try:
            order_params = {
                "tradingsymbol": symbol,
                "exchange": exchange,
                "transaction_type": transaction_type,
                "quantity": quantity,
                "order_type": "LIMIT",
                "product": "MIS",
                "price": price,
                "stoploss": stoploss,
                "squareoff": target,
                "validity": "DAY"
            }

            if trailing_stoploss:
                order_params["trailing_stoploss"] = trailing_stoploss

            order_id = self.kite.place_order(variety="bo", **order_params)
            logger.info(f"Bracket order placed: {order_id}")
            return order_id

        except Exception as e:
            logger.error(f"Failed to place bracket order: {e}")
            return None

    def modify_order(
        self,
        order_id: str,
        quantity: int = None,
        price: float = None,
        trigger_price: float = None,
        order_type: str = None
    ) -> Optional[str]:
        """Modify an existing order"""
        try:
            params = {"order_id": order_id}
            if quantity:
                params["quantity"] = quantity
            if price:
                params["price"] = price
            if trigger_price:
                params["trigger_price"] = trigger_price
            if order_type:
                params["order_type"] = order_type

            return self.kite.modify_order(variety="regular", **params)
        except Exception as e:
            logger.error(f"Failed to modify order {order_id}: {e}")
            return None

    def cancel_order(self, order_id: str, variety: str = "regular") -> bool:
        """Cancel an order"""
        try:
            self.kite.cancel_order(variety=variety, order_id=order_id)
            logger.info(f"Order cancelled: {order_id}")
            return True
        except Exception as e:
            logger.error(f"Failed to cancel order {order_id}: {e}")
            return False

    def get_orders(self) -> List[Dict]:
        """Get all orders for the day"""
        try:
            return self.kite.orders()
        except Exception as e:
            logger.error(f"Failed to get orders: {e}")
            return []

    def get_order_history(self, order_id: str) -> List[Dict]:
        """Get order history/trail"""
        try:
            return self.kite.order_history(order_id)
        except Exception as e:
            logger.error(f"Failed to get order history: {e}")
            return []

    def get_positions(self) -> Dict:
        """Get current positions"""
        try:
            return self.kite.positions()
        except Exception as e:
            logger.error(f"Failed to get positions: {e}")
            return {}

    def get_holdings(self) -> List[Dict]:
        """Get holdings (CNC positions)"""
        try:
            return self.kite.holdings()
        except Exception as e:
            logger.error(f"Failed to get holdings: {e}")
            return []

    # ============= Utility Methods =============

    def is_market_open(self) -> bool:
        """Check if market is currently open"""
        now = datetime.now()

        # Check if it's a weekday
        if now.weekday() >= 5:  # Saturday = 5, Sunday = 6
            return False

        # Market hours: 9:15 AM to 3:30 PM IST
        market_open = now.replace(hour=9, minute=15, second=0, microsecond=0)
        market_close = now.replace(hour=15, minute=30, second=0, microsecond=0)

        return market_open <= now <= market_close

    def get_trading_day_status(self) -> str:
        """Get current trading day status"""
        now = datetime.now()

        if now.weekday() >= 5:
            return "WEEKEND"

        market_open = now.replace(hour=9, minute=15, second=0)
        pre_open = now.replace(hour=9, minute=0, second=0)
        market_close = now.replace(hour=15, minute=30, second=0)

        if now < pre_open:
            return "PRE_MARKET"
        elif pre_open <= now < market_open:
            return "PRE_OPEN"
        elif market_open <= now <= market_close:
            return "MARKET_OPEN"
        else:
            return "MARKET_CLOSED"


# Singleton instance
_kite_client = None

def get_kite_client() -> KiteClient:
    """Get or create KiteClient singleton"""
    global _kite_client
    if _kite_client is None:
        _kite_client = KiteClient()
    return _kite_client
