"""
Trading Dashboard Models
========================
Models for trades, signals, and confirmations
"""
from django.db import models
from django.utils import timezone
import json


class TradeSignal(models.Model):
    """
    Stores trading signals from all sources
    """
    SIGNAL_CHOICES = [
        ('STRONG_BUY', 'Strong Buy'),
        ('BUY', 'Buy'),
        ('HOLD', 'Hold'),
        ('SELL', 'Sell'),
        ('STRONG_SELL', 'Strong Sell'),
    ]

    SOURCE_CHOICES = [
        ('CPR', 'CPR Strategy'),
        ('TECHNICAL', 'Technical Indicators'),
        ('NEWS', 'News Sentiment'),
        ('CLAUDE', 'Claude AI'),
        ('COMBINED', 'Combined Signal'),
    ]

    INSTRUMENT_CHOICES = [
        ('NIFTY', 'NIFTY 50'),
        ('BANKNIFTY', 'Bank NIFTY'),
    ]

    instrument = models.CharField(max_length=20, choices=INSTRUMENT_CHOICES)
    source = models.CharField(max_length=20, choices=SOURCE_CHOICES)
    signal = models.CharField(max_length=20, choices=SIGNAL_CHOICES)
    confidence = models.FloatField(default=0.5)
    details = models.JSONField(default=dict)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ['-created_at']

    def __str__(self):
        return f"{self.instrument} - {self.source}: {self.signal} ({self.confidence:.0%})"


class PendingTrade(models.Model):
    """
    Trades awaiting user confirmation
    """
    STATUS_CHOICES = [
        ('PENDING', 'Pending Confirmation'),
        ('APPROVED', 'Approved'),
        ('REJECTED', 'Rejected'),
        ('EXECUTED', 'Executed'),
        ('EXPIRED', 'Expired'),
    ]

    TRADE_TYPE_CHOICES = [
        ('LONG', 'Long/Buy'),
        ('SHORT', 'Short/Sell'),
    ]

    INSTRUMENT_TYPE_CHOICES = [
        ('FUTURES', 'Futures'),
        ('CE', 'Call Option'),
        ('PE', 'Put Option'),
    ]

    instrument = models.CharField(max_length=20)
    instrument_type = models.CharField(max_length=20, choices=INSTRUMENT_TYPE_CHOICES)
    trade_type = models.CharField(max_length=20, choices=TRADE_TYPE_CHOICES)
    strike_price = models.FloatField(null=True, blank=True)
    entry_price = models.FloatField()
    stop_loss = models.FloatField()
    target1 = models.FloatField()
    target2 = models.FloatField(null=True, blank=True)
    quantity = models.IntegerField()
    risk_reward_ratio = models.FloatField()

    # Signals data
    cpr_signal = models.CharField(max_length=20, blank=True)
    cpr_details = models.JSONField(default=dict)
    technical_signal = models.CharField(max_length=20, blank=True)
    technical_score = models.FloatField(default=0)
    technical_details = models.JSONField(default=dict)
    news_signal = models.CharField(max_length=20, blank=True)
    news_sentiment = models.FloatField(default=0)
    news_details = models.JSONField(default=dict)
    claude_signal = models.CharField(max_length=20, blank=True)
    claude_confidence = models.FloatField(default=0)
    claude_reasoning = models.TextField(blank=True)

    # Status
    status = models.CharField(max_length=20, choices=STATUS_CHOICES, default='PENDING')
    created_at = models.DateTimeField(auto_now_add=True)
    confirmed_at = models.DateTimeField(null=True, blank=True)
    user_notes = models.TextField(blank=True)

    class Meta:
        ordering = ['-created_at']

    def __str__(self):
        return f"{self.instrument} {self.trade_type} - {self.status}"

    def get_all_signals_summary(self):
        """Get a summary of all signals for display"""
        return {
            'cpr': {'signal': self.cpr_signal, 'details': self.cpr_details},
            'technical': {'signal': self.technical_signal, 'score': self.technical_score, 'details': self.technical_details},
            'news': {'signal': self.news_signal, 'sentiment': self.news_sentiment, 'details': self.news_details},
            'claude': {'signal': self.claude_signal, 'confidence': self.claude_confidence, 'reasoning': self.claude_reasoning},
        }


class ExecutedTrade(models.Model):
    """
    Completed trades (executed from pending)
    """
    STATUS_CHOICES = [
        ('OPEN', 'Open'),
        ('CLOSED_PROFIT', 'Closed - Profit'),
        ('CLOSED_LOSS', 'Closed - Loss'),
        ('CLOSED_SQUARE_OFF', 'Closed - Square Off'),
    ]

    pending_trade = models.ForeignKey(PendingTrade, on_delete=models.SET_NULL, null=True)
    instrument = models.CharField(max_length=20)
    instrument_type = models.CharField(max_length=20)
    trade_type = models.CharField(max_length=20)
    strike_price = models.FloatField(null=True, blank=True)

    entry_price = models.FloatField()
    entry_time = models.DateTimeField()
    exit_price = models.FloatField(null=True, blank=True)
    exit_time = models.DateTimeField(null=True, blank=True)

    stop_loss = models.FloatField()
    target = models.FloatField()
    quantity = models.IntegerField()

    pnl = models.FloatField(default=0)
    pnl_points = models.FloatField(default=0)
    status = models.CharField(max_length=30, choices=STATUS_CHOICES, default='OPEN')
    exit_reason = models.CharField(max_length=100, blank=True)

    # Order IDs from broker
    entry_order_id = models.CharField(max_length=50, blank=True)
    exit_order_id = models.CharField(max_length=50, blank=True)

    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ['-entry_time']

    def __str__(self):
        return f"{self.instrument} {self.trade_type} - P&L: {self.pnl:,.2f}"


class DailyStats(models.Model):
    """
    Daily trading statistics
    """
    date = models.DateField(unique=True)
    winning_trades = models.IntegerField(default=0)
    losing_trades = models.IntegerField(default=0)
    total_trades = models.IntegerField(default=0)
    daily_pnl = models.FloatField(default=0)
    trading_stopped = models.BooleanField(default=False)
    stopped_reason = models.CharField(max_length=200, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        verbose_name_plural = "Daily stats"
        ordering = ['-date']

    def __str__(self):
        return f"{self.date}: {self.total_trades} trades, P&L: {self.daily_pnl:,.2f}"

    def can_trade(self):
        """Check if more trades allowed today"""
        if self.losing_trades >= 1:
            return False, "Max losing trades (1) reached"
        if self.winning_trades >= 2:
            return False, "Max winning trades (2) reached"
        if self.total_trades >= 3:
            return False, "Max total trades (3) reached"
        return True, ""


class MarketData(models.Model):
    """
    Store live market data snapshots
    """
    instrument = models.CharField(max_length=20)
    timestamp = models.DateTimeField()
    open_price = models.FloatField()
    high = models.FloatField()
    low = models.FloatField()
    close = models.FloatField()
    volume = models.BigIntegerField(default=0)

    # CPR levels for the day
    pivot = models.FloatField(null=True)
    tc = models.FloatField(null=True)
    bc = models.FloatField(null=True)
    r1 = models.FloatField(null=True)
    r2 = models.FloatField(null=True)
    s1 = models.FloatField(null=True)
    s2 = models.FloatField(null=True)

    class Meta:
        ordering = ['-timestamp']

    def __str__(self):
        return f"{self.instrument} @ {self.timestamp}: {self.close}"
