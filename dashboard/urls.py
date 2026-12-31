"""
Dashboard URL Configuration
"""
from django.urls import path
from . import views

app_name = 'dashboard'

urlpatterns = [
    # Main views
    path('', views.dashboard, name='index'),
    path('pending/', views.pending_trades, name='pending_trades'),
    path('history/', views.trade_history, name='trade_history'),
    path('trade/<int:trade_id>/', views.trade_detail, name='trade_detail'),

    # API endpoints
    path('api/live-data/', views.api_live_data, name='api_live_data'),
    path('api/cpr-signal/', views.api_cpr_signal, name='api_cpr_signal'),
    path('api/technical-signal/', views.api_technical_signal, name='api_technical_signal'),
    path('api/news-signal/', views.api_news_signal, name='api_news_signal'),
    path('api/claude-signal/', views.api_claude_signal, name='api_claude_signal'),
    path('api/combined-signal/', views.api_combined_signal, name='api_combined_signal'),
    path('api/all-signals/', views.api_all_signals, name='api_all_signals'),
    path('api/chart-data/', views.api_chart_data, name='api_chart_data'),

    # Trade actions
    path('api/generate-trade/', views.api_generate_trade, name='api_generate_trade'),
    path('api/confirm-trade/<int:trade_id>/', views.api_confirm_trade, name='api_confirm_trade'),
    path('api/pending-trades/', views.api_pending_trades, name='api_pending_trades'),
]
