"""
News Fetching and Sentiment Analysis Module
Fetches news from Indian financial sources and analyzes sentiment

Uses FinBERT model for accurate financial sentiment analysis instead of keyword matching.
FinBERT: https://huggingface.co/ProsusAI/finbert
"""
import re
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from enum import Enum
import asyncio
import aiohttp
from loguru import logger

import feedparser
from bs4 import BeautifulSoup

# Try to import FinBERT (transformers), fallback to TextBlob
try:
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    import torch
    FINBERT_AVAILABLE = True
    logger.info("FinBERT model available - using AI-based sentiment analysis")
except ImportError:
    from textblob import TextBlob
    FINBERT_AVAILABLE = False
    logger.warning("FinBERT not available, falling back to TextBlob")

import sys
sys.path.append('..')
from config.settings import news_config


class SentimentLevel(Enum):
    """Sentiment classification levels"""
    VERY_BULLISH = 2
    BULLISH = 1
    NEUTRAL = 0
    BEARISH = -1
    VERY_BEARISH = -2


@dataclass
class NewsArticle:
    """Container for a news article"""
    title: str
    source: str
    url: str
    published: datetime
    summary: str = ""
    sentiment_score: float = 0.0
    sentiment_level: SentimentLevel = SentimentLevel.NEUTRAL
    relevance_score: float = 0.0
    mentioned_stocks: List[str] = None

    def to_dict(self) -> Dict:
        return {
            "title": self.title,
            "source": self.source,
            "url": self.url,
            "published": self.published.isoformat() if self.published else None,
            "summary": self.summary[:500] if self.summary else "",
            "sentiment_score": self.sentiment_score,
            "sentiment_level": self.sentiment_level.name,
            "relevance_score": self.relevance_score,
            "mentioned_stocks": self.mentioned_stocks or []
        }


@dataclass
class SentimentAnalysis:
    """Container for overall sentiment analysis"""
    overall_sentiment: SentimentLevel
    sentiment_score: float
    news_count: int
    bullish_count: int
    bearish_count: int
    neutral_count: int
    top_positive_news: List[NewsArticle]
    top_negative_news: List[NewsArticle]
    neutral_news: List[NewsArticle]  # Added to store all neutral news
    market_mood: str
    confidence: float

    def to_dict(self) -> Dict:
        return {
            "overall_sentiment": self.overall_sentiment.name,
            "sentiment_score": self.sentiment_score,
            "news_count": self.news_count,
            "bullish_count": self.bullish_count,
            "bearish_count": self.bearish_count,
            "neutral_count": self.neutral_count,
            "top_positive_news": [n.to_dict() for n in self.top_positive_news[:3]],
            "top_negative_news": [n.to_dict() for n in self.top_negative_news[:3]],
            "neutral_news": [n.to_dict() for n in self.neutral_news[:3]],  # Added
            "market_mood": self.market_mood,
            "confidence": self.confidence
        }


class NewsFetcher:
    """
    Fetches news from multiple Indian financial news sources
    """

    # Indian financial news RSS feeds ONLY
    # Last updated: 2025-11-23
    # Removed broken feeds: zeebiz (DNS), et_nifty_sensex (empty), moneycontrol_indices (503),
    #                       business_standard (403), financial_express (empty)
    RSS_FEEDS = {
        # === INDIAN MARKET NEWS (9 Working feeds) ===
        "economic_times_markets": "https://economictimes.indiatimes.com/markets/rssfeeds/1977021501.cms",
        "economic_times_stocks": "https://economictimes.indiatimes.com/markets/stocks/rssfeeds/2146842.cms",
        "economic_times_tech": "https://economictimes.indiatimes.com/tech/rssfeeds/13357270.cms",
        "moneycontrol": "https://www.moneycontrol.com/rss/MCtopnews.xml",
        "moneycontrol_markets": "https://www.moneycontrol.com/rss/marketreports.xml",
        "moneycontrol_business": "https://www.moneycontrol.com/rss/business.xml",
        "livemint_markets": "https://www.livemint.com/rss/markets",
        "livemint_money": "https://www.livemint.com/rss/money",
        "ndtv_profit": "https://feeds.feedburner.com/ndtvprofit-latest",
    }

    # Keywords to identify Indian market relevance
    INDIAN_MARKET_KEYWORDS = [
        # Index names
        "nifty", "sensex", "bank nifty", "banknifty", "nifty 50", "nifty50",
        "bse", "nse", "dalal street",
        # Indian market terms
        "indian market", "india stock", "indian stock", "indian equit",
        "indian share", "domestic market", "indian indices", "india indices",
        # Regulatory bodies
        "rbi", "sebi", "reserve bank of india",
        # Investor types
        "fii", "dii", "fpi", "foreign portfolio",
        # Indian companies (top 20)
        "reliance", "tcs", "infosys", "hdfc", "icici", "sbi", "bharti",
        "hindustan unilever", "itc", "kotak", "axis bank", "maruti",
        "tata", "wipro", "hcl tech", "sun pharma", "bajaj", "asian paints",
        "larsen", "l&t", "ongc", "ntpc", "power grid", "adani",
        # Currency
        "rupee", "inr", "₹",
    ]

    # Stock symbols to company names mapping (for better detection)
    STOCK_ALIASES = {
        "RELIANCE": ["reliance", "ril", "reliance industries", "mukesh ambani"],
        "TCS": ["tcs", "tata consultancy", "tata tech"],
        "HDFCBANK": ["hdfc bank", "hdfc", "housing development"],
        "INFY": ["infosys", "infy", "narayana murthy"],
        "ICICIBANK": ["icici bank", "icici"],
        "HINDUNILVR": ["hindustan unilever", "hul", "unilever india"],
        "ITC": ["itc", "itc limited", "cigarettes"],
        "SBIN": ["sbi", "state bank", "state bank of india"],
        "BHARTIARTL": ["bharti airtel", "airtel", "sunil mittal"],
        "KOTAKBANK": ["kotak", "kotak bank", "kotak mahindra"],
        "TATAMOTORS": ["tata motors", "tata auto", "jlr", "jaguar"],
        "TATASTEEL": ["tata steel", "tisco"],
        "WIPRO": ["wipro", "azim premji"],
        "HCLTECH": ["hcl tech", "hcl technologies"],
        "AXISBANK": ["axis bank", "axis"],
        "MARUTI": ["maruti", "maruti suzuki", "msil"],
        "SUNPHARMA": ["sun pharma", "sun pharmaceutical"],
        "BAJFINANCE": ["bajaj finance", "bajaj finserv"],
        "TITAN": ["titan", "titan company", "tanishq"],
        "ADANIENT": ["adani enterprises", "adani", "gautam adani"],
        "ADANIPORTS": ["adani ports", "adani port"],
    }

    def __init__(self, config=None):
        self.config = config or news_config

    async def fetch_rss_feed(self, url: str, source_name: str) -> List[NewsArticle]:
        """
        Fetch and parse a single RSS feed

        Args:
            url: RSS feed URL
            source_name: Name of the source

        Returns:
            List of NewsArticle objects
        """
        articles = []

        try:
            async with aiohttp.ClientSession() as session:
                async with session.get(url, timeout=10) as response:
                    if response.status == 200:
                        content = await response.text()
                        feed = feedparser.parse(content)

                        for entry in feed.entries[:20]:  # Limit to 20 per source
                            try:
                                # Parse published date
                                published = None
                                if hasattr(entry, 'published_parsed') and entry.published_parsed:
                                    published = datetime(*entry.published_parsed[:6])
                                elif hasattr(entry, 'updated_parsed') and entry.updated_parsed:
                                    published = datetime(*entry.updated_parsed[:6])
                                else:
                                    published = datetime.now()

                                # Get summary
                                summary = ""
                                if hasattr(entry, 'summary'):
                                    summary = BeautifulSoup(entry.summary, 'html.parser').get_text()
                                elif hasattr(entry, 'description'):
                                    summary = BeautifulSoup(entry.description, 'html.parser').get_text()

                                article = NewsArticle(
                                    title=entry.title if hasattr(entry, 'title') else "",
                                    source=source_name,
                                    url=entry.link if hasattr(entry, 'link') else "",
                                    published=published,
                                    summary=summary[:1000]  # Limit summary length
                                )
                                articles.append(article)

                            except Exception as e:
                                logger.warning(f"Error parsing entry from {source_name}: {e}")
                                continue

        except asyncio.TimeoutError:
            logger.warning(f"Timeout fetching {source_name}")
        except Exception as e:
            logger.error(f"Error fetching {source_name}: {e}")

        return articles

    async def fetch_all_news(self) -> List[NewsArticle]:
        """
        Fetch news from all configured sources concurrently
        Filters to only include Indian market relevant news

        Returns:
            List of all news articles (Indian market only)
        """
        tasks = []
        for name, url in self.RSS_FEEDS.items():
            tasks.append(self.fetch_rss_feed(url, name))

        results = await asyncio.gather(*tasks, return_exceptions=True)

        all_articles = []
        for result in results:
            if isinstance(result, list):
                all_articles.extend(result)

        # Filter by freshness
        max_age = timedelta(hours=self.config.max_news_age_hours)
        cutoff_time = datetime.now() - max_age

        fresh_articles = [
            a for a in all_articles
            if a.published and a.published > cutoff_time
        ]

        # Note: No additional keyword filtering needed since we're already
        # fetching from Indian financial news sources only (ET, Moneycontrol,
        # Livemint, NDTV Profit). All articles from these sources are relevant.
        logger.info(f"Fetched {len(fresh_articles)} fresh articles from {len(self.RSS_FEEDS)} Indian news sources")
        return fresh_articles

    def fetch_news_sync(self) -> List[NewsArticle]:
        """Synchronous wrapper for fetch_all_news"""
        return asyncio.run(self.fetch_all_news())

    def find_mentioned_stocks(self, text: str, watchlist: List[str] = None) -> List[str]:
        """
        Find stock symbols mentioned in text

        Args:
            text: Text to search
            watchlist: List of stock symbols to look for

        Returns:
            List of mentioned stock symbols
        """
        text_lower = text.lower()
        mentioned = []

        search_symbols = watchlist or list(self.STOCK_ALIASES.keys())

        for symbol in search_symbols:
            # Check exact symbol mention
            if symbol.lower() in text_lower:
                mentioned.append(symbol)
                continue

            # Check aliases
            if symbol in self.STOCK_ALIASES:
                for alias in self.STOCK_ALIASES[symbol]:
                    if alias in text_lower:
                        mentioned.append(symbol)
                        break

        return list(set(mentioned))


class SentimentAnalyzer:
    """
    Analyzes sentiment of news articles
    Uses FinBERT (financial BERT) for accurate sentiment analysis
    Falls back to TextBlob if FinBERT is not available
    """

    def __init__(self, config=None):
        self.config = config or news_config
        self.fetcher = NewsFetcher(config)

        # Initialize FinBERT model if available
        self.finbert_model = None
        self.finbert_tokenizer = None
        self.use_finbert = FINBERT_AVAILABLE

        if FINBERT_AVAILABLE:
            try:
                logger.info("Loading FinBERT model for financial sentiment analysis...")
                self.finbert_tokenizer = AutoTokenizer.from_pretrained("ProsusAI/finbert")
                self.finbert_model = AutoModelForSequenceClassification.from_pretrained("ProsusAI/finbert")
                self.finbert_model.eval()  # Set to evaluation mode
                logger.info("FinBERT model loaded successfully!")
            except Exception as e:
                logger.error(f"Failed to load FinBERT: {e}")
                self.use_finbert = False

        # Fallback: Enhanced keywords for Indian market context
        self.bullish_keywords = set(self.config.positive_keywords + [
            "nifty high", "sensex up", "market rally", "buying interest",
            "strong results", "beat estimates", "upgrade target",
            "fii inflow", "dii buying", "positive outlook", "growth momentum",
            "record profit", "margin expansion", "order win", "deal signed",
            "expansion plan", "capex", "market share gain", "rbi positive"
        ])

        self.bearish_keywords = set(self.config.negative_keywords + [
            "nifty low", "sensex down", "market crash", "selling pressure",
            "weak results", "miss estimates", "downgrade target",
            "fii outflow", "dii selling", "negative outlook", "growth concerns",
            "loss widens", "margin pressure", "order cancel", "deal fail",
            "layoffs", "debt concerns", "market share loss", "rbi warning",
            "sebi action", "fraud", "scam", "investigation"
        ])

    def _analyze_with_finbert(self, text: str) -> Tuple[float, SentimentLevel]:
        """
        Analyze sentiment using FinBERT model

        FinBERT output: positive, negative, neutral with probabilities
        """
        try:
            # Tokenize and truncate to max 512 tokens
            inputs = self.finbert_tokenizer(
                text,
                return_tensors="pt",
                truncation=True,
                max_length=512,
                padding=True
            )

            with torch.no_grad():
                outputs = self.finbert_model(**inputs)
                probs = torch.nn.functional.softmax(outputs.logits, dim=-1)

            # FinBERT labels: positive (0), negative (1), neutral (2)
            positive_prob = probs[0][0].item()
            negative_prob = probs[0][1].item()
            neutral_prob = probs[0][2].item()

            # Calculate score: -1 (very bearish) to +1 (very bullish)
            # Score = positive_prob - negative_prob
            score = positive_prob - negative_prob

            # Determine sentiment level based on probabilities
            if positive_prob > 0.7:
                level = SentimentLevel.VERY_BULLISH
            elif positive_prob > 0.5:
                level = SentimentLevel.BULLISH
            elif negative_prob > 0.7:
                level = SentimentLevel.VERY_BEARISH
            elif negative_prob > 0.5:
                level = SentimentLevel.BEARISH
            else:
                level = SentimentLevel.NEUTRAL

            return round(score, 3), level

        except Exception as e:
            logger.warning(f"FinBERT analysis failed, using fallback: {e}")
            return self._analyze_with_textblob(text)

    def _analyze_with_textblob(self, text: str) -> Tuple[float, SentimentLevel]:
        """
        Fallback: Analyze sentiment using TextBlob + keyword matching
        """
        from textblob import TextBlob

        text_lower = text.lower()

        # TextBlob sentiment (-1 to 1)
        blob = TextBlob(text)
        textblob_score = blob.sentiment.polarity

        # Keyword-based sentiment boost
        keyword_score = 0
        bullish_matches = sum(1 for kw in self.bullish_keywords if kw in text_lower)
        bearish_matches = sum(1 for kw in self.bearish_keywords if kw in text_lower)

        if bullish_matches > 0 or bearish_matches > 0:
            keyword_score = (bullish_matches - bearish_matches) / max(bullish_matches + bearish_matches, 1)

        # Combine scores (weighted)
        combined_score = (textblob_score * 0.4) + (keyword_score * 0.6)

        # Classify sentiment level
        if combined_score >= self.config.bullish_threshold * 2:
            level = SentimentLevel.VERY_BULLISH
        elif combined_score >= self.config.bullish_threshold:
            level = SentimentLevel.BULLISH
        elif combined_score <= self.config.bearish_threshold * 2:
            level = SentimentLevel.VERY_BEARISH
        elif combined_score <= self.config.bearish_threshold:
            level = SentimentLevel.BEARISH
        else:
            level = SentimentLevel.NEUTRAL

        return round(combined_score, 3), level

    def analyze_text_sentiment(self, text: str) -> Tuple[float, SentimentLevel]:
        """
        Analyze sentiment of a text using FinBERT or fallback to TextBlob

        Args:
            text: Text to analyze

        Returns:
            Tuple of (sentiment_score, sentiment_level)
        """
        if not text:
            return 0.0, SentimentLevel.NEUTRAL

        # Use FinBERT if available, otherwise fallback to TextBlob
        if self.use_finbert and self.finbert_model is not None:
            return self._analyze_with_finbert(text)
        else:
            return self._analyze_with_textblob(text)

    def analyze_article(self, article: NewsArticle, watchlist: List[str] = None) -> NewsArticle:
        """
        Analyze a single news article

        Args:
            article: NewsArticle to analyze
            watchlist: Stock symbols to look for

        Returns:
            Updated NewsArticle with sentiment
        """
        # Combine title and summary for analysis
        full_text = f"{article.title} {article.summary}"

        # Analyze sentiment
        score, level = self.analyze_text_sentiment(full_text)
        article.sentiment_score = score
        article.sentiment_level = level

        # Find mentioned stocks
        article.mentioned_stocks = self.fetcher.find_mentioned_stocks(full_text, watchlist)

        # Calculate relevance (more stocks mentioned = more relevant)
        article.relevance_score = min(len(article.mentioned_stocks) * 0.2, 1.0)
        if any(kw in full_text.lower() for kw in ["nifty", "sensex", "market"]):
            article.relevance_score = max(article.relevance_score, 0.5)

        return article

    def analyze_stock_sentiment(
        self,
        symbol: str,
        articles: List[NewsArticle] = None
    ) -> SentimentAnalysis:
        """
        Analyze sentiment for a specific stock

        Args:
            symbol: Stock symbol
            articles: Pre-fetched articles (optional)

        Returns:
            SentimentAnalysis for the stock
        """
        if articles is None:
            articles = self.fetcher.fetch_news_sync()

        # Analyze all articles
        analyzed = [self.analyze_article(a, [symbol]) for a in articles]

        # Filter relevant articles (mentioning the stock)
        relevant = [a for a in analyzed if symbol in (a.mentioned_stocks or [])]

        if not relevant:
            # If no direct mentions, use market-wide news
            relevant = [a for a in analyzed if a.relevance_score >= 0.5]

        return self._compile_sentiment_analysis(relevant, f"Sentiment for {symbol}")

    def analyze_market_sentiment(
        self,
        articles: List[NewsArticle] = None,
        watchlist: List[str] = None
    ) -> SentimentAnalysis:
        """
        Analyze overall market sentiment

        Args:
            articles: Pre-fetched articles (optional)
            watchlist: Stock symbols to consider

        Returns:
            Overall market SentimentAnalysis
        """
        if articles is None:
            articles = self.fetcher.fetch_news_sync()

        # Analyze all articles
        analyzed = [self.analyze_article(a, watchlist) for a in articles]

        return self._compile_sentiment_analysis(analyzed, "Market Sentiment")

    def _compile_sentiment_analysis(
        self,
        articles: List[NewsArticle],
        context: str
    ) -> SentimentAnalysis:
        """
        Compile sentiment analysis from analyzed articles with ALGORITHMIC WEIGHTING

        Weighting Algorithm:
        1. Recency Weight: Newer news has more impact (exponential decay over 10h)
        2. Sentiment Strength Weight: Strong sentiments (VERY_BULLISH/VERY_BEARISH) have more impact
        3. Relevance Weight: More relevant articles have higher weight

        Args:
            articles: List of analyzed articles
            context: Context description

        Returns:
            SentimentAnalysis object
        """
        if not articles:
            return SentimentAnalysis(
                overall_sentiment=SentimentLevel.NEUTRAL,
                sentiment_score=0.0,
                news_count=0,
                bullish_count=0,
                bearish_count=0,
                neutral_count=0,
                top_positive_news=[],
                top_negative_news=[],
                neutral_news=[],
                market_mood="No news available",
                confidence=0.0
            )

        # Count sentiments
        bullish = [a for a in articles if a.sentiment_level.value > 0]
        bearish = [a for a in articles if a.sentiment_level.value < 0]
        neutral = [a for a in articles if a.sentiment_level.value == 0]

        # === ALGORITHMIC WEIGHTED SCORING ===
        total_weight = 0
        weighted_score = 0

        for article in articles:
            # 1. RECENCY WEIGHT: Exponential decay over 10 hours
            # Recent news (0-2h) gets 1.0, older news (8-10h) gets ~0.3
            recency_weight = 1.0
            if article.published:
                hours_old = (datetime.now() - article.published).total_seconds() / 3600
                # Exponential decay: weight = e^(-hours/5) - decays to ~0.13 at 10h
                recency_weight = max(0.1, min(1.0, 2.718 ** (-hours_old / 5)))

            # 2. SENTIMENT STRENGTH WEIGHT: Strong sentiments have more impact
            # VERY_BULLISH/VERY_BEARISH: 1.5x weight
            # BULLISH/BEARISH: 1.0x weight
            # NEUTRAL: 0 weight (excluded from calculation - only bullish/bearish affect signal)
            strength_weight = 1.0
            if article.sentiment_level in [SentimentLevel.VERY_BULLISH, SentimentLevel.VERY_BEARISH]:
                strength_weight = 1.5
            elif article.sentiment_level == SentimentLevel.NEUTRAL:
                strength_weight = 0.0  # Neutral news has zero weight - excluded from calculation

            # 3. RELEVANCE WEIGHT: Articles about Indian market indices get HIGHEST weight
            # Check for Nifty, Bank Nifty, Sensex mentions - these are most important
            full_text = f"{article.title} {article.summary}".lower()
            index_weight = 1.0  # Default weight for general news

            # Indian index keywords with weights
            if any(kw in full_text for kw in ["nifty 50", "nifty50", "nifty index", "nifty futures"]):
                index_weight = 2.0  # Nifty 50 direct mention = 2x weight
            elif any(kw in full_text for kw in ["bank nifty", "banknifty", "nifty bank"]):
                index_weight = 2.0  # Bank Nifty direct mention = 2x weight
            elif "sensex" in full_text:
                index_weight = 1.8  # Sensex = 1.8x weight
            elif "nifty" in full_text:
                index_weight = 1.5  # Generic Nifty mention = 1.5x weight
            elif any(kw in full_text for kw in ["indian market", "india stock", "bse", "nse", "dalal street"]):
                index_weight = 1.3  # Indian market general = 1.3x weight
            elif any(kw in full_text for kw in ["dow jones", "s&p 500", "nasdaq", "fed", "us market", "wall street"]):
                index_weight = 0.8  # US/Global news = 0.8x weight (still relevant but less)
            elif any(kw in full_text for kw in ["asia", "global market", "world market", "emerging market"]):
                index_weight = 0.7  # Other global news = 0.7x weight

            relevance_weight = (article.relevance_score + 0.5) * index_weight

            # Combined weight
            combined_weight = recency_weight * strength_weight * relevance_weight

            weighted_score += article.sentiment_score * combined_weight
            total_weight += combined_weight

        avg_score = weighted_score / total_weight if total_weight > 0 else 0

        # Determine overall sentiment - Map to BUY/SELL/HOLD
        # Using tighter thresholds for more decisive signals
        if avg_score >= 0.4:
            overall = SentimentLevel.VERY_BULLISH
        elif avg_score >= 0.15:
            overall = SentimentLevel.BULLISH
        elif avg_score <= -0.4:
            overall = SentimentLevel.VERY_BEARISH
        elif avg_score <= -0.15:
            overall = SentimentLevel.BEARISH
        else:
            overall = SentimentLevel.NEUTRAL

        # Sort for top news - by weighted importance (recency + strength)
        def article_importance(a):
            hours_old = (datetime.now() - a.published).total_seconds() / 3600 if a.published else 10
            recency = 2.718 ** (-hours_old / 5)
            strength = 1.5 if a.sentiment_level.value in [-2, 2] else 1.0
            return abs(a.sentiment_score) * recency * strength

        sorted_positive = sorted(bullish, key=article_importance, reverse=True)
        sorted_negative = sorted(bearish, key=article_importance, reverse=True)

        # Market mood description - BUY/SELL/HOLD ONLY (no STRONG)
        if overall in [SentimentLevel.VERY_BULLISH, SentimentLevel.BULLISH]:
            mood = "BUY - Positive news sentiment across markets"
        elif overall in [SentimentLevel.VERY_BEARISH, SentimentLevel.BEARISH]:
            mood = "SELL - Negative news sentiment across markets"
        else:
            mood = "HOLD - Mixed or inconclusive news sentiment"

        # Confidence: Higher when more recent news and consistent direction
        recent_articles = [a for a in articles if a.published and
                         (datetime.now() - a.published).total_seconds() / 3600 < 3]
        recent_bonus = min(len(recent_articles) / 10, 0.3)  # Up to 0.3 bonus for recent news

        base_confidence = min(len(articles) / 20, 0.5)  # Up to 0.5 from article count
        sentiment_consistency = abs(len(bullish) - len(bearish)) / max(len(articles), 1) * 0.2

        confidence = min(base_confidence + sentiment_consistency + recent_bonus, 1.0)

        return SentimentAnalysis(
            overall_sentiment=overall,
            sentiment_score=round(avg_score, 3),
            news_count=len(articles),
            bullish_count=len(bullish),
            bearish_count=len(bearish),
            neutral_count=len(neutral),
            top_positive_news=sorted_positive,
            top_negative_news=sorted_negative,
            neutral_news=neutral,
            market_mood=mood,
            confidence=round(confidence, 2)
        )


class IndianMarketNews:
    """
    High-level interface for Indian market news and sentiment
    """

    def __init__(self):
        self.fetcher = NewsFetcher()
        self.analyzer = SentimentAnalyzer()
        self._cached_articles = None
        self._cache_time = None

    def refresh_news(self) -> List[NewsArticle]:
        """Fetch fresh news from all sources"""
        self._cached_articles = self.fetcher.fetch_news_sync()
        self._cache_time = datetime.now()
        return self._cached_articles

    def get_articles(self, force_refresh: bool = False) -> List[NewsArticle]:
        """Get articles with caching (refresh every 15 minutes)"""
        if force_refresh or self._cached_articles is None:
            return self.refresh_news()

        if self._cache_time and (datetime.now() - self._cache_time).seconds > 900:
            return self.refresh_news()

        return self._cached_articles

    def get_market_sentiment(self) -> SentimentAnalysis:
        """Get overall market sentiment"""
        articles = self.get_articles()
        return self.analyzer.analyze_market_sentiment(articles)

    def get_stock_sentiment(self, symbol: str) -> SentimentAnalysis:
        """Get sentiment for a specific stock"""
        articles = self.get_articles()
        return self.analyzer.analyze_stock_sentiment(symbol, articles)

    def get_trading_signal_from_news(self, symbol: str = None) -> Dict:
        """
        Get trading signal based on news sentiment

        Uses ONLY BUY/SELL/HOLD signals (no STRONG_BUY or NEUTRAL)

        Args:
            symbol: Stock symbol (None for market-wide)

        Returns:
            Dict with signal and analysis
        """
        if symbol:
            sentiment = self.get_stock_sentiment(symbol)
        else:
            sentiment = self.get_market_sentiment()

        # Convert sentiment to trading signal - ONLY BUY/SELL/HOLD
        # Map VERY_BULLISH and BULLISH to BUY, VERY_BEARISH and BEARISH to SELL
        signal_map = {
            SentimentLevel.VERY_BULLISH: ("BUY", 1.0),
            SentimentLevel.BULLISH: ("BUY", 0.6),
            SentimentLevel.NEUTRAL: ("HOLD", 0.0),
            SentimentLevel.BEARISH: ("SELL", -0.6),
            SentimentLevel.VERY_BEARISH: ("SELL", -1.0)
        }

        signal, strength = signal_map.get(sentiment.overall_sentiment, ("HOLD", 0.0))

        return {
            "signal": signal,
            "strength": strength,
            "confidence": sentiment.confidence,
            "sentiment_score": sentiment.sentiment_score,
            "news_count": sentiment.news_count,
            "market_mood": sentiment.market_mood,
            "bullish_count": sentiment.bullish_count,
            "bearish_count": sentiment.bearish_count,
            "neutral_count": sentiment.neutral_count,
            "top_headlines": [
                {
                    "title": n.title,
                    "sentiment": "BUY" if n.sentiment_level.value > 0 else ("SELL" if n.sentiment_level.value < 0 else "HOLD")
                }
                for n in (sentiment.top_positive_news + sentiment.top_negative_news)[:5]
            ]
        }


# Convenience functions
def get_market_sentiment() -> SentimentAnalysis:
    """Quick function to get market sentiment"""
    news = IndianMarketNews()
    return news.get_market_sentiment()


def get_stock_sentiment(symbol: str) -> SentimentAnalysis:
    """Quick function to get stock sentiment"""
    news = IndianMarketNews()
    return news.get_stock_sentiment(symbol)


# Test
if __name__ == "__main__":
    print("=" * 60)
    print("NEWS SENTIMENT ANALYSIS TEST")
    print("=" * 60)

    news = IndianMarketNews()

    print("\nFetching market news...")
    market_sentiment = news.get_market_sentiment()

    print(f"\nOverall Sentiment: {market_sentiment.overall_sentiment.name}")
    print(f"Sentiment Score: {market_sentiment.sentiment_score}")
    print(f"News Count: {market_sentiment.news_count}")
    print(f"Bullish: {market_sentiment.bullish_count} | Bearish: {market_sentiment.bearish_count}")
    print(f"Market Mood: {market_sentiment.market_mood}")
    print(f"Confidence: {market_sentiment.confidence:.0%}")

    print("\n--- Top Positive News ---")
    for article in market_sentiment.top_positive_news[:3]:
        print(f"  [{article.source}] {article.title[:80]}...")

    print("\n--- Top Negative News ---")
    for article in market_sentiment.top_negative_news[:3]:
        print(f"  [{article.source}] {article.title[:80]}...")

    # Test stock-specific sentiment
    print("\n" + "=" * 60)
    print("RELIANCE NEWS SENTIMENT")
    print("=" * 60)

    reliance_sentiment = news.get_stock_sentiment("RELIANCE")
    print(f"Sentiment: {reliance_sentiment.overall_sentiment.name}")
    print(f"Score: {reliance_sentiment.sentiment_score}")
    print(f"Relevant News: {reliance_sentiment.news_count}")
