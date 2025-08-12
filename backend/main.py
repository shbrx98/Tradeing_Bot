import os
import asyncio
import logging
import warnings
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import uvicorn
from fastapi import BackgroundTasks, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, validator

warnings.filterwarnings('ignore')

# =============================================================================
# CONFIGURATION
# =============================================================================

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# FastAPI app instance
app = FastAPI(
    title="Bitcoin Trading Bot API",
    description="Advanced Bitcoin Trading Bot with MT5 Real Data Integration",
    version="1.0.0"
)
# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", " http://31.214.251.142:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
# Global variables for task management
running_tasks: Dict[str, Any] = {}
executor = ThreadPoolExecutor(max_workers=3)

# =============================================================================
# PYDANTIC MODELS
# =============================================================================

class BacktestConfigModel(BaseModel):
    """مدل پیکربندی بک‌تست"""
    initial_balance: float = Field(default=10000.0, ge=100, description="موجودی اولیه")
    timeframe: str = Field(default="H1", description="تایم فریم")
    commission: float = Field(default=0.05, ge=0, le=1, description="کمیسیون درصد")
    spread: float = Field(default=30.0, ge=0, description="اسپرد")
    slippage: float = Field(default=25.0, ge=0, description="لغزش")
    leverage: int = Field(default=10, ge=1, le=100, description="اهرم")
    max_positions: int = Field(default=5, ge=1, le=20, description="حداکثر پوزیشن‌ها")
    reverse_strategy: bool = Field(default=False, description="معکوس‌سازی استراتژی")
    strategy: str = Field(..., description="Strategy name")
    period: str = Field(..., description="Period (3_months, 6_months, 1_year)")
    market: str = Field(..., description="Market type (crypto/forex)")
    symbol: str = Field(..., description="Trading symbol")
        
    @validator("strategy")
    def validate_strategy(cls, v):
        valid_strategies = [
            "mean_reversion", "momentum", "breakout", "statistical_arbitrage", 
            "rsi_strategy", "TenOCl", "BWEMA", "vip_strategy", "breakout_with_ema"
        ]
        if v not in valid_strategies:
            raise ValueError(f"Strategy must be one of {valid_strategies}")
        return v
    
    @validator("period")
    def validate_period(cls, v):
        valid_periods = ["3_months", "6_months", "1_year"]
        if v not in valid_periods:
            raise ValueError(f"Period must be one of {valid_periods}")
        return v

class BacktestRequest(BaseModel):
    """درخواست بک‌تست"""
    config: BacktestConfigModel
    background: bool = Field(default=False, description="اجرای بک‌تست در پس‌زمینه")

class BacktestResponse(BaseModel):
    """پاسخ بک‌تست"""
    task_id: Optional[str] = None
    status: str
    message: str
    results: Optional[Dict[str, Any]] = None

# =============================================================================
# DATA MODELS
# =============================================================================

@dataclass
class BacktestConfig:
    """تنظیمات بک‌تست"""
    start_date: datetime
    end_date: datetime
    initial_balance: float
    symbol: str
    timeframe: str
    commission: float
    spread: float
    slippage: float
    leverage: int
    max_positions: int
    reverse_strategy: bool
    strategy: str
    period: str
    market: str

    @classmethod
    def from_model(cls, model: BacktestConfigModel):
        """تبدیل از مدل Pydantic"""
        # تعیین بازه زمانی بر اساس period
        end_date = datetime.now()
        period_days = {"3_months": 90, "6_months": 180, "1_year": 365}
        start_date = end_date - timedelta(days=period_days.get(model.period, 365))
        
        return cls(
            start_date=start_date,
            end_date=end_date,
            initial_balance=model.initial_balance,
            symbol=model.symbol,
            timeframe=model.timeframe,
            commission=model.commission,
            spread=model.spread,
            slippage=model.slippage,
            leverage=model.leverage,
            max_positions=model.max_positions,
            reverse_strategy=model.reverse_strategy,
            strategy=model.strategy,
            period=model.period,
            market=model.market
        )

@dataclass
class BacktestTrade:
    """معامله بک‌تست"""
    entry_time: datetime
    exit_time: Optional[datetime] = None
    symbol: str = ""
    trade_type: str = ""
    entry_price: float = 0.0
    exit_price: float = 0.0
    volume: float = 0.0
    stop_loss: float = 0.0
    take_profit: float = 0.0
    profit: float = 0.0
    status: str = "open"
    reason: str = ""

# =============================================================================
# INDICATORS CLASS
# =============================================================================

class Indicators:
    """کلاس محاسبه اندیکاتورها"""
    
    @staticmethod
    def calculate_all_indicators(df: pd.DataFrame) -> pd.DataFrame:
        """محاسبه اندیکاتورهای مخصوص کریپتو"""
        try:
            df = df.copy()
            
            # Basic Moving Averages
            ma_periods = [7, 14, 20, 30, 50, 200]
            for period in ma_periods:
                df[f'MA{period}'] = df['close'].rolling(window=period).mean()
            
            # EMA
            df['EMA12'] = df['close'].ewm(span=12, adjust=False).mean()
            df['EMA26'] = df['close'].ewm(span=26, adjust=False).mean()
            df['EMA20'] = df['close'].ewm(span=20, adjust=False).mean()
            df['EMA50'] = df['close'].ewm(span=50, adjust=False).mean()
            df['EMA200'] = df['close'].ewm(span=200, adjust=False).mean()
            
            # RSI
            df['RSI'] = Indicators.calculate_rsi(df['close'], 14)
            df['RSI_overbought'] = df['RSI'] > 70
            df['RSI_oversold'] = df['RSI'] < 30
            
            # MACD
            macd_data = Indicators.calculate_macd(df['close'])
            df['MACD'] = macd_data['macd']
            df['MACD_signal'] = macd_data['signal']
            df['MACD_histogram'] = df['MACD'] - df['MACD_signal']
            
            # ATR
            df['ATR'] = Indicators.calculate_atr(df, 14)
            df['ATR_percent'] = (df['ATR'] / df['close']) * 100
            
            # Bollinger Bands
            bb_data = Indicators.calculate_bollinger_bands(df['close'], 20, 2)
            for key, value in bb_data.items():
                df[f'BB_{key}'] = value
            df['BB_width'] = (df['BB_upper'] - df['BB_lower']) / df['BB_middle']
            
            # Crypto-specific indicators
            df['price_change_24h'] = df['close'].pct_change(24) * 100
            df['volatility_7d'] = df['close'].rolling(168).std()
            
            # Volume indicators
            if 'tick_volume' in df.columns:
                df['volume_ma'] = df['tick_volume'].rolling(20).mean()
                df['volume_ratio'] = df['tick_volume'] / df['volume_ma'].replace(0, np.nan)
            else:
                df['volume_ratio'] = df['volume'] / df['volume'].rolling(window=20).mean().replace(0, np.nan)
            
            # Support/Resistance levels
            df['support'] = df['low'].rolling(20).min()
            df['resistance'] = df['high'].rolling(20).max()
            
            return df.fillna(method='bfill').fillna(method='ffill')
            
        except Exception as e:
            logger.error(f"Error calculating crypto indicators: {e}")
            return df
    
    @staticmethod
    def calculate_rsi(prices: pd.Series, period: int = 14) -> pd.Series:
        """محاسبه RSI"""
        delta = prices.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        return rsi
    
    @staticmethod
    def calculate_macd(prices: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> Dict[str, pd.Series]:
        """محاسبه MACD"""
        exp1 = prices.ewm(span=fast, adjust=False).mean()
        exp2 = prices.ewm(span=slow, adjust=False).mean()
        macd = exp1 - exp2
        signal_line = macd.ewm(span=signal, adjust=False).mean()
        return {'macd': macd, 'signal': signal_line}
    
    @staticmethod
    def calculate_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
        """محاسبه ATR"""
        high_low = df['high'] - df['low']
        high_close = (df['high'] - df['close'].shift()).abs()
        low_close = (df['low'] - df['close'].shift()).abs()
        true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        atr = true_range.rolling(window=period).mean()
        return atr
    
    @staticmethod
    def calculate_bollinger_bands(prices: pd.Series, period: int = 20, std: float = 2) -> Dict[str, pd.Series]:
        """محاسبه Bollinger Bands"""
        middle = prices.rolling(window=period).mean()
        std_dev = prices.rolling(window=period).std()
        upper = middle + (std_dev * std)
        lower = middle - (std_dev * std)
        return {'upper': upper, 'lower': lower, 'middle': middle}

# =============================================================================
# STRATEGY ANALYZER
# =============================================================================

class MultiStrategyAnalyzer:
    """تحلیلگر چند استراتژی"""
    
    def __init__(self, initial_balance: float = 10000.0, reverse_strategy: bool = False):
        self.initial_balance = initial_balance
        self.balance = initial_balance
        self.position = 0
        self.stop_loss = 0.0
        self.take_profit = 0.0
        self.trade_log: List[Dict[str, Any]] = []
        self.confidence_threshold = 0.3
        self.reverse_strategy = reverse_strategy
        self.logger = logging.getLogger(__name__)
    
    def load_data(self, market: str, symbol: str, timeframe: str) -> pd.DataFrame:
        """بارگذاری داده‌ها از فایل"""
        file_path = f"../market_data/{market}/{symbol.replace('/', '_').lower()}/{timeframe}/{symbol.replace('/', '_').lower()}_{timeframe}.csv"
        
        if not os.path.exists(file_path):
            self.logger.error(f"Market data file not found: {file_path}")
            raise FileNotFoundError(f"Market data file not found: {file_path}")
        
        data = pd.read_csv(file_path, parse_dates=["timestamp"])
        
        required_columns = {"timestamp", "close", "high", "low", "open", "volume"}
        missing_columns = required_columns - set(data.columns)
        if missing_columns:
            self.logger.error(f"Missing columns: {missing_columns}")
            raise ValueError(f"Data file must include columns: {missing_columns}")
        
        return data
    
    def filter_data_by_period(self, data: pd.DataFrame, period: str = "1_year") -> pd.DataFrame:
        """فیلتر کردن داده‌ها بر اساس دوره زمانی"""
        period_days = {"3_months": 90, "6_months": 180, "1_year": 365}
        days = period_days.get(period, 365)
        end_date = data['timestamp'].max()
        start_date = end_date - timedelta(days=days)
    
        filtered_data = data[data['timestamp'] >= start_date].reset_index(drop=True)
        self.logger.debug(f"Data filtered from {start_date} to {end_date}")
        return filtered_data
    
    def calculate_technical_indicators(self, data: pd.DataFrame) -> pd.DataFrame:
        """محاسبه اندیکاتورهای تکنیکال"""
        return Indicators.calculate_all_indicators(data)
    
    def analyze_trend(self, df: pd.DataFrame) -> Tuple[str, float]:
        """تحلیل ترند کریپتو"""
        try:
            recent_data = df.tail(200)  # حداکثر نگاه به 200 کندل
    
            # محاسبه تغییرات قیمتی
            price_change_1d = (recent_data['close'].iloc[-1] / recent_data['close'].iloc[-24] - 1) * 100 if len(recent_data) >= 24 else 0
            price_change_7d = (recent_data['close'].iloc[-1] / recent_data['close'].iloc[-168] - 1) * 100 if len(recent_data) >= 168 else 0
    
            # روند میانگین‌های متحرک
            ma_trend = 0
            if recent_data['EMA20'].iloc[-1] > recent_data['EMA50'].iloc[-1]:
                ma_trend += 0.3
            if recent_data['EMA50'].iloc[-1] > recent_data['EMA200'].iloc[-1]:
                ma_trend += 0.3
    
            # بررسی نوسان
            volatility = (recent_data['ATR'].iloc[-1] / recent_data['close'].iloc[-1]) * 100
            confidence_adjustment = 0.8 if volatility > 5 else 1.0
    
            # تعیین ترند
            if price_change_7d > 5 and ma_trend > 0.3:
                trend = "strong_uptrend"
                confidence = 0.8 * confidence_adjustment
            elif price_change_7d > 2:
                trend = "uptrend"
                confidence = 0.6 * confidence_adjustment
            elif price_change_7d < -5 and ma_trend < 0.3:
                trend = "strong_downtrend"
                confidence = 0.8 * confidence_adjustment
            elif price_change_7d < -2:
                trend = "downtrend"
                confidence = 0.6 * confidence_adjustment
            else:
                trend = "sideways"
                confidence = 0.4 * confidence_adjustment
    
            self.logger.debug(f"Trend: {trend} with confidence {confidence}")
            return trend, confidence
    
        except Exception as e:
            self.logger.error(f"Crypto trend analysis error: {e}")
            return "unknown", 0
    
    def get_crypto_signal(self, df: pd.DataFrame) -> Optional[Dict]:
        """تولید سیگنال برای کریپتو"""
        try:
            if len(df) < 200:
                self.logger.debug("Insufficient data for signal generation.")
                return None
    
            latest = df.iloc[-1]
            recent = df.tail(50)
    
            trend, trend_confidence = self.analyze_trend(df)
            signals = self._generate_indicators_signals(df)
    
            total_score = sum(score for _, score in signals)
    
            # تنظیم به ترند
            if trend in ["strong_uptrend", "uptrend"]:
                total_score += 0.3
            elif trend in ["strong_downtrend", "downtrend"]:
                total_score -= 0.3
    
            if self.reverse_strategy:
                total_score = -total_score
    
            if total_score > self.confidence_threshold:
                signal_type = "buy"
                confidence = min(abs(total_score), 1.0)
            elif total_score < -self.confidence_threshold:
                signal_type = "sell"
                confidence = min(abs(total_score), 1.0)
            else:
                self.logger.debug("Signal score below confidence threshold.")
                return None
    
            signal = {
                "signal": signal_type,
                "confidence": confidence,
                "trend": trend,
                "trend_confidence": trend_confidence,
                "total_score": total_score,
                "signals": signals,
                "market_data": {
                    "price": latest['close'],
                    "rsi": latest['RSI'],
                    "atr_percent": (latest['ATR'] / latest['close']) * 100,
                    "bb_position": (
                        "upper" if latest['close'] > latest['BB_upper'] else
                        "lower" if latest['close'] < latest['BB_lower'] else
                        "middle"
                    )
                }
            }
    
            self.logger.debug(f"Generated signal: {signal}")
            return signal
    
        except Exception as e:
            self.logger.error(f"Crypto signal generation error: {e}")
            return None
    
    def _generate_indicators_signals(self, df: pd.DataFrame) -> List[Tuple[str, float]]:
        """تولید سیگنال‌های مبتنی بر اندیکاتورها"""
        signals = []
        latest = df.iloc[-1]
        previous = df.iloc[-2]
    
        # RSI Signal
        if latest['RSI'] < 30 and previous['RSI'] >= 30:
            signals.append(('rsi_oversold', 0.5))
        elif latest['RSI'] > 70 and previous['RSI'] <= 70:
            signals.append(('rsi_overbought', -0.5))
    
        # MACD Signal
        if latest['MACD'] > latest['MACD_signal'] and previous['MACD'] <= previous['MACD_signal']:
            signals.append(('macd_bullish_cross', 0.4))
        elif latest['MACD'] < latest['MACD_signal'] and previous['MACD'] >= previous['MACD_signal']:
            signals.append(('macd_bearish_cross', -0.4))
    
        # Bollinger Bands
        if latest['close'] < latest['BB_lower'] and previous['close'] >= previous['BB_lower']:
            signals.append(('bb_oversold', 0.3))
        elif latest['close'] > latest['BB_upper'] and previous['close'] <= previous['BB_upper']:
            signals.append(('bb_overbought', -0.3))
    
        # Moving Average Signals
        if latest['close'] > latest['EMA20'] and latest['EMA20'] > latest['EMA50'] and previous['close'] <= previous['EMA20']:
            signals.append(('ma_bullish', 0.3))
        elif latest['close'] < latest['EMA20'] and latest['EMA20'] < latest['EMA50'] and previous['close'] >= previous['EMA20']:
            signals.append(('ma_bearish', -0.3))
    
        # Volume confirmation
        if latest.get('volume_ratio', 0) > 1.5:
            signals.append(('high_volume', 0.2))
    
        self.logger.debug(f"Indicator signals: {signals}")
        return signals
    
    # ====== Strategy Implementations ======
    
    def breakout_with_ema(self, data: pd.DataFrame) -> Tuple[float, float, List[Dict], pd.DataFrame]:
        """استراتژی شکست با EMA"""
        data = data.copy()
        data = self.calculate_technical_indicators(data)
        data["short_ema"] = data['EMA12']
        data["long_ema"] = data['EMA26']
        data["buy_signal"] = (data["short_ema"] > data["long_ema"]) & (data["close"] > data["close"].shift(1))
        data["sell_signal"] = (data["short_ema"] < data["long_ema"]) & (data["close"] < data["close"].shift(1))
    
        self.logger.info("Running Breakout with EMA strategy")
    
        self._reset_trading_state()
    
        for i in range(1, len(data)):
            current_price = data["close"].iloc[i]
    
            if data["buy_signal"].iloc[i] and self.balance > 0:
                self._execute_buy(current_price, data["ATR"].iloc[i], data["timestamp"].iloc[i])
    
            if data["sell_signal"].iloc[i] and self.position > 0:
                self._execute_sell(current_price, data["timestamp"].iloc[i])
    
        final_balance = self.balance + self.position * data["close"].iloc[-1]
        total_return = (final_balance - self.initial_balance) / self.initial_balance * 100
        return final_balance, total_return, self.trade_log, data
    
    def mean_reversion_strategy(self, data: pd.DataFrame) -> Tuple[float, float, List[Dict], pd.DataFrame]:
        """استراتژی بازگشت به میانگین"""
        data = self.calculate_technical_indicators(data)
        data['MeanRev_Signal'] = 0
        data['Price_MA_Diff'] = data['close'] - data['EMA20']
        data['Z_Score'] = (data['Price_MA_Diff'] - data['Price_MA_Diff'].rolling(window=20).mean()) / \
                          data['Price_MA_Diff'].rolling(window=20).std()
        
        data.loc[data['Z_Score'] < -1.5, 'MeanRev_Signal'] = 1
        data.loc[data['Z_Score'] > 1.5, 'MeanRev_Signal'] = -1
        
        self.logger.info("Running Mean Reversion strategy")
    
        self._reset_trading_state()
    
        for i in range(1, len(data)):
            signal = data['MeanRev_Signal'].iloc[i]
            current_price = data['close'].iloc[i]
    
            if signal == 1 and self.balance > 0:
                self._execute_buy(current_price, data['ATR'].iloc[i], data['timestamp'].iloc[i])
            elif signal == -1 and self.position > 0:
                self._execute_sell(current_price, data['timestamp'].iloc[i])
    
        final_balance = self.balance + self.position * data["close"].iloc[-1]
        total_return = (final_balance - self.initial_balance) / self.initial_balance * 100
        return final_balance, total_return, self.trade_log, data
    
    def momentum_strategy(self, data: pd.DataFrame) -> Tuple[float, float, List[Dict], pd.DataFrame]:
        """استراتژی مومنتوم"""
        data = self.calculate_technical_indicators(data)
        data['Momentum_Signal'] = 0
        data['Price_Momentum'] = data['close'].pct_change(periods=20)
        
        data.loc[(data['RSI'] < 30) & (data['Price_Momentum'] > 0), 'Momentum_Signal'] = 1
        data.loc[(data['RSI'] > 70) & (data['Price_Momentum'] < 0), 'Momentum_Signal'] = -1
        
        self.logger.info("Running Momentum strategy")
    
        self._reset_trading_state()
    
        for i in range(1, len(data)):
            signal = data['Momentum_Signal'].iloc[i]
            current_price = data['close'].iloc[i]
    
            if signal == 1 and self.balance > 0:
                self._execute_buy(current_price, data['ATR'].iloc[i], data['timestamp'].iloc[i])
            elif signal == -1 and self.position > 0:
                self._execute_sell(current_price, data['timestamp'].iloc[i])
    
        final_balance = self.balance + self.position * data["close"].iloc[-1]
        total_return = (final_balance - self.initial_balance) / self.initial_balance * 100
        return final_balance, total_return, self.trade_log, data
    
    def breakout_strategy(self, data: pd.DataFrame) -> Tuple[float, float, List[Dict], pd.DataFrame]:
        """استراتژی شکست"""
        data = self.calculate_technical_indicators(data)
        data['Breakout_Signal'] = 0
        data['HH'] = data['high'].rolling(window=20).max()
        data['LL'] = data['low'].rolling(window=20).min()
        
        data.loc[(data['close'] > data['HH'].shift(1)) & (data['close'].shift(1) <= data['HH'].shift(1)), 'Breakout_Signal'] = 1
        data.loc[(data['close'] < data['LL'].shift(1)) & (data['close'].shift(1) >= data['LL'].shift(1)), 'Breakout_Signal'] = -1
        
        self.logger.info("Running Breakout strategy")
    
        self._reset_trading_state()
    
        for i in range(1, len(data)):
            signal = data['Breakout_Signal'].iloc[i]
            current_price = data['close'].iloc[i]
    
            if signal == 1 and self.balance > 0:
                self._execute_buy(current_price, data['ATR'].iloc[i], data['timestamp'].iloc[i])
            elif signal == -1 and self.position > 0:
                self._execute_sell(current_price, data['timestamp'].iloc[i])
    
        final_balance = self.balance + self.position * data["close"].iloc[-1]
        total_return = (final_balance - self.initial_balance) / self.initial_balance * 100
        return final_balance, total_return, self.trade_log, data
    
    def rsi_strategy(self, data: pd.DataFrame) -> Tuple[float, float, List[Dict], pd.DataFrame]:
        """استراتژی RSI"""
        data = self.calculate_technical_indicators(data)
        data['RSI_Signal'] = 0

        data.loc[data['RSI'] < 30, 'RSI_Signal'] = 1
        data.loc[data['RSI'] > 70, 'RSI_Signal'] = -1

        self.logger.info("Running RSI strategy")

        self._reset_trading_state()

        for i in range(1, len(data)):
            signal = data['RSI_Signal'].iloc[i]
            current_price = data['close'].iloc[i]

            if signal == 1 and self.balance > 0:
                self._execute_buy(current_price, data['ATR'].iloc[i], data['timestamp'].iloc[i])
            elif signal == -1 and self.position > 0:
                self._execute_sell(current_price, data['timestamp'].iloc[i])

        final_balance = self.balance + self.position * data["close"].iloc[-1]
        total_return = (final_balance - self.initial_balance) / self.initial_balance * 100
        return final_balance, total_return, self.trade_log, data
    
    def TenOCl(self, data: pd.DataFrame) -> Tuple[float, float, List[Dict], pd.DataFrame]:
        """استراتژی TenOCl"""
        trigger_bip = 7
        sl_bip = 3 * trigger_bip
        cndl_num = 130
        
        history = {
            "Date": [], "Ref(Close)": [], "Type": [], "Open Time": [],
            "Open Position At": [], "Close Time": [], "Close Position At": [],
            "Win": [], "Profit": []
        }

        balance = self.initial_balance
        trade_log = []

        def process_trade(is_sell: bool, open_price: float, ref: float, 
                         low_bound: float, up_bound: float, i: int, flag: int) -> Tuple[Optional[str], float, float, int]:
            nonlocal balance
            for k in range(i + 1, min(i + cndl_num, len(data))):
                current_candle = data.iloc[k]

                if current_candle['timestamp'].hour == 8:
                    return "TimeLimit", 0, 0, 0

                if (is_sell and current_candle['low'] <= ref and current_candle['high'] < up_bound + sl_bip) or \
                   (not is_sell and current_candle['high'] >= ref and current_candle['low'] > low_bound - sl_bip):
                    profit = trigger_bip
                    balance += profit
                    return "TP", profit, current_candle['close'], k
                
                if (is_sell and current_candle['low'] > ref and current_candle['high'] >= up_bound + sl_bip) or \
                   (not is_sell and current_candle['high'] < ref and current_candle['low'] <= low_bound - sl_bip):
                    profit = sl_bip * -1
                    balance += profit
                    return "SL", profit, current_candle['close'], k

            return None, 0, 0, 0

        self.logger.info("Running TenOCl strategy")
        self._reset_trading_state()

        for i in range(len(data)):
            timestamp = data.iloc[i]['timestamp']
            
            if timestamp.hour == 22 and (i + cndl_num < len(data)):
                flag = 1
                ref = data.iloc[i]['close']
                history["Date"].append(data.index[i])
                history["Ref(Close)"].append(ref)
                up_bound = ref + trigger_bip
                low_bound = ref - trigger_bip

                for j in range(i + 1, min(i + cndl_num, len(data))):
                    current_candle = data.iloc[j]

                    if current_candle['high'] > up_bound and current_candle['low'] > low_bound and flag:
                        history["Type"].append("Sell")
                        history["Open Time"].append(data.index[j])
                        history["Open Position At"].append(up_bound)
                        flag = 0

                        result = process_trade(True, up_bound, ref, low_bound, up_bound, j, flag)
                        if result:
                            trade_type, profit, close_price, close_time = result
                            history["Close Position At"].append(close_price)
                            history["Profit"].append(profit)
                            history["Close Time"].append(close_time)
                            history["Win"].append(1 if trade_type == "TP" else 0)
                            trade_log.append({
                                "type": f"Sell ({trade_type})", "date": data.iloc[j]['timestamp'],
                                "price": up_bound, "profit": profit
                            })
                            break

                    if current_candle['high'] < up_bound and current_candle['low'] < low_bound and flag:
                        history["Type"].append("Buy")
                        history["Open Time"].append(data.index[j])
                        history["Open Position At"].append(low_bound)
                        flag = 0

                        result = process_trade(False, low_bound, ref, low_bound, up_bound, j, flag)
                        if result:
                            trade_type, profit, close_price, close_time = result
                            history["Close Position At"].append(close_price)
                            history["Profit"].append(profit)
                            history["Close Time"].append(close_time)
                            history["Win"].append(1 if trade_type == "TP" else 0)
                            trade_log.append({
                                "type": f"Buy ({trade_type})", "date": data.iloc[j]['timestamp'],
                                "price": low_bound, "profit": profit
                            })
                            break

        final_balance = balance
        total_return = (final_balance - self.initial_balance) / self.initial_balance * 100
        return final_balance, total_return, trade_log, data

    def BWEMA(self, data: pd.DataFrame) -> Tuple[float, float, List[Dict], pd.DataFrame]:
        """استراتژی BWEMA (Breakout With EMA)"""
        # پیاده‌سازی مشابه breakout_with_ema
        return self.breakout_with_ema(data)
    
    def vip_strategy(self, data: pd.DataFrame) -> Tuple[float, float, List[Dict], pd.DataFrame]:
        """استراتژی VIP"""
        # پیاده‌سازی یک استراتژی نمونه
        # به عنوان مثال، استفاده از ترکیب چند اندیکاتور
        data = self.calculate_technical_indicators(data)
        data['VIP_Signal'] = 0

        data.loc[(data['RSI'] < 30) & (data['MACD'] > data['MACD_signal']), 'VIP_Signal'] = 1
        data.loc[(data['RSI'] > 70) & (data['MACD'] < data['MACD_signal']), 'VIP_Signal'] = -1

        self.logger.info("Running VIP strategy")
        self._reset_trading_state()

        for i in range(1, len(data)):
            signal = data['VIP_Signal'].iloc[i]
            current_price = data['close'].iloc[i]

            if signal == 1 and self.balance > 0:
                self._execute_buy(current_price, data['ATR'].iloc[i], data['timestamp'].iloc[i])
            elif signal == -1 and self.position > 0:
                self._execute_sell(current_price, data['timestamp'].iloc[i])

        final_balance = self.balance + self.position * data["close"].iloc[-1]
        total_return = (final_balance - self.initial_balance) / self.initial_balance * 100
        return final_balance, total_return, self.trade_log, data

    def statistical_arbitrage(self, data: pd.DataFrame) -> Tuple[float, float, List[Dict], pd.DataFrame]:
        """استراتژی Statistical Arbitrage"""
        # پیاده‌سازی یک استراتژی نمونه
        # به عنوان مثال، استفاده از میانگین متحرک و بازگشت به میانگین
        data = self.calculate_technical_indicators(data)
        data['StatArb_Signal'] = 0

        data.loc[(data['close'] > data['MA50']) & (data['close'] < data['MA20']), 'StatArb_Signal'] = 1
        data.loc[(data['close'] < data['MA50']) & (data['close'] > data['MA20']), 'StatArb_Signal'] = -1

        self.logger.info("Running Statistical Arbitrage strategy")
        self._reset_trading_state()

        for i in range(1, len(data)):
            signal = data['StatArb_Signal'].iloc[i]
            current_price = data['close'].iloc[i]

            if signal == 1 and self.balance > 0:
                self._execute_buy(current_price, data['ATR'].iloc[i], data['timestamp'].iloc[i])
            elif signal == -1 and self.position > 0:
                self._execute_sell(current_price, data['timestamp'].iloc[i])

        final_balance = self.balance + self.position * data["close"].iloc[-1]
        total_return = (final_balance - self.initial_balance) / self.initial_balance * 100
        return final_balance, total_return, self.trade_log, data

    # ====== Common Backtest Mechanism ======

    def _reset_trading_state(self):
        """بازنشانی وضعیت معاملات"""
        self.balance = self.initial_balance
        self.position = 0
        self.trade_log = []

    def _execute_buy(self, price: float, atr: float, timestamp: datetime):
        """اجرای معامله خرید"""
        try:
            # محاسبه استاپ لاس و تیک پروفیت
            stop_loss = price - (2.5 * atr)
            take_profit = price + (3 * atr)
    
            # تعیین حجم پوزیشن
            risk_amount = self.balance * 0.01
            stop_distance = abs(price - stop_loss)
            stop_distance = stop_distance if stop_distance != 0 else price * 0.01
            position_size = min(risk_amount / stop_distance, self.balance * 0.1)
    
            # اجرای خرید
            self.position += position_size
            self.balance -= position_size * price
            self.stop_loss = stop_loss
            self.take_profit = take_profit
    
            # ثبت معامله
            self.trade_log.append({
                "type": "Buy",
                "date": timestamp,
                "price": price,
                "volume": position_size,
                "stop_loss": stop_loss,
                "take_profit": take_profit
            })
    
            self.logger.debug(f"Executed Buy at {price} with volume {position_size}")
    
        except Exception as e:
            self.logger.error(f"Error executing buy: {e}")

    def _execute_sell(self, price: float, timestamp: datetime):
        """اجرای معامله فروش"""
        try:
            # اجرای فروش
            self.balance += self.position * price
            profit = (price - (self.trade_log[-1]["price"] if self.trade_log else 0)) * self.position
            self.position = 0
    
            # ثبت معامله
            self.trade_log.append({
                "type": "Sell",
                "date": timestamp,
                "price": price,
                "profit": profit,
                "stop_loss": self.stop_loss,
                "take_profit": self.take_profit
            })
    
            self.logger.debug(f"Executed Sell at {price} with profit {profit}")
    
        except Exception as e:
            self.logger.error(f"Error executing sell: {e}")

# =============================================================================
# BACKTEST ENGINE
# =============================================================================

class RealDataBacktestEngine:
    """موتور بک‌تست با داده‌های واقعی"""

    def __init__(self, config: BacktestConfig):
        self.config = config
        self.balance = config.initial_balance
        self.initial_balance = config.initial_balance
        self.trades: List[BacktestTrade] = []
        self.open_trades: List[BacktestTrade] = []
        self.logger = logging.getLogger(__name__)
        self.analyzer = MultiStrategyAnalyzer(initial_balance=config.initial_balance, reverse_strategy=config.reverse_strategy)
        self.strategy_methods = {
            "breakout_with_ema": self.analyzer.breakout_with_ema,
            "mean_reversion": self.analyzer.mean_reversion_strategy,
            "momentum": self.analyzer.momentum_strategy,
            "breakout": self.analyzer.breakout_strategy,
            "statistical_arbitrage": self.analyzer.statistical_arbitrage,
            "rsi_strategy": self.analyzer.rsi_strategy,
            "TenOCl": self.analyzer.TenOCl,
            "BWEMA": self.analyzer.BWEMA,
            "vip_strategy": self.analyzer.vip_strategy
        }

    def run_backtest(self) -> Dict:
        """اجرای بک‌تست"""
        try:
            market_data = self._load_data()
            if market_data is None or len(market_data) < 200:
                self.logger.error("Insufficient historical data")
                return {"error": "Insufficient historical data"}

            market_data = self.analyzer.calculate_technical_indicators(market_data)
            market_data = self.analyzer.filter_data_by_period(market_data, period=self.config.period)

            selected_strategy = self.config.strategy
            if selected_strategy not in self.strategy_methods:
                self.logger.error(f"Strategy '{selected_strategy}' is not recognized.")
                return {"error": f"Strategy '{selected_strategy}' is not recognized."}

            self.logger.info(f"Starting backtest with strategy: {selected_strategy} and {len(market_data)} data points")

            # فراخوانی متد مربوط به استراتژی انتخاب‌شده
            final_balance, total_return, trade_log, processed_data = self.strategy_methods[selected_strategy](market_data)

            self.balance = final_balance

            # تبدیل معاملات به مدل BacktestTrade
            for trade in trade_log:
                bt_trade = BacktestTrade(
                    entry_time=trade.get("date"),
                    exit_time=trade.get("date") if trade.get("type") == "Sell" else None,
                    symbol=self.config.symbol,
                    trade_type=trade.get("type"),
                    entry_price=trade.get("price", 0.0),
                    exit_price=trade.get("price", 0.0) if trade.get("type") == "Sell" else 0.0,
                    volume=trade.get("volume", 0.0),
                    stop_loss=trade.get("stop_loss", 0.0),
                    take_profit=trade.get("take_profit", 0.0),
                    profit=trade.get("profit", 0.0),
                    status="closed" if trade.get("type") == "Sell" else "open",
                    reason=""
                )
                self.trades.append(bt_trade)

            # ایجاد گزارش
            report = self._generate_report(processed_data)
            return report

        except Exception as e:
            self.logger.error(f"Backtest error: {e}")
            return {"error": str(e)}

    def _load_data(self) -> Optional[pd.DataFrame]:
        """بارگذاری داده‌ها"""
        try:
            data = self.analyzer.load_data(self.config.market, self.config.symbol, self.config.timeframe)
            self.logger.debug(f"Loaded data from {self.config.market} - {self.config.symbol}")
            return data
        except Exception as e:
            self.logger.error(f"Data loading error: {e}")
            return None

    def _generate_report(self, market_data: pd.DataFrame) -> Dict:
        """تولید گزارش"""
        try:
            if not self.trades:
                self.logger.warning("No trades executed during backtest.")
                return {
                    "summary": {"message": "No trades executed"},
                    "trades": []
                }

            final_balance = self.balance
            total_return = ((final_balance - self.initial_balance) / self.initial_balance) * 100

            profits = [t.profit for t in self.trades if t.profit > 0]
            losses = [abs(t.profit) for t in self.trades if t.profit < 0]

            win_rate = (len(profits) / len(self.trades)) * 100 if self.trades else 0
            avg_profit = sum(profits) / len(profits) if profits else 0
            avg_loss = sum(losses) / len(losses) if losses else 0
            profit_factor = (sum(profits) / sum(losses)) if sum(losses) > 0 else float('inf')
            max_drawdown = self._calculate_max_drawdown()
            sharpe_ratio = self._calculate_sharpe_ratio(market_data)

            report = {
                "summary": {
                    "strategy": self.config.strategy,
                    "period": self.config.period,
                    "market": self.config.market,
                    "symbol": self.config.symbol,
                    "timeframe": self.config.timeframe,
                    "initial_balance": self.config.initial_balance,
                    "final_balance": round(final_balance, 2),
                    "total_return_percent": round(total_return, 2),
                    "total_trades": len(self.trades),
                    "winning_trades": len(profits),
                    "losing_trades": len(losses),
                    "win_rate_percent": round(win_rate, 2),
                    "avg_profit": round(avg_profit, 2),
                    "avg_loss": round(avg_loss, 2),
                    "profit_factor": round(profit_factor, 2),
                    "max_drawdown_percent": round(max_drawdown, 2),
                    "sharpe_ratio": round(sharpe_ratio, 2),
                    "data_points": len(market_data)
                },
                "trades": [
                    {
                        "entry_time": t.entry_time.strftime("%Y-%m-%d %H:%M") if hasattr(t.entry_time, 'strftime') else str(t.entry_time),
                        "type": t.trade_type,
                        "entry_price": round(t.entry_price, 2),
                        "exit_price": round(t.exit_price, 2) if t.exit_price else None,
                        "profit": round(t.profit, 2) if t.profit else None,
                        "reason": t.reason
                    }
                    for t in self.trades[-20:]
                ]
            }

            self.logger.info("Report generated successfully.")
            return report

        except Exception as e:
            self.logger.error(f"Report generation failed: {e}")
            return {"error": f"Report generation failed: {e}"}

    def _calculate_max_drawdown(self) -> float:
        """محاسبه حداکثر افت"""
        equity_curve = self.initial_balance
        peak = equity_curve
        max_dd = 0

        for trade in self.trades:
            if trade.profit is not None:
                equity_curve += trade.profit
                if equity_curve > peak:
                    peak = equity_curve
                dd = (peak - equity_curve) / peak
                if dd > max_dd:
                    max_dd = dd

        return max_dd * 100

    def _calculate_sharpe_ratio(self, market_data: pd.DataFrame, risk_free_rate: float = 0.0) -> float:
        """محاسبه نسبت شارپ"""
        try:
            daily_returns = market_data['close'].pct_change().dropna()
            excess_returns = daily_returns - (risk_free_rate / 252)
            if excess_returns.std() == 0:
                return 0
            sharpe = (excess_returns.mean() / excess_returns.std()) * np.sqrt(252)
            return sharpe
        except Exception as e:
            self.logger.error(f"Sharpe ratio calculation failed: {e}")
            return 0

# =============================================================================
# API ENDPOINTS
# =============================================================================

@app.get("/", summary="صفحه اصلی")
async def root():
    return {
        "message": "Bitcoin Trading Bot API",
        "version": "1.0.0",
        "endpoints": {
            "health": "/health",
            "backtest": "/backtest",
            "backtest_status": "/backtest/status/{task_id}",
            "presets": "/backtest/presets",
            "docs": "/docs"
        }
    }

@app.get("/health", summary="بررسی سلامت سرویس")
async def health_check():
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat()
    }

@app.post("/backtest", response_model=BacktestResponse, summary="اجرای بک‌تست")
async def run_backtest(request: BacktestRequest, background_tasks: BackgroundTasks):
    """اجرای بک‌تست با استراتژی و دوره زمانی انتخاب شده"""
    
    config = BacktestConfig.from_model(request.config)
    
    def run_backtest_task(task_id: str):
        try:
            engine = RealDataBacktestEngine(config)
            result = engine.run_backtest()
            running_tasks[task_id] = {
                "status": "completed",
                "result": result,
                "completed_at": datetime.now().isoformat()
            }
        except Exception as e:
            running_tasks[task_id] = {
                "status": "failed",
                "error": str(e),
                "completed_at": datetime.now().isoformat()
            }
    
    if request.background:
        task_id = f"backtest_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        running_tasks[task_id] = {
            "status": "running",
            "started_at": datetime.now().isoformat()
        }
        
        background_tasks.add_task(run_backtest_task, task_id)
        
        return BacktestResponse(
            task_id=task_id,
            status="started",
            message="Backtest started in background"
        )
    else:
        try:
            engine = RealDataBacktestEngine(config)
            result = engine.run_backtest()
            return BacktestResponse(
                status="completed",
                message="Backtest completed successfully",
                results=result
            )
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

@app.get("/backtest/status/{task_id}", summary="وضعیت بک‌تست")
async def get_backtest_status(task_id: str):
    """دریافت وضعیت بک‌تست در حال اجرا"""
    if task_id not in running_tasks:
        raise HTTPException(status_code=404, detail="Task not found")
    
    return running_tasks[task_id]

@app.get("/backtest/presets", summary="تنظیمات از پیش تعریف شده")
async def get_backtest_presets():
    """دریافت تنظیمات از پیش تعریف شده برای بک‌تست"""
    return {
        "strategies": [
            "mean_reversion", "momentum", "breakout", "statistical_arbitrage", 
            "rsi_strategy", "TenOCl", "BWEMA", "vip_strategy"
        ],
        "periods": [
            {"value": "3_months", "label": "3 ماه"},
            {"value": "6_months", "label": "6 ماه"},
            {"value": "1_year", "label": "1 سال"}
        ],
        "markets": ["crypto", "forex"],
        "timeframes": ["H1", "H4", "D1"],
        "default_config": BacktestConfigModel().dict()
    }

@app.delete("/backtest/tasks", summary="پاک کردن وظایف تمام شده")
async def cleanup_completed_tasks():
    """پاک کردن وظایف تمام شده"""
    global running_tasks
    
    completed_tasks = [
        task_id for task_id, task in running_tasks.items()
        if task.get("status") in ["completed", "failed"]
    ]
    
    for task_id in completed_tasks:
        del running_tasks[task_id]
    
    return {
        "message": f"Cleaned up {len(completed_tasks)} completed tasks",
        "remaining_tasks": len(running_tasks)
    }

# Error handlers
@app.exception_handler(Exception)
async def general_exception_handler(request, exc):
    logger.error(f"Unhandled exception: {exc}")
    return {
        "error": "Internal server error",
        "detail": str(exc),
        "timestamp": datetime.now().isoformat()
    }

# =============================================================================
# COMPREHENSIVE BACKTEST FUNCTION
# =============================================================================

def comprehensive_backtest():
    """تست کامل تمام استراتژی‌ها"""
    print("🚀 Starting Comprehensive Backtest")
    
    # Test configurations
    test_configs = [
        {
            "strategy": "mean_reversion",
            "period": "6_months",
            "market": "crypto",
            "symbol": "BTCUSD"
        },
        {
            "strategy": "momentum", 
            "period": "3_months",
            "market": "crypto",
            "symbol": "BTCUSD"
        },
        {
            "strategy": "rsi_strategy",
            "period": "1_year",
            "market": "crypto", 
            "symbol": "BTCUSD"
        },
        {
            "strategy": "breakout_with_ema",
            "period": "1_year",
            "market": "crypto",
            "symbol": "BTCUSD"
        },
        {
            "strategy": "statistical_arbitrage",
            "period": "6_months",
            "market": "crypto",
            "symbol": "BTCUSD"
        },
        {
            "strategy": "TenOCl",
            "period": "3_months",
            "market": "crypto",
            "symbol": "BTCUSD"
        },
        {
            "strategy": "BWEMA",
            "period": "6_months",
            "market": "crypto",
            "symbol": "BTCUSD"
        },
        {
            "strategy": "vip_strategy",
            "period": "1_year",
            "market": "crypto",
            "symbol": "BTCUSD"
        }
    ]
    
    results = []
    
    for i, test_config in enumerate(test_configs, 1):
        print(f"\n📊 Test {i}/{len(test_configs)}: {test_config['strategy']}")
        
        try:
            # Create config
            config_model = BacktestConfigModel(
                strategy=test_config["strategy"],
                period=test_config["period"],
                market=test_config["market"],
                symbol=test_config["symbol"],
                initial_balance=10000.0
            )
            
            config = BacktestConfig.from_model(config_model)
            
            # Run backtest
            engine = RealDataBacktestEngine(config)
            result = engine.run_backtest()
            
            # Extract summary
            summary = result.get("summary", {})
            final_balance = summary.get("final_balance", 0.0)
            total_return = summary.get("total_return_percent", 0.0)
            total_trades = summary.get("total_trades", 0)
            
            print(f"   ✅ {test_config['strategy']}: {total_return:.2f}% return, {total_trades} trades")
            
            results.append({
                "strategy": test_config["strategy"],
                "period": test_config["period"],
                "final_balance": final_balance,
                "total_return": total_return,
                "trades": total_trades,
                "status": "SUCCESS"
            })
            
        except Exception as e:
            print(f"   ❌ {test_config['strategy']}: {str(e)}")
            results.append({
                "strategy": test_config["strategy"],
                "period": test_config["period"],
                "error": str(e),
                "status": "FAILED"
            })
    
    print(f"\n📈 Backtest Summary:")
    for result in results:
        if result["status"] == "SUCCESS":
            print(f"   {result['strategy']}: {result['total_return']:.2f}% ({result['trades']} trades)")
        else:
            print(f"   {result['strategy']}: FAILED - {result.get('error', 'Unknown error')}")
    
    return results

# =============================================================================
# MAIN FUNCTION
# =============================================================================

def main():
# Run comprehensive backtest
    comprehensive_backtest()
    
    # Start API server
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )
if __name__ == "__main__":
    main()