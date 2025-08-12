import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple, Any
import logging
from dataclasses import dataclass
from enum import Enum
import warnings
warnings.filterwarnings('ignore')

# MT5 connection for real data
try:
    import MetaTrader5 as mt5
    MT5_AVAILABLE = True
    print("✅ MetaTrader5 module imported successfully")
except ImportError:
    MT5_AVAILABLE = False
    print("❌ MetaTrader5 module not found. Please install: pip install MetaTrader5")

@dataclass
class BacktestConfig:
    """تنظیمات بک‌تست"""
    start_date: datetime = datetime(2023, 1, 1)
    end_date: datetime = datetime(2024, 1, 1)
    initial_balance: float = 10000.0
    symbol: str = "BTCUSD"  # Bitcoin symbol
    timeframe: str = "H1"
    commission: float = 0.05  # کاهش کمیسیون به 0.05% برای بهبود بازدهی
    spread: float = 30.0      # کاهش اسپرد به $30
    slippage: float = 25.0    # $25 slippage
    leverage: int = 10        # Lower leverage for crypto
    max_positions: int = 5    # افزایش حداکثر پوزیشن‌ها به منظور تنوع
    reverse_strategy: bool = False  # اضافه کردن پارامتر معکوس‌سازی

# MT5 Data Handler
class MT5DataHandler:
    """کلاس مدیریت داده‌های MT5"""
    
    def __init__(self):
        self.is_connected = False
        
    def connect_mt5(self) -> bool:
        """اتصال به MT5"""
        if not MT5_AVAILABLE:
            print("❌ MT5 module not available")
            return False
            
        try:
            if not mt5.initialize():
                print(f"❌ MT5 initialization failed: {mt5.last_error()}")
                return False
            
            account_info = mt5.account_info()
            if account_info is None:
                print("❌ Failed to get account info")
                return False
                
            print(f"✅ Connected to MT5 Account: {account_info.login}")
            print(f"   Server: {account_info.server}")
            print(f"   Balance: ${account_info.balance:,.2f}")
            
            self.is_connected = True
            return True
            
        except Exception as e:
            print(f"❌ MT5 connection error: {e}")
            return False
    
    def get_symbol_info(self, symbol: str) -> Optional[Dict]:
        """دریافت اطلاعات نماد"""
        if not self.is_connected:
            return None
            
        try:
            symbol_info = mt5.symbol_info(symbol)
            if symbol_info is None:
                print(f"❌ Symbol {symbol} not found")
                # Try alternative BTC symbols
                alternative_symbols = ["BTCUSD", "XBTUSD", "Bitcoin", "BTC", "BTCUSD.raw"]
                for alt_symbol in alternative_symbols:
                    symbol_info = mt5.symbol_info(alt_symbol)
                    if symbol_info is not None:
                        print(f"✅ Found alternative symbol: {alt_symbol}")
                        return {
                            'symbol': alt_symbol,
                            'point': symbol_info.point,
                            'digits': symbol_info.digits,
                            'spread': symbol_info.spread,
                            'trade_mode': symbol_info.trade_mode
                        }
                return None
            
            return {
                'symbol': symbol,
                'point': symbol_info.point,
                'digits': symbol_info.digits,
                'spread': symbol_info.spread,
                'trade_mode': symbol_info.trade_mode
            }
            
        except Exception as e:
            print(f"❌ Error getting symbol info: {e}")
            return None
    
    def get_historical_data(self, symbol: str, timeframe: str, start_date: datetime, 
                          end_date: datetime) -> Optional[pd.DataFrame]:
        """دریافت داده‌های تاریخی"""
        if not self.is_connected:
            print("❌ MT5 not connected")
            return None
        
        try:
            # Convert timeframe string to MT5 constant
            timeframe_map = {
                "M1": mt5.TIMEFRAME_M1,
                "M5": mt5.TIMEFRAME_M5,
                "M15": mt5.TIMEFRAME_M15,
                "M30": mt5.TIMEFRAME_M30,
                "H1": mt5.TIMEFRAME_H1,
                "H4": mt5.TIMEFRAME_H4,
                "D1": mt5.TIMEFRAME_D1
            }
            
            mt5_timeframe = timeframe_map.get(timeframe, mt5.TIMEFRAME_H1)
            
            print(f"📊 Fetching {symbol} data from {start_date} to {end_date} ({timeframe})")
            
            # Get rates
            rates = mt5.copy_rates_range(symbol, mt5_timeframe, start_date, end_date)
            
            if rates is None or len(rates) == 0:
                print(f"❌ No data received for {symbol}")
                return None
            
            # Convert to DataFrame
            df = pd.DataFrame(rates)
            df['time'] = pd.to_datetime(df['time'], unit='s')
            df.set_index('time', inplace=True)
            
            # Rename columns to match our format
            df = df.rename(columns={
                'open': 'open',
                'high': 'high', 
                'low': 'low',
                'close': 'close',
                'tick_volume': 'tick_volume'
            })
            
            print(f"✅ Received {len(df)} {timeframe} bars")
            print(f"   Date range: {df.index[0]} to {df.index[-1]}")
            print(f"   Price range: ${df['low'].min():,.2f} - ${df['high'].max():,.2f}")
            
            return df
            
        except Exception as e:
            print(f"❌ Error fetching historical data: {e}")
            return None
    
    def disconnect(self):
        """قطع اتصال از MT5"""
        if self.is_connected and MT5_AVAILABLE:
            mt5.shutdown()
            print("🔌 Disconnected from MT5")

# Enhanced Technical Indicators for Crypto
class CryptoTechnicalIndicators:
    @staticmethod
    def calculate_all_indicators(df: pd.DataFrame) -> pd.DataFrame:
        """محاسبه اندیکاتورهای مخصوص کریپتو"""
        try:
            df = df.copy()
            
            # Basic Moving Averages
            df['MA7'] = df['close'].rolling(window=7).mean()
            df['MA14'] = df['close'].rolling(window=14).mean()
            df['MA30'] = df['close'].rolling(window=30).mean()
            df['MA50'] = df['close'].rolling(window=50).mean()
            df['MA200'] = df['close'].rolling(window=200).mean()
            
            # EMA
            df['EMA12'] = df['close'].ewm(span=12, adjust=False).mean()
            df['EMA26'] = df['close'].ewm(span=26, adjust=False).mean()
            
            # RSI - important for crypto
            df['RSI'] = CryptoTechnicalIndicators.calculate_rsi(df['close'], 14)
            df['RSI_overbought'] = df['RSI'] > 70
            df['RSI_oversold'] = df['RSI'] < 30
            
            # MACD
            macd_data = CryptoTechnicalIndicators.calculate_macd(df['close'])
            df['MACD'] = macd_data['macd']
            df['MACD_signal'] = macd_data['signal']
            df['MACD_histogram'] = df['MACD'] - df['MACD_signal']
            
            # ATR - very important for volatile crypto
            df['ATR'] = CryptoTechnicalIndicators.calculate_atr(df, 14)
            df['ATR_percent'] = (df['ATR'] / df['close']) * 100
            
            # Bollinger Bands
            bb_data = CryptoTechnicalIndicators.calculate_bollinger_bands(df['close'], 20, 2)
            df['BB_upper'] = bb_data['upper']
            df['BB_lower'] = bb_data['lower']
            df['BB_middle'] = bb_data['middle']
            df['BB_width'] = (df['BB_upper'] - df['BB_lower']) / df['BB_middle']
            
            # Crypto-specific indicators
            df['price_change_24h'] = df['close'].pct_change(24) * 100  # 24h change
            df['volatility_7d'] = df['close'].rolling(168).std()  # 7-day volatility
            
            # Volume indicators
            if 'tick_volume' in df.columns:
                df['volume_ma'] = df['tick_volume'].rolling(20).mean()
                df['volume_ratio'] = df['tick_volume'] / df['volume_ma']
            
            # Support/Resistance levels
            df['support'] = df['low'].rolling(20).min()
            df['resistance'] = df['high'].rolling(20).max()
            
            return df.fillna(method='bfill').fillna(method='ffill')
            
        except Exception as e:
            print(f"❌ Error calculating crypto indicators: {e}")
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
    def calculate_macd(prices: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> Dict:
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
        high_close = np.abs(df['high'] - df['close'].shift())
        low_close = np.abs(df['low'] - df['close'].shift())
        true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        return true_range.rolling(window=period).mean()
    
    @staticmethod
    def calculate_bollinger_bands(prices: pd.Series, period: int = 20, std: float = 2) -> Dict:
        """محاسبه Bollinger Bands"""
        middle = prices.rolling(window=period).mean()
        std_dev = prices.rolling(window=period).std()
        upper = middle + (std_dev * std)
        lower = middle - (std_dev * std)
        return {'upper': upper, 'lower': lower, 'middle': middle}

# Crypto-specific Analysis
class CryptoMultiLayerAnalysis:
    """تحلیل چندلایه مخصوص کریپتو"""
    
    def __init__(self, reverse_strategy: bool = False):
        self.confidence_threshold = 0.35  # Higher threshold for crypto
        self.reverse_strategy = reverse_strategy
        self.logger = logging.getLogger(__name__)
    
    def analyze_crypto_trend(self, df: pd.DataFrame) -> tuple:
        """تحلیل ترند کریپتو"""
        try:
            # Bitcoin-specific trend analysis
            recent_data = df.tail(50)
            
            # Price momentum
            price_change_1d = (recent_data['close'].iloc[-1] / recent_data['close'].iloc[-24] - 1) * 100
            price_change_7d = (recent_data['close'].iloc[-1] / recent_data['close'].iloc[-168] - 1) * 100
            
            # Moving average trend
            ma_trend = 0
            if recent_data['close'].iloc[-1] > recent_data['MA50'].iloc[-1]:
                ma_trend += 0.3
            if recent_data['MA50'].iloc[-1] > recent_data['MA200'].iloc[-1]:
                ma_trend += 0.3
            
            # Volatility consideration
            volatility = recent_data['ATR_percent'].iloc[-1]
            if volatility > 5:  # High volatility
                confidence_adjustment = 0.8
            else:
                confidence_adjustment = 1.0
            
            # Determine trend
            if price_change_7d > 5 and ma_trend > 0.3:
                return "strong_uptrend", 0.8 * confidence_adjustment
            elif price_change_7d > 2:
                return "uptrend", 0.6 * confidence_adjustment
            elif price_change_7d < -5 and ma_trend < 0.3:
                return "strong_downtrend", 0.8 * confidence_adjustment
            elif price_change_7d < -2:
                return "downtrend", 0.6 * confidence_adjustment
            else:
                return "sideways", 0.4 * confidence_adjustment
                
        except Exception as e:
            self.logger.error(f"Crypto trend analysis error: {e}")
            return "unknown", 0
    
    def get_crypto_signal(self, df: pd.DataFrame) -> Optional[Dict]:
        """تولید سیگنال برای کریپتو"""
        try:
            if len(df) < 200:  # Need sufficient data
                return None
            
            latest = df.iloc[-1]
            recent = df.tail(50)
            
            # Trend analysis
            trend, trend_confidence = self.analyze_crypto_trend(df)
            
            # Technical signals
            signals = []
            
            # RSI Signal with Confirmation
            rsi = latest['RSI']
            previous_rsi = df['RSI'].iloc[-2]
            if rsi < 30 and previous_rsi >= 30:
                signals.append(('rsi_oversold', 0.5))
            elif rsi > 70 and previous_rsi <= 70:
                signals.append(('rsi_overbought', -0.5))
            
            # MACD Signal with Confirmation
            macd = latest['MACD']
            macd_signal = latest['MACD_signal']
            previous_macd = recent['MACD'].iloc[-2]
            previous_macd_signal = recent['MACD_signal'].iloc[-2]
            if macd > macd_signal and previous_macd <= previous_macd_signal:
                signals.append(('macd_bullish_cross', 0.4))
            elif macd < macd_signal and previous_macd >= previous_macd_signal:
                signals.append(('macd_bearish_cross', -0.4))
            
            # Bollinger Bands with Confirmation
            close = latest['close']
            bb_lower = latest['BB_lower']
            bb_upper = latest['BB_upper']
            bb_middle = latest['BB_middle']
            previous_close = df['close'].iloc[-2]
            if close < bb_lower and previous_close >= bb_lower:
                signals.append(('bb_oversold_middle', 0.3))
            elif close > bb_upper and previous_close <= bb_upper:
                signals.append(('bb_overbought_middle', -0.3))
            
            # Moving Average Signals with Confirmation
            ma50 = latest['MA50']
            ma200 = latest['MA200']
            previous_ma50 = df['MA50'].iloc[-2]
            previous_ma200 = df['MA200'].iloc[-2]
            if close > ma50 and ma50 > ma200 and previous_close <= previous_ma50:
                signals.append(('ma_bullish', 0.3))
            elif close < ma50 and ma50 < ma200 and previous_close >= previous_ma50:
                signals.append(('ma_bearish', -0.3))
            
            # Volume confirmation with high volume
            if 'volume_ratio' in df.columns and latest['volume_ratio'] > 1.5:
                signals.append(('high_volume', 0.2))
            
            # Calculate total score
            total_score = sum(score for _, score in signals)
            
            # Trend adjustment
            if trend in ["strong_uptrend", "uptrend"]:
                total_score += 0.3
            elif trend in ["strong_downtrend", "downtrend"]:
                total_score -= 0.3
            
            # Generate signal
            if self.reverse_strategy:
                total_score = -total_score  # معکوس‌سازی نمره سیگنال‌ها
            
            if total_score > self.confidence_threshold:
                signal_type = "sell"  # سیگنال خرید به فروش تبدیل می‌شود
                confidence = min(abs(total_score), 1.0)
            elif total_score < -self.confidence_threshold:
                signal_type = "buy"   # سیگنال فروش به خرید تبدیل می‌شود
                confidence = min(abs(total_score), 1.0)
            else:
                return None
            
            return {
                "signal": signal_type,
                "confidence": confidence,
                "trend": trend,
                "trend_confidence": trend_confidence,
                "total_score": total_score,
                "signals": signals,
                "market_data": {
                    "price": latest['close'],
                    "rsi": rsi,
                    "atr_percent": latest['ATR_percent'],
                    "bb_position": "upper" if close > bb_upper else 
                                  "lower" if close < bb_lower else "middle"
                }
            }
            
        except Exception as e:
            self.logger.error(f"Crypto signal generation error: {e}")
            return None

# Updated Backtest Engine for Real Data
class RealDataBacktestEngine:
    """موتور بک‌تست با داده‌های واقعی"""
    
    def __init__(self, config: BacktestConfig):
        self.config = config
        self.mt5_handler = MT5DataHandler()
        self.balance = config.initial_balance
        self.initial_balance = config.initial_balance
        self.trades = []
        self.open_trades = []
        self.logger = logging.getLogger(__name__)
        logging.basicConfig(level=logging.INFO)
        
    def run_backtest(self) -> Dict:
        """اجرای بک‌تست با داده‌های واقعی MT5"""
        try:
            # Connect to MT5
            if not self.mt5_handler.connect_mt5():
                return {"error": "Failed to connect to MT5"}
            
            # Get symbol info
            symbol_info = self.mt5_handler.get_symbol_info(self.config.symbol)
            if not symbol_info:
                return {"error": f"Symbol {self.config.symbol} not found"}
            
            actual_symbol = symbol_info['symbol']
            print(f"✅ Using symbol: {actual_symbol}")
            
            # Get historical data
            market_data = self.mt5_handler.get_historical_data(
                actual_symbol,
                self.config.timeframe,
                self.config.start_date,
                self.config.end_date
            )
            
            if market_data is None or len(market_data) < 200:
                return {"error": "Insufficient historical data"}
            
            # Calculate crypto indicators
            print("📊 Calculating crypto technical indicators...")
            market_data = CryptoTechnicalIndicators.calculate_all_indicators(market_data)
            
            # Initialize crypto analyzer with reverse_strategy
            analyzer = CryptoMultiLayerAnalysis(reverse_strategy=self.config.reverse_strategy)
            
            print(f"🚀 Starting backtest with {len(market_data)} data points")
            print(f"   Period: {market_data.index[0]} to {market_data.index[-1]}")
            print(f"   Initial Balance: ${self.balance:,.2f}")
            
            # Run backtest
            total_signals = 0
            
            for i in range(200, len(market_data)):  # Start after 200 periods for indicators
                current_data = market_data.iloc[:i+1]
                current_row = market_data.iloc[i]
                
                # Update open positions
                self._update_positions(current_row)
                
                # Generate signal
                signal_result = analyzer.get_crypto_signal(current_data)
                
                if signal_result and len(self.open_trades) < self.config.max_positions:
                    total_signals += 1
                    self._execute_trade(signal_result, current_row)
                
                # Progress update
                if (i - 200) % 1000 == 0:
                    progress = ((i - 200) / (len(market_data) - 200)) * 100
                    print(f"   Progress: {progress:.1f}% - Balance: ${self.balance:,.2f} - Signals: {total_signals}")
            
            # Close remaining positions
            final_row = market_data.iloc[-1]
            for trade in self.open_trades[:]:
                self._close_trade(trade, final_row['close'], "END_OF_TEST")
            
            # Disconnect MT5
            self.mt5_handler.disconnect()
            
            print(f"✅ Backtest completed!")
            print(f"   Final Balance: ${self.balance:,.2f}")
            print(f"   Total Signals Generated: {total_signals}")
            
            return self._generate_report(market_data)
            
        except Exception as e:
            self.logger.error(f"Backtest error: {e}")
            self.mt5_handler.disconnect()
            return {"error": str(e)}
    
    def _execute_trade(self, signal_result: Dict, current_row: pd.Series):
        """اجرای معامله"""
        try:
            signal = signal_result['signal']
            entry_price = current_row['close']
            
            # Apply spread for crypto
            if signal == 'buy':
                entry_price += self.config.spread / 10000  # تطبیق با مقیاس قیمت
            else:
                entry_price -= self.config.spread / 10000
            
            # Calculate position size based on ATR and 1% risk
            risk_amount = self.balance * 0.01  # ریسک 1% از موجودی05 in6 month
            atr = current_row['ATR']
            
            # Stop loss and take profit
            if signal == 'buy':
                stop_loss = entry_price - (2.5 * atr)
                take_profit = entry_price + (3 * atr)
            else:
                stop_loss = entry_price + (2.5 * atr)
                take_profit = entry_price - (3 * atr)
            
            stop_distance = abs(entry_price - stop_loss)
            if stop_distance == 0:
                stop_distance = current_row['close'] * 0.01  # فرضیه فاصله 1%
            
            position_size = risk_amount / stop_distance
            
            # محدود کردن حجم پوزیشن به 10٪ از موجودی
            position_size = min(position_size, self.balance * 0.1)
            
            # ایجاد معامله
            from dataclasses import dataclass
            
            @dataclass
            class BacktestTrade:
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
            
            new_trade = BacktestTrade(
                entry_time=current_row.name,
                symbol=self.config.symbol,
                trade_type=signal,
                entry_price=entry_price,
                volume=position_size,
                stop_loss=stop_loss,
                take_profit=take_profit
            )
            
            self.open_trades.append(new_trade)
            
            # کسر کمیسیون
            commission = position_size * self.config.commission / 100
            self.balance -= commission
            
        except Exception as e:
            self.logger.error(f"Trade execution error: {e}")
    
    def _update_positions(self, current_row: pd.Series):
        """بروزرسانی پوزیشن‌ها"""
        current_price = current_row['close']
        trades_to_close = []
        
        for trade in self.open_trades:
            should_close = False
            close_reason = ""
            
            # بررسی حد ضرر و حد سود
            if trade.trade_type == 'buy':
                if current_price <= trade.stop_loss:
                    should_close = True
                    close_reason = "SL"
                elif current_price >= trade.take_profit:
                    should_close = True
                    close_reason = "TP"
            else:
                if current_price >= trade.stop_loss:
                    should_close = True
                    close_reason = "SL"
                elif current_price <= trade.take_profit:
                    should_close = True
                    close_reason = "TP"
            
            # اضافه کردن معامله به لیست معاملات لازم برای بستن
            if should_close:
                self._close_trade(trade, current_price, close_reason)
                trades_to_close.append(trade)
        
        # حذف معاملات بسته شده از لیست معاملات باز
        for trade in trades_to_close:
            self.open_trades.remove(trade)
    
    def _close_trade(self, trade, exit_price: float, reason: str):
        """بستن معامله"""
        try:
            # Apply spread
            if trade.trade_type == 'buy':
                exit_price -= self.config.spread / 10000
            else:
                exit_price += self.config.spread / 10000
            
            # Calculate profit
            if trade.trade_type == 'buy':
                profit = (exit_price - trade.entry_price) * trade.volume
            else:
                profit = (trade.entry_price - exit_price) * trade.volume
            
            # کسر کمیسیون
            commission = trade.volume * self.config.commission / 100
            profit -= commission
            
            # به‌روزرسانی معامله
            trade.exit_price = exit_price
            trade.profit = profit
            trade.status = "closed"
            trade.reason = reason
            
            # به‌روزرسانی موجودی
            self.balance += profit
            
            # افزودن به معاملات بسته‌شده
            self.trades.append(trade)
            
        except Exception as e:
            self.logger.error(f"Trade closing error: {e}")
    
    def _generate_report(self, market_data: pd.DataFrame) -> Dict:
        """تولید گزارش"""
        try:
            if not self.trades:
                return {
                    "summary": {"message": "No trades executed"},
                    "error": "No trades to analyze"
                }
            
            final_balance = self.balance
            total_return = ((final_balance - self.initial_balance) / self.initial_balance) * 100
            
            profits = [t.profit for t in self.trades if t.profit > 0]
            losses = [abs(t.profit) for t in self.trades if t.profit < 0]
            
            win_rate = (len(profits) / len(self.trades)) * 100 if self.trades else 0
            avg_profit = sum(profits) / len(profits) if profits else 0
            avg_loss = sum(losses) / len(losses) if losses else 0
            profit_factor = (sum(profits) / sum(losses)) if sum(losses) > 0 else float('inf')
            max_drawdown = self._calculate_max_drawdown(market_data)
            sharpe_ratio = self._calculate_sharpe_ratio(market_data)
            
            return {
                "summary": {
                    "symbol": self.config.symbol,
                    "timeframe": self.config.timeframe,
                    "period": f"{self.config.start_date.date()} to {self.config.end_date.date()}",
                    "initial_balance": self.config.initial_balance,
                    "final_balance": final_balance,
                    "total_return_percent": round(total_return, 2),
                    "total_trades": len(self.trades),
                    "winning_trades": len(profits),
                    "losing_trades": len(losses),
                    "win_rate_percent": round(win_rate, 2),
                    "avg_profit": round(avg_profit, 2),
                    "avg_loss": round(avg_loss, 2),
                    "profit_factor": round(profit_factor, 2),
                    "max_drawdown": round(max_drawdown, 2),
                    "sharpe_ratio": round(sharpe_ratio, 2),
                    "data_points": len(market_data)
                },
                "trades": [
                    {
                        "entry_time": t.entry_time.strftime("%Y-%m-%d %H:%M"),
                        "type": t.trade_type,
                        "entry_price": round(t.entry_price, 2),
                        "exit_price": round(t.exit_price, 2),
                        "profit": round(t.profit, 2),
                        "reason": t.reason
                    }
                    for t in self.trades[-20:]  # Last 20 trades
                ]
            }
            
        except Exception as e:
            return {"error": f"Report generation failed: {e}"}
    
    def _calculate_max_drawdown(self, market_data: pd.DataFrame) -> float:
        """محاسبه حداکثر افت"""
        equity_curve = self.initial_balance
        peak = equity_curve
        max_dd = 0
        for trade in self.trades:
            equity_curve += trade.profit
            if equity_curve > peak:
                peak = equity_curve
            dd = (peak - equity_curve) / peak
            if dd > max_dd:
                max_dd = dd
        return max_dd * 100  # درصد
    
    def _calculate_sharpe_ratio(self, market_data: pd.DataFrame, risk_free_rate: float = 0.0) -> float:
        """محاسبه نسبت شارپ"""
        daily_returns = market_data['close'].pct_change().dropna()
        excess_returns = daily_returns - risk_free_rate / 252
        return (excess_returns.mean() / excess_returns.std()) * np.sqrt(252) if excess_returns.std() != 0 else 0

# Main Bitcoin Trading Bot
class BTCTradingBot:
    """ربات معاملاتی بیت‌کوین"""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        
    def run_btc_backtest(self, start_date: datetime = None, end_date: datetime = None, reverse_strategy: bool = False) -> Dict:
        """اجرای بک‌تست BTC با داده‌های واقعی MT5"""
        
        if start_date is None:
            start_date = datetime(2023, 1, 1)
        if end_date is None:
            end_date = datetime(2024, 1, 1)
        
        config = BacktestConfig(
            start_date=start_date,
            end_date=end_date,
            initial_balance=1000.0,  # ممکن است افزایش دهید برای دید بهتر
            symbol="BTCUSD",
            timeframe="H1",
            commission=0.05,  # کاهش کمیسیون به 0.05% برای بهبود بازدهی
            spread=30.0,     # کاهش اسپرد به $30
            leverage=10,
            max_positions=5,  # افزایش حداکثر پوزیشن‌ها
            reverse_strategy=reverse_strategy  # تنظیم معکوس‌سازی
        )
        
        print("🪙 Bitcoin Trading Bot - Real Data Backtest")
        print("=" * 60)
        
        engine = RealDataBacktestEngine(config)
        results = engine.run_backtest()
        
        if "error" not in results:
            self._display_results(results)
        else:
            print(f"❌ Backtest failed: {results['error']}")
        
        return results
    
    def _display_results(self, results: Dict):
        """نمایش نتایج"""
        try:
            summary = results["summary"]
            
            print("\n" + "=" * 60)
            print("🪙 BITCOIN BACKTEST RESULTS")
            print("=" * 60)
            
            print(f"\n📊 PERFORMANCE:")
            print(f"   Symbol: {summary['symbol']}")
            print(f"   Period: {summary['period']}")
            print(f"   Data Points: {summary['data_points']:,}")
            print(f"   Initial Balance: ${summary['initial_balance']:,.2f}")
            print(f"   Final Balance: ${summary['final_balance']:,.2f}")
            print(f"   Total Return: {summary['total_return_percent']:+.2f}%")
            
            print(f"\n📈 TRADING STATS:")
            print(f"   Total Trades: {summary['total_trades']}")
            print(f"   Win Rate: {summary['win_rate_percent']:.1f}%")
            print(f"   Average Profit: ${summary['avg_profit']:,.2f}")
            print(f"   Average Loss: ${summary['avg_loss']:,.2f}")
            print(f"   Profit Factor: {summary['profit_factor']:.2f}")
            print(f"   Max Drawdown: {summary['max_drawdown']:.2f}%")
            print(f"   Sharpe Ratio: {summary['sharpe_ratio']:.2f}")
            
            if results.get("trades"):
                print(f"\n📋 RECENT TRADES:")
                print(f"{'Time':<16} {'Type':<4} {'Entry':<12} {'Exit':<12} {'Profit':<10} {'Reason'}")
                print("-" * 70)
                
                for trade in results["trades"][-20:]:
                    time_str = trade["entry_time"][11:16]  # HH:MM
                    profit_str = f"${trade['profit']:+,.2f}"
                    print(f"{time_str:<16} {trade['type'].upper():<4} ${trade['entry_price']:>10,.2f} ${trade['exit_price']:>10,.2f} {profit_str:<10} {trade['reason'].upper()}")
            
            print("\n" + "=" * 60)
            
        except Exception as e:
            print(f"❌ Display error: {e}")

# Main execution function
def main():
    """تابع اصلی"""
    print("🤖 Advanced Bitcoin Trading Bot with MT5 Real Data")
    print("=" * 60)
    
    # Check MT5 availability
    if not MT5_AVAILABLE:
        print("❌ MetaTrader5 not available. Please install it:")
        print("   pip install MetaTrader5")
        return
    
    bot = BTCTradingBot()
    
    while True:
        print("\nSelect an option:")
        print("1. Run BTC Backtest (1 year)")
        print("2. Run BTC Backtest (6 months)")
        print("3. Run BTC Backtest (3 months)")
        print("4. Custom Period")
        print("5. Test MT5 Connection")
        print("6. Run Reversed Strategy Backtest")
        print("7. Exit")
        
        try:
            choice = input("\nEnter choice (1-7): ").strip()
            
            if choice == '1':
                # 1 year backtest
                start_date = datetime(2023, 1, 1)
                end_date = datetime(2024, 1, 1)
                bot.run_btc_backtest(start_date, end_date)
                
            elif choice == '2':
                # 6 months backtest
                end_date = datetime.now()
                start_date = end_date - timedelta(days=180)
                bot.run_btc_backtest(start_date, end_date)
                
            elif choice == '3':
                # 3 months backtest
                end_date = datetime.now()
                start_date = end_date - timedelta(days=90)
                bot.run_btc_backtest(start_date, end_date)
                
            elif choice == '4':
                # Custom period
                try:
                    print("\nCustom Period Configuration:")
                    start_year = int(input("Start year (e.g., 2023): "))
                    start_month = int(input("Start month (1-12): "))
                    start_day = int(input("Start day (1-31): "))
                    
                    duration_days = int(input("Duration in days: "))
                    
                    start_date = datetime(start_year, start_month, start_day)
                    end_date = start_date + timedelta(days=duration_days)
                    
                    bot.run_btc_backtest(start_date, end_date)
                    
                except ValueError as e:
                    print(f"❌ Invalid input: {e}")
                    
            elif choice == '5':
                # Test MT5 connection
                handler = MT5DataHandler()
                if handler.connect_mt5():
                    symbol_info = handler.get_symbol_info("BTCUSD")
                    if symbol_info:
                        print(f"✅ Symbol info: {symbol_info}")
                    else:
                        print("❌ Could not get BTC symbol info")
                    handler.disconnect()
                else:
                    print("❌ Connection failed")
                    
            elif choice == '6':
                # Run reversed strategy backtest
                print("\nRunning Reversed Strategy Backtest:")
                print("The strategy will invert buy/sell signals.")
                confirm = input("Do you want to proceed? (y/n): ").strip().lower()
                if confirm == 'y':
                    start_date = datetime(2023, 1, 1)
                    end_date = datetime(2024, 1, 1)
                    bot.run_btc_backtest(start_date, end_date, reverse_strategy=True)
                else:
                    print("Operation cancelled.")
                    
            elif choice == '7':
                print("👋 Thank you for using Bitcoin Trading Bot!")
                break
                
            else:
                print("❌ Invalid choice. Please select 1-7.")
                
        except KeyboardInterrupt:
            print("\n\n👋 Exiting...")
            break
        except Exception as e:
            print(f"❌ Error: {e}")

if __name__ == "__main__":
    main()
این کد را به fastapi تبدیل کن
استراتژی های  این را هم اضافه کن
به کد بالا
# from fastapi import FastAPI, HTTPException, BackgroundTasks
# from pydantic import BaseModel, Field, validator
# from typing import List, Dict, Any, Optional
# import pandas as pd
# import numpy as np
# import logging
# import os
# import ccxt
# import requests
# import time
# from concurrent.futures import ThreadPoolExecutor
# from datetime import datetime
# from fastapi.middleware.cors import CORSMiddleware

# # ایجاد برنامه FastAPI
# app = FastAPI()

# # افزودن تنظیمات CORS
# app.add_middleware(
#     CORSMiddleware,
#     allow_origins=[
#         "http://localhost:3000",    # Next.js default port
#         "http://127.0.0.1:3000",   # Localhost Next.js
#     ],
#     allow_credentials=True,
#     allow_methods=["*"],  # یا لیست متدهای مجاز مانند ["POST"]
#     allow_headers=["*"],  # یا لیست هدرهای مجاز
# )
# # Enhanced Pydantic model for strategy parameters
# class StrategyParams(BaseModel):
#     initial_balance: float = Field(1000.0, gt=0, description="Initial balance for backtesting")
#     risk_percent: float = Field(1.0, gt=0, le=100, description="Risk percentage per trade")
#     leverage: float = Field(1.0, gt=0, le=100, description="Leverage multiplier")
#     market: str = Field(..., description="Market type (crypto/forex)")
#     symbol: str = Field(..., description="Trading pair symbol")
#     timeframe: str = Field(..., description="Time interval")
#     strategy: str = Field(..., description="Strategy name")
    
    
#     @validator('strategy')
#     def validate_strategy(cls, v):
#         valid_strategies = ["mean_reversion", "momentum","rsi_strategy","breakout","statistical_arbitrage","BreakoutWithEMA","TenOCl"]
#         if v not in valid_strategies:
#             raise ValueError(f'Strategy must be one of {valid_strategies}')
#         return v





# # تعریف کلاس استراتژی
# class MultiStrategyAnalyzer:
#     def __init__(self, initial_balance=1000):
#         self.short_ema_period = 20
#         self.long_ema_period = 50
#         self.atr_multiplier = 1
#         self.initial_balance = initial_balance
#         self.balance = initial_balance
#         self.position = 0
#         self.stop_loss = 0
#         self.trade_log = []
#         self.base_dir = 'market_data'
#         os.makedirs(self.base_dir, exist_ok=True)

#     def load_data(self,market,symbol,timeframe):
#         try:
#             file_path = os.path.join(self.base_dir, market, symbol, timeframe)
#             if not os.path.exists(file_path):
#                 raise FileNotFoundError(f"File not found: {file_path}")
#             data = pd.read_csv(file_path, parse_dates=['timestamp'], dayfirst=True)
#             if 'timestamp' not in data.columns or 'close' not in data.columns:
#                 raise ValueError("The data file must include 'timestamp' and 'close' columns")
#             data['timestamp'] = pd.to_datetime(data['timestamp'], errors='coerce')
#             data['volume'] = data.get('volume', 0)
#             return data
#         except Exception as e:
#             raise HTTPException(status_code=400, detail=str(e))

#     def calculate_atr(self, data, period=14):
#         high_low = data['high'] - data['low']
#         high_close = (data['high'] - data['close'].shift()).abs()
#         low_close = (data['low'] - data['close'].shift()).abs()
#         true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
#         atr = true_range.rolling(window=period).mean()
#         return atr

#     def calculate_ema(self, data, period):
#         return data['close'].ewm(span=period, adjust=False).mean()

#     def calculate_performance(self, final_balance):
#         total_return = (final_balance - self.initial_balance) / self.initial_balance * 100
#         return total_return

#     def breakout_with_ema(self, data):
#         data['short_ema'] = self.calculate_ema(data, self.short_ema_period)
#         data['long_ema'] = self.calculate_ema(data, self.long_ema_period)
#         atr = self.calculate_atr(data)
#         data['atr'] = atr
#         data['buy_signal'] = (data['short_ema'] > data['long_ema']) & (data['close'] > data['close'].shift(1))
#         data['sell_signal'] = (data['short_ema'] < data['long_ema']) & (data['close'] < data['close'].shift(1))

#         for i in range(1, len(data)):
#             current_price = data['close'][i]

#             if data['buy_signal'][i] and self.balance > 0:
#                 position_size = self.balance / current_price
#                 self.position = position_size
#                 self.stop_loss = current_price - atr[i] * self.atr_multiplier
#                 self.balance = 0
#                 self.trade_log.append({'type': 'Buy', 'date': data['timestamp'][i], 'price': current_price})

#             if data['sell_signal'][i] and self.position > 0:
#                 sell_value = self.position * current_price
#                 self.balance = sell_value
#                 self.position = 0
#                 self.trade_log.append({'type': 'Sell', 'date': data['timestamp'][i], 'price': current_price})

#             if self.position > 0 and current_price < self.stop_loss:
#                 sell_value = self.position * current_price
#                 self.balance = sell_value
#                 self.position = 0
#                 self.trade_log.append({'type': 'Sell (Stop Loss)', 'date': data['timestamp'][i], 'price': current_price})

#         final_balance = self.balance + self.position * current_price
#         total_return = self.calculate_performance(final_balance)

#         return final_balance, total_return, self.trade_log, data
    
#     def calculate_technical_indicators(self):
#         """
#         Calculate key technical indicators
        
#         Returns:
#             DataFrame with added technical indicators
#         """
#         df = self.data.copy()
        
#         # ATR for volatility
#         df['TR'] = np.maximum(
#             df['high'] - df['low'], 
#             np.abs(df['high'] - df['close'].shift(1)),
#             np.abs(df['low'] - df['close'].shift(1))
#         )
#         df['ATR'] = df['TR'].rolling(window=14).mean()
        
#         # Moving Averages
#         df['MA20'] = df['close'].rolling(window=20).mean()
#         df['MA50'] = df['close'].rolling(window=50).mean()
        
#         # RSI
#         delta = df['close'].diff()
#         gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
#         loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
#         rs = gain / loss
#         df['RSI'] = 100 - (100 / (1 + rs))
        
#         return df

#     def breakout_strategy(self):
#         """
#         Breakout Trading Strategy
        
#         Buy when price breaks above recent high
#         Sell when price breaks below recent low
#         """
#         df = self.calculate_technical_indicators()
#         df['Breakout_Signal'] = 0
        
#         # 20-day breakout
#         df['HH'] = df['high'].rolling(window=20).max()
#         df['LL'] = df['low'].rolling(window=20).min()
        
#         # Buy signal: Price breaks above recent high
#         df.loc[(df['close'] > df['HH'].shift(1)) & (df['close'].shift(1) <= df['HH'].shift(1)), 'Breakout_Signal'] = 1
        
#         # Sell signal: Price breaks below recent low
#         df.loc[(df['close'] < df['LL'].shift(1)) & (df['close'].shift(1) >= df['LL'].shift(1)), 'Breakout_Signal'] = -1
        
#         return final_balance, total_return, self.trade_log, data

#     def mean_reversion_strategy(self):
#         """
#         Mean Reversion Strategy
        
#         Buy when price is significantly below moving average
#         Sell when price is significantly above moving average
#         """
#         df = self.calculate_technical_indicators()
#         df['MeanRev_Signal'] = 0
        
#         # Z-score of deviation from moving average
#         df['Price_MA_Diff'] = df['close'] - df['MA20']
#         df['Z_Score'] = (df['Price_MA_Diff'] - df['Price_MA_Diff'].rolling(window=20).mean()) / \
#                         df['Price_MA_Diff'].rolling(window=20).std()
        
#         # Buy when significantly below mean (z-score < -1.5)
#         df.loc[df['Z_Score'] < -1.5, 'MeanRev_Signal'] = 1
        
#         # Sell when significantly above mean (z-score > 1.5)
#         df.loc[df['Z_Score'] > 1.5, 'MeanRev_Signal'] = -1
        
#         return final_balance, total_return, self.trade_log, data

#     def momentum_strategy(self):
#         """
#         Momentum-Based Strategy
        
#         Buy when momentum is strong (RSI + Price Momentum)
#         Sell when momentum reverses
#         """
#         df = self.calculate_technical_indicators()
#         df['Momentum_Signal'] = 0
        
#         # Calculate momentum
#         df['Price_Momentum'] = df['close'].pct_change(periods=20)
        
#         # Buy when RSI is low and momentum is positive
#         df.loc[(df['RSI'] < 30) & (df['Price_Momentum'] > 0), 'Momentum_Signal'] = 1
        
#         # Sell when RSI is high and momentum is negative
#         df.loc[(df['RSI'] > 70) & (df['Price_Momentum'] < 0), 'Momentum_Signal'] = -1
        
#         return final_balance, total_return, self.trade_log, df

#     def statistical_arbitrage(self):
#         """
#         Statistical Arbitrage Strategy
        
#         Requires multiple symbols to compare
#         Assumes two highly correlated assets
#         """
#         # This is a simplified version - in practice, you'd need multiple symbols
#         df = self.calculate_technical_indicators()
#         df['StatArb_Signal'] = 0
        
#         # Calculate spread between moving averages
#         df['MA_Spread'] = df['MA20'] - df['MA50']
        
#         # Z-score of spread
#         df['Spread_Z_Score'] = (df['MA_Spread'] - df['MA_Spread'].rolling(window=20).mean()) / \
#                                 df['MA_Spread'].rolling(window=20).std()
        
#         # Trade when spread is extreme
#         df.loc[df['Spread_Z_Score'] > 2, 'StatArb_Signal'] = -1
#         df.loc[df['Spread_Z_Score'] < -2, 'StatArb_Signal'] = 1
        
#         return self.final_balance, self.total_return, self.trade_log, df
# #this function calculate result of stategy if your History calculated from history function.
#     def TenOCl(self):
#         Result={"Cumulative Profit":0,"Num Of Positions":0,"Num Of Buy":0,"Num Of Sell":0,"Num Of Inconclusive Night":0}
#         for t in range(len(data)):
#             if data.iloc[t,-1]!="None":
#                 Result["Cumulative Profit"]=Result["Cumulative Profit"]+data.iloc[t,-1]
                
#             if data.iloc[t,2]=="No Trade Action":
#                 Result["Num Of Inconclusive Night"]+=1
#             else:
#                 if data.iloc[t,2]=="Buy" :
#                     Result["Num Of Buy"]+=1
#                     Result["Num Of Positions"]+=1
#                 if data.iloc[t,2]=="Sell" :
#                     Result["Num Of Sell"]+=1
#                     Result["Num Of Positions"]+=1

#         print(2*"\n"+8*">"+" Result of this Trade stategy is as folows: "+8*"<"+1*"\n")
#         print("Cumulative Profit: ",Result["Cumulative Profit"])
#         print("Num Of Positions: ",Result["Num Of Positions"])
#         print("Num Of Buy: ",Result["Num Of Buy"])
#         print("Num Of Sell: ",Result["Num Of Sell"])
#         print("Num Of Inconclusive Night: ",Result["Num Of Inconclusive Night"])
#         return Result

#     #this function store result of 22:00 strategy if the data has certain architectur (DOHLC)
#     def history(historical_data,triger_bip,sl_bip,cndl_num,stop_monitoring_time):
#         print("\nBack trader calculation is runing... ")
#         print(">>>>>>>>>>>>Please wait<<<<<<<<<<<<<<")
#         tlist = []
#         for h in range(int(stop_monitoring_time.split(":")[0]),int(stop_monitoring_time.split(":")[0])+4):
#             for m in range(12):
#                 if (m<=1)and(h>=10):
#                     tlist.append(str(h)+":0"+str(5*m))
#                 if (m>1)and(h>=10):
#                     tlist.append(str(h)+":"+str(5*m))
#                 if (m<=1)and(h<10):
#                     tlist.append("0"+str(h)+":0"+str(5*m))
#                 if (m>1)and(h<10):
#                     tlist.append("0"+str(h)+":"+str(5*m))
#         History={"Date":[],"Ref(Close)":[],"Type":[],"Open Time":[],"open position at":[],"Close Time":[],"close position at":[],"Win":[],"Profit":[]}
#         for i in tqdm(range(len(historical_data))):#searching in days:
#             if(historical_data.index[i].split(" ")[1]=='22:00')and((i+cndl_num<len(historical_data))):
#                 flag=1
#                 ref = historical_data.loc[historical_data.index[i]]['C']
#                 History["Date"].append(historical_data.index[i])
#                 History["Ref(Close)"].append(ref)
#                 up_bound = historical_data.loc[historical_data.index[i]]['C']+triger_bip
#                 low_bound = historical_data.loc[historical_data.index[i]]['C']-triger_bip
#                 for j in range(i+1,i+cndl_num):#searching for position after 10 pm
#                     if((historical_data.loc[historical_data.index[j]]['H']>up_bound)and(historical_data.loc[historical_data.index[j]]['L']>low_bound)and(flag)): #Sell position trigered
#                         History["Type"].append("Sell")
#                         History["Open Time"].append(historical_data.index[j])
#                         History["open position at"].append(up_bound)
#                         flag=0
#                         for k in range(j+1,j+cndl_num):#searching for close condition until 8 am
#                             if(historical_data.index[k].split(" ")[1] in tlist): #position close at 8 am 
#                                 History["close position at"].append(historical_data.loc[historical_data.index[k]]['C'])
#                                 History["Profit"].append(up_bound-historical_data.loc[historical_data.index[k]]['C'])
#                                 History["Close Time"].append(historical_data.index[k])
#                                 History["Win"].append(0)
#                                 break
#                             if((historical_data.loc[historical_data.index[k]]['L']<=ref)and(historical_data.loc[historical_data.index[k]]['H']<up_bound+sl_bip)):#Tp tirgered
#                                 History["close position at"].append(ref)
#                                 History["Profit"].append(triger_bip)
#                                 History["Close Time"].append(historical_data.index[k])
#                                 History["Win"].append(1)
#                                 break
#                             if((historical_data.loc[historical_data.index[k]]['L']>ref)and(historical_data.loc[historical_data.index[k]]['H']>=up_bound+sl_bip)):#Sl trigered
#                                 History["close position at"].append(up_bound+sl_bip)
#                                 History["Profit"].append(sl_bip*(-1))
#                                 History["Close Time"].append(historical_data.index[k])
#                                 History["Win"].append(0)
#                                 break
#                             if((historical_data.loc[historical_data.index[k]]['L']<ref)and(historical_data.loc[historical_data.index[k]]['H']>=up_bound+sl_bip)):#large shadow effected analytics
#                                 History["close position at"].append(historical_data.loc[historical_data.index[k]]['C'])
#                                 History["Profit"].append(up_bound-historical_data.loc[historical_data.index[k]]['C'])
#                                 History["Close Time"].append(historical_data.index[k])
#                                 History["Win"].append(0)
#                                 break
#                             if(k>=j+cndl_num-1):
#                                 History["close position at"].append(historical_data.loc[historical_data.index[k]]['C'])
#                                 History["Profit"].append(up_bound-historical_data.loc[historical_data.index[k]]['C'])
#                                 History["Close Time"].append(historical_data.index[k])
#                                 History["Win"].append(0)
                                
                                
#                     if((historical_data.loc[historical_data.index[j]]['H']<up_bound)and(historical_data.loc[historical_data.index[j]]['L']<low_bound)and(flag)): #Buy position trigered
#                         History["Type"].append("Buy")
#                         History["Open Time"].append(historical_data.index[j])
#                         History["open position at"].append(low_bound)
#                         flag=0
#                         for k in range(j+1,j+cndl_num):#searching for close condition until 8 am
#                             if(historical_data.index[k].split(" ")[1] in tlist): #position close at 8 am 
#                                 History["close position at"].append(historical_data.loc[historical_data.index[k]]['C'])
#                                 History["Profit"].append(historical_data.loc[historical_data.index[k]]['C']-low_bound)
#                                 History["Close Time"].append(historical_data.index[k])
#                                 History["Win"].append(0)
#                                 break
#                             if((historical_data.loc[historical_data.index[k]]['H']>=ref)and(historical_data.loc[historical_data.index[k]]['L']>low_bound-sl_bip)):#Tp tirgered
#                                 History["close position at"].append(ref)
#                                 History["Profit"].append(triger_bip)
#                                 History["Close Time"].append(historical_data.index[k])
#                                 History["Win"].append(1)
#                                 break
#                             if((historical_data.loc[historical_data.index[k]]['H']<ref)and(historical_data.loc[historical_data.index[k]]['L']<=low_bound-sl_bip)):#Sl trigered
#                                 History["close position at"].append(low_bound-sl_bip)
#                                 History["Profit"].append(sl_bip*(-1))
#                                 History["Close Time"].append(historical_data.index[k])
#                                 History["Win"].append(0)
#                                 break
#                             if((historical_data.loc[historical_data.index[k]]['H']>ref)and(historical_data.loc[historical_data.index[k]]['L']<=low_bound-sl_bip)):#large shadow effected analytics
#                                 History["close position at"].append(historical_data.loc[historical_data.index[k]]['C'])
#                                 History["Profit"].append(historical_data.loc[historical_data.index[k]]['C']-low_bound)
#                                 History["Close Time"].append(historical_data.index[k])
#                                 History["Win"].append(0)
#                                 break
#                             if(k>=j+cndl_num-1):
#                                 History["close position at"].append(historical_data.loc[historical_data.index[k]]['C'])
#                                 History["Profit"].append(historical_data.loc[historical_data.index[k]]['C']-low_bound)
#                                 History["Close Time"].append(historical_data.index[k])
#                                 History["Win"].append(0)
        
#                     if((historical_data.loc[historical_data.index[j]]['H']>up_bound)and(historical_data.loc[historical_data.index[j]]['L']<low_bound)and(flag)): #large effected analytics at first
#                         History["Type"].append("No Trade Action")
#                         flag=0
#                         History["open position at"].append("None")
#                         History["close position at"].append("None")
#                         History["Profit"].append("None")
#                         History["Close Time"].append("None")
#                         History["Open Time"].append("None")
#                         History["Win"].append(0)
#                         break
#                     if((flag)and(j>=i+cndl_num-1)):
#                         History["Type"].append("No Trade Action")
#                         flag=0
#                         History["open position at"].append("None")
#                         History["close position at"].append("None")
#                         History["Profit"].append("None")
#                         History["Close Time"].append("None")
#                         History["Open Time"].append("None")
#                         History["Win"].append(0)

#         return self.final_balance, self.total_return, self.trade_log, df


# class fetchData():
#     def __init__(self):
        
#         # Binance API Connection for Crypto
#         self.exchange = ccxt.binance({
#             'rateLimit': 1200,
#             'enableRateLimit': True,
#         })

#         # Alpha Vantage API Key for Forex
#         self.alpha_vantage_key = '9FYDAV4ZA53MXYB6'
#         self.alpha_vantage_url = 'https://www.alphavantage.co/query'

#         # Directory for saving data
#         self.base_dir = 'market_data'
#         os.makedirs(self.base_dir, exist_ok=True)

#     # Function to fetch Crypto Data
#     def fetch_crypto_data(self,symbol, timeframe='1d', since=None):
#         data = []
#         while True:
#             try:
#                 ohlcv = self.exchange.fetch_ohlcv(symbol, timeframe, since=since, limit=1000)
#                 if not ohlcv:
#                     break
#                 since = ohlcv[-1][0] + 1
#                 data.extend(ohlcv)
#                 time.sleep(self.exchange.rateLimit / 1000)
#             except Exception as e:
#                 print(f"Error fetching crypto data for {symbol}: {e}")
#                 break
#         df = pd.DataFrame(data, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
#         df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
#         return df

#     # Function to fetch Forex Data
#     def fetch_forex_data(self,symbol, interval):
#         params = {
#             'function': 'FX_INTRADAY' if interval != '1d' else 'FX_DAILY',
#             'from_symbol': symbol.split('/')[0],
#             'to_symbol': symbol.split('/')[1],
#             'interval': interval if interval != '1d' else None,
#             'apikey': self.alpha_vantage_key,
#             'outputsize': 'full'
#         }
#         response = requests.get(self.alpha_vantage_url, params=params)
#         data = response.json()
#         key = "Time Series FX (Daily)" if interval == '1d' else f"Time Series FX ({interval})"
#         if key in data:
#             df = pd.DataFrame.from_dict(data[key], orient='index')
#             df.rename(columns={
#                 '1. open': 'open',
#                 '2. high': 'high',
#                 '3. low': 'low',
#                 '4. close': 'close',
#                 '5. volume': 'volume'
#             }, inplace=True)
#             df.index = pd.to_datetime(df.index)
#             df.reset_index(inplace=True)
#             df.rename(columns={'index': 'timestamp'}, inplace=True)
#             return df.sort_values(by='timestamp')
            
#         else:
#             print(f"Error fetching forex data for {symbol}: {data}")
#             return pd.DataFrame()

#     # Save data to appropriate files
#     def save_data(self,df, market, symbol, timeframe):
#         symbol_name = symbol.replace('/', '_').lower()
#         market_dir = os.path.join(self.base_dir, market, symbol_name, timeframe)
#         os.makedirs(market_dir, exist_ok=True)
#         file_name = f"{symbol_name}_{timeframe}.csv"
#         file_path = os.path.join(market_dir, file_name)
#         df.to_csv(file_path, index=False)
#         print(f"Data for {symbol} ({timeframe}) saved to {file_path}.")

#     # Function to fetch and update existing data
#     def fetch_and_update_data(self,market, symbol, timeframe):
#         symbol_name = symbol.replace('/', '_').lower()
#         file_path = os.path.join(self.base_dir, market, symbol_name, timeframe, f"{symbol_name}_{timeframe}.csv")

#         # Check if file exists and get last timestamp
#         since = None
#         if os.path.exists(file_path):
#             existing_data = pd.read_csv(file_path)
#             if not existing_data.empty:
#                 last_timestamp = existing_data['timestamp'].max()
#                 print(f"Last timestamp for {symbol} ({timeframe}): {last_timestamp}")
#                 since = pd.to_datetime(last_timestamp).timestamp() * 1000 + 1  # Convert to milliseconds

#         # Fetch new data only
#         if market == 'crypto':
#             print(f"Updating crypto data for {symbol} ({timeframe})...")
#             new_data = self.fetch_crypto_data(symbol, timeframe, since=int(since) if since else None)
#         elif market == 'forex':
#             print(f"Updating forex data for {symbol} ({timeframe})...")
#             new_data = self.fetch_forex_data(symbol, interval=timeframe)
#         else:
#             return

#         # Combine and save
#         if os.path.exists(file_path):
#             combined_data = pd.concat([existing_data, new_data]).drop_duplicates(subset=['timestamp']).reset_index(drop=True)
#         else:
#             combined_data = new_data
#         fetchData.save_data(combined_data, market, symbol, timeframe)

#     # Worker function for multi-threading
#     def worker(market, symbol, timeframe):
#         try:
#             fetchData.fetch_and_update_data(market, symbol, timeframe)
#         except Exception as e:
#             print(f"Error in worker for {market} {symbol} ({timeframe}): {e}")

#     # Fetch and Save Data for All Markets with Multi-threading
#     def save_market_data_multithreaded():
#         timeframes_crypto = ['1d', '1h', '5m']
#         timeframes_forex = ['1d', '60min', '5min']

#         tasks = []

#         with ThreadPoolExecutor(max_workers=10) as executor:
#             # List of Crypto Symbols
#             crypto_symbols = ['BTC/USDT', 'ETH/USDT', 'BNB/USDT', 'XRP/USDT', 'SOL/USDT']

#             # List of Forex Pairs
#             forex_pairs = ['EUR/USD', 'GBP/USD', 'USD/JPY', 'AUD/USD', 'USD/CAD','AUX/USD']
            
#             # Crypto Data
#             for symbol in crypto_symbols:
#                 for timeframe in timeframes_crypto:
#                     tasks.append(executor.submit(fetchData.worker, 'crypto', symbol, timeframe))

#             # Forex Data
#             for pair in forex_pairs:
#                 for timeframe in timeframes_forex:
#                     tasks.append(executor.submit(fetchData.worker, 'forex', pair, timeframe))

#             for task in tasks:
#                 task.result()

# @app.post('/fetch_data')
# async def fetch_data():
#     fetchData.save_market_data_multithreaded()
#     return{"message":"fetch data is sucssesfully"}
# @app.post("/run_strategy")
# async def run_strategy(params: StrategyParams):
#     try:
#         # Validate inputs
#         symbol_name = params.symbol.replace('/', '_').lower()
#         file_path = f'./market_data/{params.market}/{symbol_name}/{params.timeframe}/{symbol_name}_{params.timeframe}.csv'

#         # Initialize analyzer and load data
#         trader = MultiStrategyAnalyzer(initial_balance=params.initial_balance)
#         data = trader.load_data(params.market, params.symbol, params.timeframe)

#         # Check strategy and execute
#         if params.strategy == "breakout_with_ema":
#             final_balance, total_return, trade_log, processed_data = trader.breakout_with_ema(data)
#         elif params.strategy == "mean_reversion":
#             final_balance, total_return, trade_log, processed_data = trader.mean_reversion_strategy()
#         elif params.strategy == "momentum":
#             final_balance, total_return, trade_log, processed_data = trader.momentum_strategy()
#         elif params.strategy == "statistical_arbitrage":
#             final_balance, total_return, trade_log, processed_data = trader.statistical_arbitrage()
#         elif params.strategy == "TenOCl":
#             results = trader.TenOCl()
#             return {"results": results}  # Special handling for TenOCl
#         else:
#             raise HTTPException(status_code=400, detail="Unsupported strategy.")

#         # Convert processed data to JSON-compatible format
#         processed_data = processed_data.fillna("").to_dict(orient="records")
#         for record in processed_data:
#             if 'timestamp' in record:
#                 record['timestamp'] = str(record['timestamp'])  # Ensure datetime is serialized correctly

#         # Return strategy results
#         return {
#             "final_balance": final_balance,
#             "total_return": total_return,
#             "trade_log": trade_log,
#             "results": {"equity_curve": processed_data}
#         }

#     except FileNotFoundError as e:
#         raise HTTPException(status_code=404, detail=f"Market data file not found: {e}")
#     except ValueError as e:
#         raise HTTPException(status_code=400, detail=f"Value error: {e}")
#     except Exception as e:
#         logging.error(f"Unexpected error: {e}")
#         raise HTTPException(status_code=500, detail="An unexpected error occurred while running the strategy.")

from fastapi import FastAPI, HTTPException, BackgroundTasks
from pydantic import BaseModel, Field, validator
from typing import List, Dict, Any, Optional
import pandas as pd
import numpy as np
import logging
import os
import ccxt
import requests
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from fastapi.middleware.cors import CORSMiddleware
import time
# Initialize FastAPI app
app = FastAPI()

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", " http://31.214.251.142:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Strategy parameters model
class StrategyParams(BaseModel):
    initial_balance: float = Field(1000.0, gt=0, description="Initial balance for backtesting")
    risk_percent: float = Field(1.0, gt=0, le=100, description="Risk percentage per trade")
    leverage: float = Field(1.0, gt=0, le=100, description="Leverage multiplier")
    market: str = Field(..., description="Market type (crypto/forex)")
    symbol: str = Field(..., description="Trading pair symbol")
    timeframe: str = Field(..., description="Time interval")
    strategy: str = Field(..., description="Strategy name")

    @validator("strategy")
    def validate_strategy(cls, v):
        valid_strategies = [
            "mean_reversion", "momentum", "rsi_strategy", "breakout",
            "statistical_arbitrage", "BWEMA", "TenOCl"
        ]
        if v not in valid_strategies:
            raise ValueError(f"Strategy must be one of {valid_strategies}")
        return v


# Multi-strategy analyzer
class MultiStrategyAnalyzer:
    def __init__(self, initial_balance=1000):
        self.short_ema_period = 20
        self.long_ema_period = 50
        self.atr_multiplier = 1
        self.initial_balance = initial_balance
        self.balance = initial_balance
        self.position = 0
        self.stop_loss = 0
        self.trade_log = []

    def load_data(self, market, symbol, timeframe):
        file_path = f"../market_data/{market}/{symbol.replace('/', '_').lower()}/{timeframe}/{symbol.replace('/', '_').lower()}_{timeframe}.csv"
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Market data file not found: {file_path}")
        data = pd.read_csv(file_path, parse_dates=["timestamp"])
        if "timestamp" not in data.columns or "close" not in data.columns:
            raise ValueError("Data file must include 'timestamp' and 'close' columns")
        return data

    def calculate_ema(self, data, period):
        return data["close"].ewm(span=period, adjust=False).mean()

    def calculate_atr(self, data, period=14):
        high_low = data["high"] - data["low"]
        high_close = (data["high"] - data["close"].shift()).abs()
        low_close = (data["low"] - data["close"].shift()).abs()
        true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        return true_range.rolling(window=period).mean()

    def breakout_with_ema(self, data):
        data["short_ema"] = self.calculate_ema(data, self.short_ema_period)
        data["long_ema"] = self.calculate_ema(data, self.long_ema_period)
        data["atr"] = self.calculate_atr(data)
        data["buy_signal"] = (data["short_ema"] > data["long_ema"]) & (data["close"] > data["close"].shift(1))
        data["sell_signal"] = (data["short_ema"] < data["long_ema"]) & (data["close"] < data["close"].shift(1))

        for i in range(1, len(data)):
            current_price = data["close"].iloc[i]
            if data["buy_signal"].iloc[i] and self.balance > 0:
                position_size = self.balance / current_price
                self.position = position_size
                self.stop_loss = current_price - data["atr"].iloc[i] * self.atr_multiplier
                self.balance = 0
                self.trade_log.append({"type": "Buy", "date": data["timestamp"].iloc[i], "price": current_price})

            if data["sell_signal"].iloc[i] and self.position > 0:
                sell_value = self.position * current_price
                self.balance = sell_value
                self.position = 0
                self.trade_log.append({"type": "Sell", "date": data["timestamp"].iloc[i], "price": current_price})

        final_balance = self.balance + self.position * data["close"].iloc[-1]
        total_return = (final_balance - self.initial_balance) / self.initial_balance * 100
        return final_balance, total_return, self.trade_log, data

    def calculate_technical_indicators(self, data):
        data['TR'] = np.maximum(
            data['high'] - data['low'], 
            np.abs(data['high'] - data['close'].shift(1)),
            np.abs(data['low'] - data['close'].shift(1))
        )
        data['ATR'] = data['TR'].rolling(window=14).mean()
        data['MA20'] = data['close'].rolling(window=20).mean()
        data['MA50'] = data['close'].rolling(window=50).mean()
        delta = data['close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss
        data['RSI'] = 100 - (100 / (1 + rs))
        return data

    def breakout_strategy(self, data):
        data = self.calculate_technical_indicators(data)
        data['Breakout_Signal'] = 0
        data['HH'] = data['high'].rolling(window=20).max()
        data['LL'] = data['low'].rolling(window=20).min()
        data.loc[(data['close'] > data['HH'].shift(1)) & (data['close'].shift(1) <= data['HH'].shift(1)), 'Breakout_Signal'] = 1
        data.loc[(data['close'] < data['LL'].shift(1)) & (data['close'].shift(1) >= data['LL'].shift(1)), 'Breakout_Signal'] = -1
        return self.backtest_strategy(data, 'Breakout_Signal')

    def mean_reversion_strategy(self, data):
        data = self.calculate_technical_indicators(data)
        data['MeanRev_Signal'] = 0
        data['Price_MA_Diff'] = data['close'] - data['MA20']
        data['Z_Score'] = (data['Price_MA_Diff'] - data['Price_MA_Diff'].rolling(window=20).mean()) / \
                          data['Price_MA_Diff'].rolling(window=20).std()
        data.loc[data['Z_Score'] < -1.5, 'MeanRev_Signal'] = 1
        data.loc[data['Z_Score'] > 1.5, 'MeanRev_Signal'] = -1
        return self.backtest_strategy(data, 'MeanRev_Signal')

    def momentum_strategy(self, data):
        data = self.calculate_technical_indicators(data)
        data['Momentum_Signal'] = 0
        data['Price_Momentum'] = data['close'].pct_change(periods=20)
        data.loc[(data['RSI'] < 30) & (data['Price_Momentum'] > 0), 'Momentum_Signal'] = 1
        data.loc[(data['RSI'] > 70) & (data['Price_Momentum'] < 0), 'Momentum_Signal'] = -1
        return self.backtest_strategy(data, 'Momentum_Signal')

    def statistical_arbitrage(self, data):
        data = self.calculate_technical_indicators(data)
        data['StatArb_Signal'] = 0
        data['MA_Spread'] = data['MA20'] - data['MA50']
        data['Spread_Z_Score'] = (data['MA_Spread'] - data['MA_Spread'].rolling(window=20).mean()) / \
                                  data['MA_Spread'].rolling(window=20).std()
        data.loc[data['Spread_Z_Score'] > 2, 'StatArb_Signal'] = -1
        data.loc[data['Spread_Z_Score'] < -2, 'StatArb_Signal'] = 1
        return self.backtest_strategy(data, 'StatArb_Signal')

    def backtest_strategy(self, data, signal_column):
        balance = self.initial_balance
        positions = []
        self.trade_log = []

        for i in range(1, len(data)):
            current_price = data['close'].iloc[i]
            signal = data[signal_column].iloc[i]

            if signal == 1 and not positions:
                position_size = balance / current_price
                self.position = position_size
                balance -= current_price * position_size
                self.trade_log.append({"type": "Buy", "date": data['timestamp'].iloc[i], "price": current_price})

            elif signal == -1 and self.position > 0:
                balance += self.position * current_price
                self.position = 0
                self.trade_log.append({"type": "Sell", "date": data['timestamp'].iloc[i], "price": current_price})

        final_balance = balance + (self.position * data['close'].iloc[-1])
        total_return = (final_balance - self.initial_balance) / self.initial_balance * 100

        return final_balance, total_return, self.trade_log, data
    
    def backtest_rsi(self, data, trade_size=0.1):
        # Initialize balance from the starting balance
        initial_balance = self.balance  
        balance = initial_balance  # This is the variable to track current balance
        position = 0  # Position: whether we have bought or not (track number of assets held)
        trade_log = []  # To store trade logs
        data['Signal'] = 0  # Adding the signal column to the data
        delta = data['close'].diff()
        gain = delta.where(delta > 0, 0).rolling(window=14).mean()
        loss = -delta.where(delta < 0, 0).rolling(window=14).mean()
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        data['RSI'] = rsi

        # Iterate over the data, starting from the second row (index 1)
        for i in range(1, len(data)):
            # Buy condition: RSI < 30 and no position currently
            if data['RSI'].iloc[i] < 30 and position == 0:
                position = trade_size / data['close'].iloc[i]  # Number of assets bought
                balance -= trade_size  # Decrease balance by the purchase amount (in dollars)
                trade_log.append({
                    "type": "Buy", 
                    "date": data['timestamp'].iloc[i], 
                    "price": data['close'].iloc[i]
                })
                data.loc[i, 'Signal'] = 1  # Mark buy signal

            # Sell condition: RSI > 70 and we hold position
            elif data['RSI'].iloc[i] > 70 and position > 0:
                balance += position * data['close'].iloc[i]  # Sell: add the value of position to balance
                trade_log.append({
                    "type": "Sell", 
                    "date": data['timestamp'].iloc[i], 
                    "price": data['close'].iloc[i]
                })
                position = 0  # Clear position after selling
                data.loc[i, 'Signal'] = -1  # Mark sell signal

        # Final balance calculation (if still holding position at the end)
        if position > 0:  # If we are still holding any position
            balance += position * data['close'].iloc[-1]  # Add the value of the remaining assets at final price

        # Total return calculation
        total_return = (balance - initial_balance) / initial_balance * 100  # Total return as a percentage

        # Return final balance, total return, trade log, and the modified data
        return balance, total_return, trade_log, data



    def TenOCl(self, data):
        # Set main parameters:
        trigger_bip = 7
        sl_bip = 3 * trigger_bip
        cndl_num = 130
        stop_monitoring_time = '08:00'

        # Initialize result dictionary for storing trade details
        history = {
            "Date": [], "Ref(Close)": [], "Type": [], "Open Time": [],
            "Open Position At": [], "Close Time": [], "Close Position At": [],
            "Win": [], "Profit": []
        }

        balance = self.balance  # Starting balance from the class attribute
        trade_log = []  # To store the logs of all trades

        # Function to handle the logic for opening and closing positions
        def process_trade(is_sell, open_price, ref, low_bound, up_bound, i, flag):
            nonlocal balance  # Allow access to balance
            for k in range(i + 1, i + cndl_num):
                current_candle = data.iloc[k]  # Access candle data correctly

                # Check for closing conditions based on TP, SL, or large shadow
                if current_candle['timestamp'].hour == 8:  # Check if the hour is 08:00
                    return "TimeLimit", 0, 0, 0  # Returning a tuple with 4 values even if it's a TimeLimit

                # TP or SL trigger conditions
                if (is_sell and current_candle['low'] <= ref and current_candle['high'] < up_bound + sl_bip) or \
                (not is_sell and current_candle['high'] >= ref and current_candle['low'] > low_bound - sl_bip):
                    profit = trigger_bip
                    balance += profit
                    return "TP", profit, current_candle['close'], data.index[k]
                
                if (is_sell and current_candle['low'] > ref and current_candle['high'] >= up_bound + sl_bip) or \
                (not is_sell and current_candle['high'] < ref and current_candle['low'] <= low_bound - sl_bip):
                    profit = sl_bip * -1
                    balance += profit
                    return "SL", profit, current_candle['close'], data.index[k]
                
                # Large shadow trade
                if (is_sell and current_candle['low'] > ref and current_candle['high'] >= up_bound + sl_bip) or \
                (not is_sell and current_candle['high'] < ref and current_candle['low'] <= low_bound - sl_bip):
                    profit = up_bound - current_candle['close'] if is_sell else current_candle['close'] - low_bound
                    balance += profit
                    return "Large Shadow", profit, current_candle['close'], data.index[k]

            return None, 0, 0, 0  # Return None and zero values if no trade is triggered


        # Loop through the historical data and simulate trades
        for i in range(len(data)):
            timestamp = data.iloc[i]['timestamp']
            
            # Check if the time is 22:00
            if timestamp.hour == 22 and (i + cndl_num < len(data)):
                flag = 1
                ref = data.iloc[i]['close']
                history["Date"].append(data.index[i])
                history["Ref(Close)"].append(ref)
                up_bound = ref + trigger_bip
                low_bound = ref - trigger_bip

                # Searching for Sell position
                for j in range(i + 1, i + cndl_num):
                    current_candle = data.iloc[j]  # Access current candle

                    # Sell conditions
                    if current_candle['high'] > up_bound and current_candle['low'] > low_bound and flag:
                        history["Type"].append("Sell")
                        history["Open Time"].append(data.index[j])
                        history["Open Position At"].append(up_bound)
                        flag = 0

                        # Handle closing conditions for Sell position
                        result = process_trade(True, up_bound, ref, low_bound, up_bound, j, flag)
                        if result:
                            trade_type, profit, close_price, close_time = result
                            history["Close Position At"].append(close_price)
                            history["Profit"].append(profit)
                            history["Close Time"].append(close_time)
                            history["Win"].append(1 if trade_type == "TP" else 0)
                            trade_log.append({
                                "type": f"Sell ({trade_type})", "date": data.index[j],
                                "price": up_bound, "profit": profit
                            })
                            break

                    # Buy conditions
                    if current_candle['high'] < up_bound and current_candle['low'] < low_bound and flag:
                        history["Type"].append("Buy")
                        history["Open Time"].append(data.index[j])
                        history["Open Position At"].append(low_bound)
                        flag = 0

                        # Handle closing conditions for Buy position
                        result = process_trade(False, low_bound, ref, low_bound, up_bound, j, flag)
                        if result:
                            trade_type, profit, close_price, close_time = result
                            history["Close Position At"].append(close_price)
                            history["Profit"].append(profit)
                            history["Close Time"].append(close_time)
                            history["Win"].append(1 if trade_type == "TP" else 0)
                            trade_log.append({
                                "type": f"Buy ({trade_type})", "date": data.index[j],
                                "price": low_bound, "profit": profit
                            })
                            break

        # Final balance and return calculation
        final_balance = balance
        total_return = (final_balance - self.balance) / self.balance * 100  # Total return in percentage

        # Return results
        return final_balance, total_return, trade_log, pd.DataFrame(history)









class MarketDataFetcher:
    def __init__(self):
        self.base_dir = '../market_data'
        self.alpha_vantage_key = '9FYDAV4ZA53MXYB6'
        self.alpha_vantage_url = 'https://www.alphavantage.co/query'
        self.exchange = ccxt.binance({
            'rateLimit': 1200,
            'enableRateLimit': True,
        })
        
        self.crypto_symbols = ['BTC/USDT', 'ETH/USDT', 'BNB/USDT', 'XRP/USDT', 'SOL/USDT']
        self.forex_pairs = ['EUR/USD', 'GBP/USD', 'USD/JPY', 'AUD/USD', 'USD/CAD', 'XAU/USD']
        self.timeframes_crypto = ['1d', '1h', '5m']
        self.timeframes_forex = ['1d', '60min', '5min']
        
        os.makedirs(self.base_dir, exist_ok=True)

    def fetch_crypto_data(self, symbol: str, timeframe: str = '1d', since: Optional[int] = None) -> pd.DataFrame:
        data = []
        while True:
            try:
                ohlcv = self.exchange.fetch_ohlcv(symbol, timeframe, since=since, limit=1000)
                if not ohlcv:
                    break
                since = ohlcv[-1][0] + 1
                data.extend(ohlcv)
                time.sleep(self.exchange.rateLimit / 1000)
            except Exception as e:
                print(f"Error fetching crypto data for {symbol}: {e}")
                break
                
        df = pd.DataFrame(data, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
        df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
        return df

    def fetch_forex_data(self, symbol: str, interval: str) -> pd.DataFrame:
        params = {
            'function': 'FX_INTRADAY' if interval != '1d' else 'FX_DAILY',
            'from_symbol': symbol.split('/')[0],
            'to_symbol': symbol.split('/')[1],
            'interval': interval if interval != '1d' else None,
            'apikey': self.alpha_vantage_key,
            'outputsize': 'full'
        }
        
        response = requests.get(self.alpha_vantage_url, params=params)
        data = response.json()
        key = "Time Series FX (Daily)" if interval == '1d' else f"Time Series FX ({interval})"
        
        if key in data:
            df = pd.DataFrame.from_dict(data[key], orient='index')
            df.rename(columns={
                '1. open': 'open',
                '2. high': 'high',
                '3. low': 'low',
                '4. close': 'close',
                '5. volume': 'volume'
            }, inplace=True)
            df.index = pd.to_datetime(df.index)
            df.reset_index(inplace=True)
            df.rename(columns={'index': 'timestamp'}, inplace=True)
            return df.sort_values(by='timestamp')
            
        print(f"Error fetching forex data for {symbol}: {data}")
        return pd.DataFrame()

    def save_data(self, df: pd.DataFrame, market: str, symbol: str, timeframe: str) -> None:
        symbol_name = symbol.replace('/', '_').lower()
        market_dir = os.path.join(self.base_dir, market, symbol_name, timeframe)
        os.makedirs(market_dir, exist_ok=True)
        file_path = os.path.join(market_dir, f"{symbol_name}_{timeframe}.csv")
        df.to_csv(file_path, index=False)
        print(f"Data for {symbol} ({timeframe}) saved to {file_path}.")

    def fetch_and_update_data(self, market: str, symbol: str, timeframe: str) -> None:
        symbol_name = symbol.replace('/', '_').lower()
        file_path = os.path.join(self.base_dir, market, symbol_name, timeframe, f"{symbol_name}_{timeframe}.csv")

        since = None
        if os.path.exists(file_path):
            existing_data = pd.read_csv(file_path)
            if not existing_data.empty:
                last_timestamp = existing_data['timestamp'].max()
                print(f"Last timestamp for {symbol} ({timeframe}): {last_timestamp}")
                since = pd.to_datetime(last_timestamp).timestamp() * 1000 + 1

        if market == 'crypto':
            print(f"Updating crypto data for {symbol} ({timeframe})...")
            new_data = self.fetch_crypto_data(symbol, timeframe, since=int(since) if since else None)
        elif market == 'forex':
            print(f"Updating forex data for {symbol} ({timeframe})...")
            new_data = self.fetch_forex_data(symbol, interval=timeframe)
        else:
            return

        if os.path.exists(file_path):
            combined_data = pd.concat([existing_data, new_data]).drop_duplicates(subset=['timestamp']).reset_index(drop=True)
        else:
            combined_data = new_data
        self.save_data(combined_data, market, symbol, timeframe)

    def worker(self, market: str, symbol: str, timeframe: str) -> None:
        try:
            self.fetch_and_update_data(market, symbol, timeframe)
        except Exception as e:
            print(f"Error in worker for {market} {symbol} ({timeframe}): {e}")

    def save_market_data_multithreaded(self, max_workers: int = 10) -> None:
        tasks = []
        
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            for symbol in self.crypto_symbols:
                for timeframe in self.timeframes_crypto:
                    tasks.append(executor.submit(self.worker, 'crypto', symbol, timeframe))

            for pair in self.forex_pairs:
                for timeframe in self.timeframes_forex:
                    tasks.append(executor.submit(self.worker, 'forex', pair, timeframe))

            for task in tasks:
                task.result()

@app.post("/run_strategy")
async def run_strategy(params: StrategyParams):
    try:
        analyzer = MultiStrategyAnalyzer(initial_balance=params.initial_balance)
        data = analyzer.load_data(params.market, params.symbol, params.timeframe)
        match params.strategy:
            case "BWEMA":
                final_balance, total_return, trade_log, processed_data = analyzer.breakout_with_ema(data)

            case "mean_reversion":
                final_balance, total_return, trade_log, processed_data = analyzer.mean_reversion_strategy(data)

            case "momentum":
                final_balance, total_return, trade_log, processed_data = analyzer.momentum_strategy(data)


            case "breakout":
                final_balance, total_return, trade_log, processed_data = analyzer.breakout_strategy(data)

            case "statistical_arbitrage":
                final_balance, total_return, trade_log, processed_data = analyzer.statistical_arbitrage(data)

            case "rsi_strategy":
                final_balance, total_return, trade_log, processed_data = analyzer.backtest_rsi(data)
            
            case "TenOCl":
                final_balance, total_return, trade_log, processed_data = analyzer.TenOCl(data)
            # else:
            #     raise HTTPException(status_code=400, detail="Unsupported strategy")
        processed_data = processed_data.fillna("").to_dict(orient="records")
        for record in processed_data:
            if "timestamp" in record:
                record["timestamp"] = str(record["timestamp"])
        return {
            "final_balance": round(final_balance,2),
            "total_return": round(total_return,2),
            "trade_log": trade_log,
            "processed_data": processed_data,
        }
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=f"Market data file not found: {e}")
    except Exception as e:
        logging.error(f"Unexpected error: {e}")
        raise HTTPException(status_code=500, detail="An unexpected error occurred while running the strategy.")

@app.get("/fetch_data")
async def fetch_data():
    try:
        fetcher = MarketDataFetcher()
        fetcher.save_market_data_multithreaded()
    
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=f"Market data file not found: {e}")
    except Exception as e:
        logging.error(f"Unexpected error: {e}")
        raise HTTPException(status_code=500, detail="An unexpected error occurred while running the strategy.")