from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pandas as pd
import os
from fastapi.middleware.cors import CORSMiddleware
from typing import List, Dict, Any

# ایجاد برنامه FastAPI
app = FastAPI()

# افزودن تنظیمات CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",    # Next.js default port
        "http://127.0.0.1:3000",   # Localhost Next.js
    ],
    allow_credentials=True,
    allow_methods=["*"],  # یا لیست متدهای مجاز مانند ["POST"]
    allow_headers=["*"],  # یا لیست هدرهای مجاز
)



# تعریف مدل داده‌ها
class StrategyParams(BaseModel):
    short_ema_period: int
    long_ema_period: int
    atr_multiplier: float
    data_path: str


# تعریف کلاس استراتژی
class BreakoutWithEMA:
    def __init__(self, short_ema_period, long_ema_period, atr_multiplier, initial_balance=1000):
        self.short_ema_period = short_ema_period
        self.long_ema_period = long_ema_period
        self.atr_multiplier = atr_multiplier
        self.initial_balance = initial_balance
        self.balance = initial_balance
        self.position = 0
        self.stop_loss = 0
        self.trade_log = []

    def load_data(self, file_path):
        try:
            if not os.path.exists(file_path):
                raise FileNotFoundError(f"File not found: {file_path}")
            data = pd.read_csv(file_path, parse_dates=['timestamp'], dayfirst=True)
            if 'timestamp' not in data.columns or 'close' not in data.columns:
                raise ValueError("The data file must include 'timestamp' and 'close' columns")
            data['timestamp'] = pd.to_datetime(data['timestamp'], errors='coerce')
            data['volume'] = data.get('volume', 0)
            return data
        except Exception as e:
            raise HTTPException(status_code=400, detail=str(e))

    def calculate_atr(self, data, period=14):
        high_low = data['high'] - data['low']
        high_close = (data['high'] - data['close'].shift()).abs()
        low_close = (data['low'] - data['close'].shift()).abs()
        true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        atr = true_range.rolling(window=period).mean()
        return atr

    def calculate_ema(self, data, period):
        return data['close'].ewm(span=period, adjust=False).mean()

    def calculate_performance(self, final_balance):
        total_return = (final_balance - self.initial_balance) / self.initial_balance * 100
        return total_return

    def breakout_with_ema(self, data):
        data['short_ema'] = self.calculate_ema(data, self.short_ema_period)
        data['long_ema'] = self.calculate_ema(data, self.long_ema_period)
        atr = self.calculate_atr(data)
        data['atr'] = atr
        data['buy_signal'] = (data['short_ema'] > data['long_ema']) & (data['close'] > data['close'].shift(1))
        data['sell_signal'] = (data['short_ema'] < data['long_ema']) & (data['close'] < data['close'].shift(1))

        for i in range(1, len(data)):
            current_price = data['close'][i]

            if data['buy_signal'][i] and self.balance > 0:
                position_size = self.balance / current_price
                self.position = position_size
                self.stop_loss = current_price - atr[i] * self.atr_multiplier
                self.balance = 0
                self.trade_log.append({'type': 'Buy', 'date': data['timestamp'][i], 'price': current_price})

            if data['sell_signal'][i] and self.position > 0:
                sell_value = self.position * current_price
                self.balance = sell_value
                self.position = 0
                self.trade_log.append({'type': 'Sell', 'date': data['timestamp'][i], 'price': current_price})

            if self.position > 0 and current_price < self.stop_loss:
                sell_value = self.position * current_price
                self.balance = sell_value
                self.position = 0
                self.trade_log.append({'type': 'Sell (Stop Loss)', 'date': data['timestamp'][i], 'price': current_price})

        final_balance = self.balance + self.position * current_price
        total_return = self.calculate_performance(final_balance)

        return final_balance, total_return, self.trade_log, data


@app.post("/run_strategy")
async def run_strategy(params: StrategyParams):
    trader = BreakoutWithEMA(params.short_ema_period, params.long_ema_period, params.atr_multiplier)
    data = trader.load_data(params.data_path)
    final_balance, total_return, trade_log, processed_data = trader.breakout_with_ema(data)

    # تبدیل داده‌ها به قالب JSON-compatible
    processed_data = processed_data.fillna("").to_dict(orient="records")  # مدیریت مقادیر null
    for record in processed_data:
        if 'timestamp' in record:
            record['timestamp'] = str(record['timestamp'])  # تبدیل datetime به str

    return {
        "final_balance": final_balance,
        "total_return": total_return,
        "trade_log": trade_log,
        "processed_data": processed_data
    }
# D:\MY_Busines\Product\Asistant Trader AI\AI_Trader\market_data\crypto\btc_usdt\1d\btc_usdt_1d.csv