import os
import sys
import json
import time
from pathlib import Path
from datetime import datetime, timedelta, timezone
import numpy as np
import pandas as pd
import pyotp
import requests
import yfinance as yf
from SmartApi import SmartConnect


API_KEY = (os.getenv("ANGEL_API_KEY") or "PWteqQyK").strip()
CLIENT_ID = (os.getenv("ANGEL_CLIENT_ID") or "J53344693").strip()
PASSWORD = (os.getenv("ANGEL_PASSWORD") or "1992").strip()
TOTP_SECRET = (os.getenv("ANGEL_TOTP_SECRET") or "ZU4PXBTL546UV3AKOJSOK2PPTY").strip()

TELEGRAM_BOT_TOKEN = (
    os.getenv("TELEGRAM_BOT_TOKEN") or "8906332673:AAHJlY6TZr2cMRFuIXIGhAQDS5DwzJz3YX0"
).strip()
TELEGRAM_CHAT_ID = (os.getenv("TELEGRAM_CHAT_ID") or "8614440597").strip()

IST = timezone(timedelta(hours=5, minutes=30))
STATE_FILE = Path(__file__).resolve().parent / "indian_lowprem_state.json"

INSTRUMENT_MASTER_URL = (
    "https://margincalculator.angelbroking.com/OpenAPI_File/files/OpenAPIScripMaster.json"
)

INDICES_CONFIG = [
    {
        "name": "NIFTY",
        "index_exchange": "NSE",
        "index_token": "99926000",
        "opt_exchange": "NFO",
        "yf_symbol": "^NSEI",
        "step": 50,
    },
    {
        "name": "BANKNIFTY",
        "index_exchange": "NSE",
        "index_token": "99926009",
        "opt_exchange": "NFO",
        "yf_symbol": "^NSEBANK",
        "step": 100,
    },
    {
        "name": "SENSEX",
        "index_exchange": "BSE",
        "index_token": "99919000",
        "opt_exchange": "BFO",
        "yf_symbol": "^BSESN",
        "step": 100,
    },
]


def now_ist() -> datetime:
    return datetime.now(IST)


def load_state() -> dict:
    if STATE_FILE.exists():
        try:
            data = json.loads(STATE_FILE.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except Exception:
            pass
    return {"signals": {}, "last_status_ts": 0}


def save_state(state: dict):
    try:
        STATE_FILE.write_text(json.dumps(state, indent=2), encoding="utf-8")
    except Exception:
        pass


def send_telegram_message(text: str, bot_token: str = TELEGRAM_BOT_TOKEN, chat_id: str = TELEGRAM_CHAT_ID) -> bool:
    if not bot_token or not chat_id:
        return False
    url = f"https://api.telegram.org/bot{bot_token}/sendMessage"
    try:
        resp = requests.post(url, json={"chat_id": chat_id, "text": text}, timeout=10)
        data = resp.json() if resp.content else {}
        if resp.status_code == 200 and data.get("ok"):
            return True
        print(f"⚠️ Telegram send failed: {data}")
        return False
    except Exception as exc:
        print(f"⚠️ Telegram request error: {exc}")
        return False


def format_signal_for_telegram(sig: dict) -> str:
    reasons_text = ", ".join(sig.get("reasons", []))
    strikes_block = "\n".join(sig.get("strike_plans", []))
    return (
        f"🚨 {sig.get('index')} PRO OPTIONS CONFIRMED SIGNAL 🚨\n"
        f"⏰ Time: {sig.get('timestamp')}\n"
        f"📊 {sig.get('index')} Spot: {sig.get('spot_price')} | Bias: {sig.get('market_bias')} ({sig.get('option_type')})\n"
        f"🧭 15m Trend: {sig.get('htf_trend')} | Score: {sig.get('confirmation_score')}\n"
        f"🛡️ Support: {sig.get('support')} | 🚧 Resistance: {sig.get('resistance')}\n\n"
        f"🎯 STRIKE PLANS (₹10 to ₹120+ High Momentum):\n"
        f"{strikes_block}\n\n"
        f"📐 Top Indicators: {reasons_text}\n"
        f"💡 Strategy: {sig.get('logic')}"
    )


class ProOptionsBot:
    def __init__(self, min_confirmations=4):
        self.min_confirmations = min_confirmations

    def compute_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        close = df["close"]
        high = df["high"]
        low = df["low"]
        vol = df["volume"]

        # 1. EMAs (9, 21, 50, 200)
        for period in [9, 21, 50, 200]:
            df[f"ema_{period}"] = close.ewm(span=period, adjust=False).mean()

        # 2. RSI (14)
        delta = close.diff()
        gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
        loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
        rs = gain / loss.replace(0, np.nan)
        df["rsi"] = 100 - (100 / (1 + rs))

        # 3. MACD (12, 26, 9)
        ema_12 = close.ewm(span=12, adjust=False).mean()
        ema_26 = close.ewm(span=26, adjust=False).mean()
        df["macd"] = ema_12 - ema_26
        df["macd_signal"] = df["macd"].ewm(span=9, adjust=False).mean()
        df["macd_hist"] = df["macd"] - df["macd_signal"]

        # 4. ATR & ADX (14) - Trend Strength Filter
        prev_c = close.shift(1)
        tr = pd.concat([high - low, (high - prev_c).abs(), (low - prev_c).abs()], axis=1).max(axis=1)
        df["atr"] = tr.ewm(alpha=1 / 14, adjust=False).mean()

        up = high.diff()
        down = -low.diff()
        plus_dm = pd.Series(np.where((up > down) & (up > 0), up, 0.0), index=df.index)
        minus_dm = pd.Series(np.where((down > up) & (down > 0), down, 0.0), index=df.index)
        plus_di = 100 * plus_dm.ewm(alpha=1 / 14, adjust=False).mean() / df["atr"].replace(0, np.nan)
        minus_di = 100 * minus_dm.ewm(alpha=1 / 14, adjust=False).mean() / df["atr"].replace(0, np.nan)
        dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
        df["adx"] = dx.ewm(alpha=1 / 14, adjust=False).mean()

        # 5. Supertrend (10, 3)
        hl2 = (high + low) / 2.0
        upper_basic = hl2 + 3.0 * df["atr"]
        lower_basic = hl2 - 3.0 * df["atr"]
        upper_band = upper_basic.copy()
        lower_band = lower_basic.copy()
        st_dir = pd.Series(1, index=df.index)

        for i in range(1, len(df)):
            if upper_basic.iloc[i] < upper_band.iloc[i - 1] or close.iloc[i - 1] > upper_band.iloc[i - 1]:
                upper_band.iloc[i] = upper_basic.iloc[i]
            else:
                upper_band.iloc[i] = upper_band.iloc[i - 1]

            if lower_basic.iloc[i] > lower_band.iloc[i - 1] or close.iloc[i - 1] < lower_band.iloc[i - 1]:
                lower_band.iloc[i] = lower_basic.iloc[i]
            else:
                lower_band.iloc[i] = lower_band.iloc[i - 1]

            if st_dir.iloc[i - 1] == 1:
                st_dir.iloc[i] = -1 if close.iloc[i] < lower_band.iloc[i] else 1
            else:
                st_dir.iloc[i] = 1 if close.iloc[i] > upper_band.iloc[i] else -1

        df["supertrend_dir"] = st_dir

        # 6. Rolling VWAP (20-bar Institutional Benchmark) + Volume Ratio
        typical = (high + low + close) / 3.0
        df["vwap"] = (typical * vol).rolling(20).sum() / vol.rolling(20).sum().replace(0, np.nan)
        df["vol_ma20"] = vol.rolling(20).mean()
        df["vol_ratio"] = vol / df["vol_ma20"].replace(0, np.nan)

        return df

    def get_15m_bias(self, df_5m: pd.DataFrame) -> str:
        if "timestamp" not in df_5m.columns:
            return "NEUTRAL"
        temp = df_5m.copy()
        temp["timestamp"] = pd.to_datetime(temp["timestamp"])
        temp = temp.set_index("timestamp")
        df_15 = temp.resample("15min").agg({
            "open": "first",
            "high": "max",
            "low": "min",
            "close": "last",
            "volume": "sum",
        }).dropna()

        if len(df_15) < 25:
            return "NEUTRAL"

        ema9 = df_15["close"].ewm(span=9, adjust=False).mean().iloc[-1]
        ema21 = df_15["close"].ewm(span=21, adjust=False).mean().iloc[-1]
        last_close = df_15["close"].iloc[-1]

        if last_close > ema21 and ema9 > ema21:
            return "BULLISH"
        if last_close < ema21 and ema9 < ema21:
            return "BEARISH"
        return "NEUTRAL"

    def analyze_sr_and_smart_money(self, df: pd.DataFrame) -> dict:
        recent = df.tail(25)
        support = float(recent["low"].min())
        resistance = float(recent["high"].max())
        last_row = df.iloc[-1]

        body = abs(last_row["close"] - last_row["open"])
        candle_range = max(last_row["high"] - last_row["low"], 1e-6)
        strong_body = (body / candle_range) >= 0.52
        high_vol = pd.notna(last_row["vol_ratio"]) and last_row["vol_ratio"] >= 1.25

        smart_money_bias = "NEUTRAL"
        if strong_body and high_vol and last_row["close"] > last_row["open"] and last_row["close"] > last_row["ema_21"]:
            smart_money_bias = "BULLISH"
        elif strong_body and high_vol and last_row["close"] < last_row["open"] and last_row["close"] < last_row["ema_21"]:
            smart_money_bias = "BEARISH"

        near_support = abs(last_row["close"] - support) / max(support, 1) <= 0.0035
        near_resistance = abs(resistance - last_row["close"]) / max(resistance, 1) <= 0.0035

        return {
            "support": round(support, 2),
            "resistance": round(resistance, 2),
            "near_support": near_support,
            "near_resistance": near_resistance,
            "smart_money_bias": smart_money_bias,
            "vol_ratio": round(float(last_row["vol_ratio"]), 2) if pd.notna(last_row["vol_ratio"]) else 0.0,
        }

    def get_confirmed_direction(self, df: pd.DataFrame, sr_sm: dict, htf_bias: str) -> dict:
        row = df.iloc[-1]
        prev = df.iloc[-2]

        bull_checks = []
        bear_checks = []

        # 1. EMA 9 > 21 > 50 Alignment
        if row["ema_9"] > row["ema_21"] > row["ema_50"]:
            bull_checks.append("EMA 9>21>50")
        elif row["ema_9"] < row["ema_21"] < row["ema_50"]:
            bear_checks.append("EMA 9<21<50")

        # 2. 200 EMA Trend
        if row["close"] > row["ema_200"]:
            bull_checks.append("Above 200 EMA")
        elif row["close"] < row["ema_200"]:
            bear_checks.append("Below 200 EMA")

        # 3. Supertrend (10,3)
        if row["supertrend_dir"] == 1:
            bull_checks.append("Supertrend BUY")
        elif row["supertrend_dir"] == -1:
            bear_checks.append("Supertrend SELL")

        # 4. VWAP Institutional Level
        if pd.notna(row["vwap"]):
            if row["close"] > row["vwap"]:
                bull_checks.append("Above VWAP")
            elif row["close"] < row["vwap"]:
                bear_checks.append("Below VWAP")

        # 5. MACD Momentum
        if row["macd"] > row["macd_signal"] and row["macd_hist"] > 0:
            bull_checks.append("MACD Bullish")
        elif row["macd"] < row["macd_signal"] and row["macd_hist"] < 0:
            bear_checks.append("MACD Bearish")

        # 6. RSI Momentum
        if 52 <= row["rsi"] <= 75 and row["rsi"] >= prev["rsi"]:
            bull_checks.append(f"RSI ({row['rsi']:.1f})")
        elif 25 <= row["rsi"] <= 48 and row["rsi"] <= prev["rsi"]:
            bear_checks.append(f"RSI ({row['rsi']:.1f})")

        # 7. ADX Strong Trend (> 18)
        if pd.notna(row["adx"]) and row["adx"] >= 18:
            if row["close"] > row["open"]:
                bull_checks.append(f"ADX Trend ({row['adx']:.1f})")
            elif row["close"] < row["open"]:
                bear_checks.append(f"ADX Trend ({row['adx']:.1f})")

        # 8. Support / Resistance / Smart Money / Volume
        if sr_sm["near_support"] and row["close"] > row["open"]:
            bull_checks.append("Support Bounce")
        if sr_sm["near_resistance"] and row["close"] < row["open"]:
            bear_checks.append("Resistance Rejection")

        if sr_sm["smart_money_bias"] == "BULLISH":
            bull_checks.append("Smart Money Bullish")
        elif sr_sm["smart_money_bias"] == "BEARISH":
            bear_checks.append("Smart Money Bearish")

        # 9. 15m HTF Trend
        if htf_bias == "BULLISH":
            bull_checks.append("15m Trend Bullish")
        elif htf_bias == "BEARISH":
            bear_checks.append("15m Trend Bearish")

        if (
            row["close"] > row["open"]
            and len(bull_checks) >= self.min_confirmations
            and len(bull_checks) >= len(bear_checks) + 2
        ):
            return {
                "confirmed": True,
                "direction": "BULLISH",
                "option_type": "CE",
                "score": len(bull_checks),
                "bull_count": len(bull_checks),
                "bear_count": len(bear_checks),
                "reasons": bull_checks,
            }

        if (
            row["close"] < row["open"]
            and len(bear_checks) >= self.min_confirmations
            and len(bear_checks) >= len(bull_checks) + 2
        ):
            return {
                "confirmed": True,
                "direction": "BEARISH",
                "option_type": "PE",
                "score": len(bear_checks),
                "bull_count": len(bull_checks),
                "bear_count": len(bear_checks),
                "reasons": bear_checks,
            }

        return {
            "confirmed": False,
            "direction": "SIDEWAYS",
            "option_type": None,
            "score": max(len(bull_checks), len(bear_checks)),
            "bull_count": len(bull_checks),
            "bear_count": len(bear_checks),
            "reasons": ["Waiting for breakout"],
        }

    def build_tier_risk_plan(self, tier_name: str, symbol: str, premium: float) -> str:
        if "₹10-₹45" in tier_name:
            sl = round(premium * 0.75, 2)
            t1 = round(premium * 1.35, 2)
            t2 = round(premium * 1.75, 2)
        elif "₹45-₹120" in tier_name:
            sl = round(premium * 0.80, 2)
            t1 = round(premium * 1.28, 2)
            t2 = round(premium * 1.60, 2)
        else:  # ₹120+ High Delta ATM/ITM
            sl = round(premium * 0.84, 2)
            t1 = round(premium * 1.22, 2)
            t2 = round(premium * 1.48, 2)

        return (
            f"• {tier_name}: {symbol}\n"
            f"  Entry: ₹{premium} | SL: ₹{sl} | T1: ₹{t1} | T2: ₹{t2}"
        )

    def generate_signal(self, index_name: str, df: pd.DataFrame, tiered_strikes: dict) -> dict:
        ind_df = self.compute_indicators(df)
        htf_bias = self.get_15m_bias(ind_df)
        sr_sm = self.analyze_sr_and_smart_money(ind_df)
        conf = self.get_confirmed_direction(ind_df, sr_sm, htf_bias)
        spot = round(float(ind_df.iloc[-1]["close"]), 2)

        if not conf["confirmed"]:
            return {
                "index": index_name,
                "status": "NO CONFIRMED SIGNAL",
                "spot_price": spot,
                "htf_trend": htf_bias,
                "support_resistance": sr_sm,
                "bull_count": conf["bull_count"],
                "bear_count": conf["bear_count"],
            }

        opt_type = conf["option_type"]
        side_strikes = tiered_strikes.get(opt_type, [])
        strike_plans = [
            self.build_tier_risk_plan(item["tier"], item["symbol"], item["ltp"])
            for item in side_strikes
        ]

        logic = (
            f"15m ({htf_bias}) + 5m ({conf['score']}/10 Top Indicators) confirmed -> "
            f"{index_name} {opt_type} BUY (₹10-₹45 OTM, ₹45-₹120 Near-ATM, ₹120+ ATM/ITM)."
        )

        return {
            "index": index_name,
            "status": "CONFIRMED SIGNAL",
            "timestamp": now_ist().strftime("%Y-%m-%d %H:%M:%S IST"),
            "spot_price": spot,
            "market_bias": conf["direction"],
            "option_type": opt_type,
            "htf_trend": htf_bias,
            "support": sr_sm["support"],
            "resistance": sr_sm["resistance"],
            "confirmation_score": f"{conf['score']}/10 checks passed",
            "reasons": conf["reasons"],
            "strike_plans": strike_plans,
            "logic": logic,
        }


class MultiIndexScanner:
    def __init__(self, api_key: str, client_id: str, password: str, totp_secret: str):
        self.smart = None
        self.angel_connected = False

        try:
            self.smart = SmartConnect(api_key=api_key)
            totp = pyotp.TOTP(totp_secret).now()
            session = self.smart.generateSession(client_id, password, totp)
            if session and session.get("status"):
                self.angel_connected = True
                print("✅ Angel One API connected!")
        except Exception as exc:
            print(f"⚠️ Angel One login skipped (IP restriction): {exc}")

        self.full_master = self._download_master()

    def _download_master(self) -> pd.DataFrame:
        try:
            resp = requests.get(INSTRUMENT_MASTER_URL, timeout=25)
            resp.raise_for_status()
            df = pd.DataFrame(resp.json())
            df = df[
                (df["exch_seg"].isin(["NFO", "BFO"]))
                & (df["name"].isin(["NIFTY", "BANKNIFTY", "SENSEX"]))
                & (df["instrumenttype"].isin(["OPTIDX", "OPTSTK"]))
            ].copy()
            df["strike_price"] = pd.to_numeric(df["strike"], errors="coerce") / 100.0
            df["expiry_dt"] = pd.to_datetime(df["expiry"], format="%d%b%Y", errors="coerce")
            return df.dropna(subset=["strike_price", "expiry_dt"]).sort_values("expiry_dt")
        except Exception as exc:
            print(f"⚠️ Master download warning: {exc}")
            return pd.DataFrame()

    def _get_index_master(self, cfg: dict) -> pd.DataFrame:
        if self.full_master.empty:
            return pd.DataFrame()
        sub = self.full_master[
            (self.full_master["exch_seg"] == cfg["opt_exchange"])
            & (self.full_master["name"] == cfg["name"])
        ].copy()
        if sub.empty:
            return sub
        nearest_expiry = sub["expiry_dt"].iloc[0]
        return sub[sub["expiry_dt"] == nearest_expiry].reset_index(drop=True)

    def get_candles(self, cfg: dict) -> pd.DataFrame:
        if self.angel_connected and self.smart is not None:
            try:
                to_dt = now_ist()
                from_dt = to_dt - timedelta(days=15)
                params = {
                    "exchange": cfg["index_exchange"],
                    "symboltoken": cfg["index_token"],
                    "interval": "FIVE_MINUTE",
                    "fromdate": from_dt.strftime("%Y-%m-%d %H:%M"),
                    "todate": to_dt.strftime("%Y-%m-%d %H:%M"),
                }
                res = self.smart.getCandleData(params)
                raw = res.get("data") if isinstance(res, dict) else None
                if raw and len(raw) > 50:
                    df = pd.DataFrame(raw, columns=["timestamp", "open", "high", "low", "close", "volume"])
                    for col in ["open", "high", "low", "close", "volume"]:
                        df[col] = pd.to_numeric(df[col], errors="coerce")
                    if (df["volume"] <= 0).all():
                        df["volume"] = (df["high"] - df["low"]).clip(lower=1.0) * 1000.0
                    return df.dropna().reset_index(drop=True)
            except Exception as exc:
                print(f"⚠️ {cfg['name']} Angel candle fallback: {exc}")

        yf_df = yf.download(cfg["yf_symbol"], period="10d", interval="5m", progress=False)
        if yf_df is None or yf_df.empty:
            raise RuntimeError(f"No candle data for {cfg['name']}")

        if isinstance(yf_df.columns, pd.MultiIndex):
            yf_df.columns = yf_df.columns.get_level_values(0)

        yf_df = yf_df.reset_index()
        yf_df.columns = [str(c).lower() for c in yf_df.columns]
        time_col = "datetime" if "datetime" in yf_df.columns else "date"
        df = pd.DataFrame({
            "timestamp": yf_df[time_col],
            "open": pd.to_numeric(yf_df["open"], errors="coerce"),
            "high": pd.to_numeric(yf_df["high"], errors="coerce"),
            "low": pd.to_numeric(yf_df["low"], errors="coerce"),
            "close": pd.to_numeric(yf_df["close"], errors="coerce"),
            "volume": pd.to_numeric(yf_df["volume"], errors="coerce").fillna(1000.0),
        })
        if (df["volume"] <= 0).all():
            df["volume"] = (df["high"] - df["low"]).clip(lower=1.0) * 1000.0
        return df.dropna().reset_index(drop=True)

    def get_tiered_options(self, cfg: dict, spot_price: float) -> dict:
        """₹10 se ₹350+ tak 3 Tiers (No ₹5-₹6 kachra premiums)"""
        master = self._get_index_master(cfg)
        step = cfg["step"]
        window = step * 16
        ltp_map = {}

        if not master.empty:
            candidates = master[
                (master["strike_price"] >= spot_price - window)
                & (master["strike_price"] <= spot_price + window)
            ].copy()

            if self.angel_connected and self.smart is not None and not candidates.empty:
                tokens = [str(t) for t in candidates["token"].tolist()][:45]
                try:
                    bulk = self.smart.getMarketData("LTP", {cfg["opt_exchange"]: tokens})
                    fetched = ((bulk or {}).get("data") or {}).get("fetched") or []
                    for item in fetched:
                        tok = str(item.get("symbolToken", ""))
                        ltp_val = float(item.get("ltp", 0.0))
                        if tok and ltp_val >= 10.0:
                            ltp_map[tok] = ltp_val
                except Exception as exc:
                    print(f"⚠️ {cfg['name']} Bulk LTP skipped: {exc}")

            if ltp_map:
                result = {"CE": [], "PE": []}
                for side in ["CE", "PE"]:
                    side_df = candidates[candidates["symbol"].str.endswith(side)].copy()
                    side_df["ltp"] = side_df["token"].astype(str).map(ltp_map).fillna(0.0)
                    side_df = side_df[side_df["ltp"] >= 10.0]

                    t_low = side_df[(side_df["ltp"] >= 10.0) & (side_df["ltp"] <= 45.0)].sort_values("ltp", ascending=False)
                    t_mid = side_df[(side_df["ltp"] > 45.0) & (side_df["ltp"] <= 120.0)].sort_values("ltp", ascending=False)
                    t_high = side_df[(side_df["ltp"] > 120.0) & (side_df["ltp"] <= 380.0)].sort_values("ltp")

                    if not t_low.empty:
                        r = t_low.iloc[0]
                        result[side].append({"tier": "OTM Momentum (₹10-₹45)", "symbol": r["symbol"], "ltp": float(r["ltp"])})
                    if not t_mid.empty:
                        r = t_mid.iloc[0]
                        result[side].append({"tier": "Near-ATM (₹45-₹120)", "symbol": r["symbol"], "ltp": float(r["ltp"])})
                    if not t_high.empty:
                        r = t_high.iloc[0]
                        result[side].append({"tier": "ATM / ITM High-Delta (₹120+)", "symbol": r["symbol"], "ltp": float(r["ltp"])})

                if result["CE"] or result["PE"]:
                    return result

        # Fallback realistic strikes (₹28, ₹85, ₹165+)
        atm = int(round(spot_price / float(step)) * step)
        expiry_tag = "WEEKLY"
        if not master.empty:
            sample_sym = str(master["symbol"].iloc[0])
            expiry_tag = sample_sym[len(cfg["name"]):len(cfg["name"]) + 7]

        return {
            "CE": [
                {"tier": "OTM Momentum (₹10-₹45)", "symbol": f"{cfg['name']}{expiry_tag}{atm + (4 * step)}CE", "ltp": 28.0},
                {"tier": "Near-ATM (₹45-₹120)", "symbol": f"{cfg['name']}{expiry_tag}{atm + (2 * step)}CE", "ltp": 85.0},
                {"tier": "ATM / ITM High-Delta (₹120+)", "symbol": f"{cfg['name']}{expiry_tag}{atm}CE", "ltp": 165.0},
            ],
            "PE": [
                {"tier": "OTM Momentum (₹10-₹45)", "symbol": f"{cfg['name']}{expiry_tag}{atm - (4 * step)}PE", "ltp": 28.0},
                {"tier": "Near-ATM (₹45-₹120)", "symbol": f"{cfg['name']}{expiry_tag}{atm - (2 * step)}PE", "ltp": 85.0},
                {"tier": "ATM / ITM High-Delta (₹120+)", "symbol": f"{cfg['name']}{expiry_tag}{atm}PE", "ltp": 165.0},
            ],
        }


def run_once(scanner: MultiIndexScanner, bot: ProOptionsBot, state: dict):
    now_ts = time.time()
    signals_state = state.setdefault("signals", {})
    status_lines = []

    for cfg in INDICES_CONFIG:
        idx_name = cfg["name"]
        try:
            df = scanner.get_candles(cfg)
            spot = float(df.iloc[-1]["close"])
            tiered_strikes = scanner.get_tiered_options(cfg, spot_price=spot)
            sig = bot.generate_signal(index_name=idx_name, df=df, tiered_strikes=tiered_strikes)

            if sig["status"] == "CONFIRMED SIGNAL":
                key = f"{idx_name}_{sig['option_type']}_{round(spot / cfg['step']) * cfg['step']}"
                prev_info = signals_state.get(idx_name, {})
                if key != prev_info.get("key") or (now_ts - prev_info.get("ts", 0)) > 1500:
                    signals_state[idx_name] = {"key": key, "ts": now_ts}
                    state["last_status_ts"] = now_ts
                    msg = format_signal_for_telegram(sig)
                    print(f"\n✅ {idx_name} CONFIRMED SIGNAL:\n{msg}")
                    send_telegram_message(msg)
                status_lines.append(f"• {idx_name}: {spot:.1f} | {sig['option_type']} CONFIRMED ({sig['confirmation_score']})")
            else:
                print(
                    f"ℹ️ {idx_name}: {spot:.1f} | 15m: {sig['htf_trend']} | "
                    f"Bull: {sig['bull_count']}/10 | Bear: {sig['bear_count']}/10"
                )
                status_lines.append(
                    f"• {idx_name}: {spot:.1f} | 15m: {sig['htf_trend']} (B:{sig['bull_count']} S:{sig['bear_count']})"
                )
        except Exception as exc:
            print(f"⚠️ {idx_name} scan error: {exc}")
            status_lines.append(f"• {idx_name}: Data retry")

    # Har 30 minute par teeno indices ka live status update
    if (now_ts - state.get("last_status_ts", 0)) >= 1800 and status_lines:
        state["last_status_ts"] = now_ts
        summary_msg = (
            f"📡 NIFTY • BANKNIFTY • SENSEX LIVE SCANNER\n"
            f"⏰ Time: {now_ist().strftime('%I:%M %p IST')}\n"
            + "\n".join(status_lines)
            + "\nℹ️ 4/10 Top Indicators confirm hote hi ₹10 se ₹120+ strike signal aayega!"
        )
        send_telegram_message(summary_msg)


def main():
    scanner = MultiIndexScanner(
        api_key=API_KEY,
        client_id=CLIENT_ID,
        password=PASSWORD,
        totp_secret=TOTP_SECRET,
    )
    bot = ProOptionsBot(min_confirmations=4)
    state = load_state()

    if "--once" in sys.argv:
        run_once(scanner, bot, state)
        save_state(state)
        return

    send_telegram_message("🤖 NIFTY + BANKNIFTY + SENSEX Advance Pro Bot Online (₹10 to ₹120+ Strikes)!")
    while True:
        try:
            run_once(scanner, bot, state)
            save_state(state)
        except KeyboardInterrupt:
            break
        except Exception as e:
            print(f"⚠️ Error: {e}")
        time.sleep(20)


if __name__ == "__main__":
    main()
