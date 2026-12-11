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


def now_ist() -> datetime:
    return datetime.now(IST)


def load_state() -> dict:
    if STATE_FILE.exists():
        try:
            return json.loads(STATE_FILE.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"last_signal_ts": 0, "last_status_ts": 0, "last_signal_key": ""}


def save_state(state: dict):
    try:
        STATE_FILE.write_text(json.dumps(state, indent=2), encoding="utf-8")
    except Exception:
        pass


def send_telegram_message(text: str, bot_token: str = TELEGRAM_BOT_TOKEN, chat_id: str = TELEGRAM_CHAT_ID) -> bool:
    if not bot_token or not chat_id:
        return False
    url = f"https://api.telegram.org/bot{bot_token}/sendMessage"
    payload = {
        "chat_id": chat_id,
        "text": text,
    }
    try:
        resp = requests.post(url, json=payload, timeout=10)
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
        f"🚨 ADVANCE PRO OPTIONS CONFIRMED SIGNAL 🚨\n"
        f"⏰ Time: {sig.get('timestamp')}\n"
        f"📊 Nifty Spot: {sig.get('spot_price')} | Bias: {sig.get('market_bias')} ({sig.get('option_type')})\n"
        f"🧭 15m Trend: {sig.get('htf_trend')} | 5m Score: {sig.get('confirmation_score')}\n"
        f"🛡️ Support: {sig.get('support')} | 🚧 Resistance: {sig.get('resistance')}\n\n"
        f"🎯 STRIKE PLANS (OTM + ATM + ITM):\n"
        f"{strikes_block}\n\n"
        f"📐 Confirmations: {reasons_text}\n"
        f"💡 Strategy: {sig.get('logic')}"
    )


class ProOptionsBot:
    def __init__(
        self,
        otm_range=(6.0, 30.0),
        atm_range=(70.0, 175.0),
        itm_range=(175.0, 350.0),
        min_confirmations=3,
    ):
        self.otm_range = otm_range
        self.atm_range = atm_range
        self.itm_range = itm_range
        self.min_confirmations = min_confirmations

    def compute_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        close = df["close"]

        for period in [9, 21, 50, 200]:
            df[f"ema_{period}"] = close.ewm(span=period, adjust=False).mean()

        delta = close.diff()
        gain = delta.clip(lower=0).rolling(14).mean()
        loss = (-delta.clip(upper=0)).rolling(14).mean()
        rs = gain / loss.replace(0, np.nan)
        df["rsi"] = 100 - (100 / (1 + rs))

        ema_12 = close.ewm(span=12, adjust=False).mean()
        ema_26 = close.ewm(span=26, adjust=False).mean()
        df["macd"] = ema_12 - ema_26
        df["macd_signal"] = df["macd"].ewm(span=9, adjust=False).mean()
        df["macd_hist"] = df["macd"] - df["macd_signal"]

        bb_mid = close.rolling(20).mean()
        bb_std = close.rolling(20).std()
        df["bb_upper"] = bb_mid + (2 * bb_std)
        df["bb_mid"] = bb_mid
        df["bb_lower"] = bb_mid - (2 * bb_std)

        df["vol_ma20"] = df["volume"].rolling(20).mean()
        df["vol_ratio"] = df["volume"] / df["vol_ma20"].replace(0, np.nan)

        return df

    def get_15m_bias(self, df_5m: pd.DataFrame) -> str:
        """5m data ko 15m me resample karke Higher Timeframe trend confirm karein"""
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
        sm_reasons = []

        if strong_body and high_vol and last_row["close"] > last_row["open"] and last_row["close"] > last_row["ema_21"]:
            smart_money_bias = "BULLISH"
            sm_reasons.append("Smart Money Bullish Candle + Volume")
        elif strong_body and high_vol and last_row["close"] < last_row["open"] and last_row["close"] < last_row["ema_21"]:
            smart_money_bias = "BEARISH"
            sm_reasons.append("Smart Money Bearish Candle + Volume")

        near_support = abs(last_row["close"] - support) / max(support, 1) <= 0.0035
        near_resistance = abs(resistance - last_row["close"]) / max(resistance, 1) <= 0.0035

        return {
            "support": round(support, 2),
            "resistance": round(resistance, 2),
            "near_support": near_support,
            "near_resistance": near_resistance,
            "smart_money_bias": smart_money_bias,
            "sm_reasons": sm_reasons,
            "vol_ratio": round(float(last_row["vol_ratio"]), 2) if pd.notna(last_row["vol_ratio"]) else 0.0,
        }

    def get_confirmed_direction(self, df: pd.DataFrame, sr_sm: dict, htf_bias: str) -> dict:
        row = df.iloc[-1]
        prev = df.iloc[-2]

        bull_checks = []
        bear_checks = []

        # 1. EMA Alignment (9 > 21 > 50)
        if row["ema_9"] > row["ema_21"] > row["ema_50"]:
            bull_checks.append("EMA 9>21>50")
        elif row["ema_9"] < row["ema_21"] < row["ema_50"]:
            bear_checks.append("EMA 9<21<50")

        # 2. 200 EMA Long Term Trend
        if row["close"] > row["ema_200"]:
            bull_checks.append("Above 200 EMA")
        elif row["close"] < row["ema_200"]:
            bear_checks.append("Below 200 EMA")

        # 3. RSI Momentum
        if 52 <= row["rsi"] <= 75 and row["rsi"] >= prev["rsi"]:
            bull_checks.append(f"RSI Bullish ({row['rsi']:.1f})")
        elif 25 <= row["rsi"] <= 48 and row["rsi"] <= prev["rsi"]:
            bear_checks.append(f"RSI Bearish ({row['rsi']:.1f})")

        # 4. MACD Momentum
        if row["macd"] > row["macd_signal"] and row["macd_hist"] > 0:
            bull_checks.append("MACD Bullish")
        elif row["macd"] < row["macd_signal"] and row["macd_hist"] < 0:
            bear_checks.append("MACD Bearish")

        # 5. Bollinger Band Mid Breakout
        if row["close"] > row["bb_mid"]:
            bull_checks.append("Above BB Mid")
        elif row["close"] < row["bb_mid"]:
            bear_checks.append("Below BB Mid")

        # 6. Support / Resistance Action
        if sr_sm["near_support"] and row["close"] > row["open"]:
            bull_checks.append("Support Bounce")
        if sr_sm["near_resistance"] and row["close"] < row["open"]:
            bear_checks.append("Resistance Rejection")

        # 7. Volume Spike
        if sr_sm["vol_ratio"] >= 1.25:
            if row["close"] > row["open"]:
                bull_checks.append(f"Volume {sr_sm['vol_ratio']}x")
            elif row["close"] < row["open"]:
                bear_checks.append(f"Volume {sr_sm['vol_ratio']}x")

        # 8. Smart Money Institutional Candle
        if sr_sm["smart_money_bias"] == "BULLISH":
            bull_checks.append("Smart Money Bullish")
        elif sr_sm["smart_money_bias"] == "BEARISH":
            bear_checks.append("Smart Money Bearish")

        # 15m HTF Bonus Confirmation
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
            "direction": "SIDEWAYS / CHOPPY",
            "option_type": None,
            "score": max(len(bull_checks), len(bear_checks)),
            "bull_count": len(bull_checks),
            "bear_count": len(bear_checks),
            "reasons": ["Waiting for clean confirmation"],
        }

    def build_tier_risk_plan(self, tier_name: str, symbol: str, premium: float) -> str:
        if "LOW-PREM" in tier_name:
            sl = round(premium * 0.72, 2)
            t1 = round(premium * 1.40, 2)
            t2 = round(premium * 1.85, 2)
        elif "ATM" in tier_name:
            sl = round(premium * 0.80, 2)
            t1 = round(premium * 1.25, 2)
            t2 = round(premium * 1.55, 2)
        else:  # ITM
            sl = round(premium * 0.85, 2)
            t1 = round(premium * 1.20, 2)
            t2 = round(premium * 1.45, 2)

        return (
            f"• {tier_name}: {symbol}\n"
            f"  Entry: ₹{premium} | SL: ₹{sl} | T1: ₹{t1} | T2: ₹{t2}"
        )

    def generate_signal(self, df: pd.DataFrame, tiered_strikes: dict) -> dict:
        ind_df = self.compute_indicators(df)
        htf_bias = self.get_15m_bias(ind_df)
        sr_sm = self.analyze_sr_and_smart_money(ind_df)
        conf = self.get_confirmed_direction(ind_df, sr_sm, htf_bias)
        spot = round(float(ind_df.iloc[-1]["close"]), 2)

        if not conf["confirmed"]:
            return {
                "status": "NO CONFIRMED SIGNAL",
                "spot_price": spot,
                "htf_trend": htf_bias,
                "support_resistance": sr_sm,
                "bull_count": conf["bull_count"],
                "bear_count": conf["bear_count"],
            }

        opt_type = conf["option_type"]  # CE or PE
        side_strikes = tiered_strikes.get(opt_type, [])

        strike_plans = []
        for item in side_strikes:
            strike_plans.append(
                self.build_tier_risk_plan(item["tier"], item["symbol"], item["ltp"])
            )

        logic = (
            f"15m ({htf_bias}) + 5m ({conf['score']}/9 checks) aligned -> "
            f"{opt_type} BUY across OTM Low-Prem (₹6-₹30), ATM & ITM."
        )

        return {
            "status": "CONFIRMED SIGNAL",
            "timestamp": now_ist().strftime("%Y-%m-%d %H:%M:%S IST"),
            "spot_price": spot,
            "market_bias": conf["direction"],
            "option_type": opt_type,
            "htf_trend": htf_bias,
            "support": sr_sm["support"],
            "resistance": sr_sm["resistance"],
            "confirmation_score": f"{conf['score']}/9 checks passed",
            "reasons": conf["reasons"],
            "strike_plans": strike_plans,
            "logic": logic,
        }


class AngelSmartTrader:
    def __init__(
        self,
        api_key: str,
        client_id: str,
        password: str,
        totp_secret: str,
        index_name: str = "NIFTY",
        index_exchange: str = "NSE",
        index_token: str = "99926000",
        opt_exchange: str = "NFO",
        interval: str = "FIVE_MINUTE",
    ):
        self.index_name = index_name.upper()
        self.index_exchange = index_exchange
        self.index_token = str(index_token)
        self.opt_exchange = opt_exchange
        self.interval = interval
        self.smart = None
        self.angel_connected = False

        try:
            self.smart = SmartConnect(api_key=api_key)
            totp = pyotp.TOTP(totp_secret).now()
            session = self.smart.generateSession(client_id, password, totp)
            if session and session.get("status"):
                self.angel_connected = True
                print("✅ Angel One API connected successfully!")
            else:
                print(f"⚠️ Angel One session warning: {session}")
        except Exception as exc:
            print(f"⚠️ Angel One login skipped (IP restriction): {exc}")

        self.master_df = self._load_option_master()

    def _load_option_master(self) -> pd.DataFrame:
        try:
            resp = requests.get(INSTRUMENT_MASTER_URL, timeout=20)
            resp.raise_for_status()
            df = pd.DataFrame(resp.json())
            df = df[
                (df["exch_seg"] == self.opt_exchange)
                & (df["name"] == self.index_name)
                & (df["instrumenttype"].isin(["OPTIDX", "OPTSTK"]))
            ].copy()
            df["strike_price"] = pd.to_numeric(df["strike"], errors="coerce") / 100.0
            df["expiry_dt"] = pd.to_datetime(df["expiry"], format="%d%b%Y", errors="coerce")
            df = df.dropna(subset=["strike_price", "expiry_dt"]).sort_values("expiry_dt")
            nearest_expiry = df["expiry_dt"].iloc[0]
            return df[df["expiry_dt"] == nearest_expiry].reset_index(drop=True)
        except Exception as exc:
            print(f"⚠️ Option master fallback: {exc}")
            return pd.DataFrame()

    def get_candles(self, days_back: int = 18) -> pd.DataFrame:
        if self.angel_connected and self.smart is not None:
            try:
                to_dt = now_ist()
                from_dt = to_dt - timedelta(days=days_back)
                params = {
                    "exchange": self.index_exchange,
                    "symboltoken": self.index_token,
                    "interval": self.interval,
                    "fromdate": from_dt.strftime("%Y-%m-%d %H:%M"),
                    "todate": to_dt.strftime("%Y-%m-%d %H:%M"),
                }
                res = self.smart.getCandleData(params)
                raw = res.get("data") if isinstance(res, dict) else None
                if raw and len(raw) > 50:
                    df = pd.DataFrame(raw, columns=["timestamp", "open", "high", "low", "close", "volume"])
                    for col in ["open", "high", "low", "close", "volume"]:
                        df[col] = pd.to_numeric(df[col], errors="coerce")
                    return df.dropna().reset_index(drop=True)
            except Exception as exc:
                print(f"⚠️ Angel candle fallback to Yahoo Finance: {exc}")

        yf_symbol = "^NSEI" if self.index_name == "NIFTY" else "^BSESN"
        yf_df = yf.download(yf_symbol, period="10d", interval="5m", progress=False)
        if yf_df is None or yf_df.empty:
            raise RuntimeError("No candle data available from Angel One or Yahoo Finance")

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

    def get_tiered_options(self, spot_price: float) -> dict:
        """OTM Low-Premium (6-30), ATM, aur ITM teeno strikes nikalein"""
        ltp_map = {}

        if not self.master_df.empty:
            candidates = self.master_df[
                (self.master_df["strike_price"] >= spot_price - 800)
                & (self.master_df["strike_price"] <= spot_price + 800)
            ].copy()

            if self.angel_connected and self.smart is not None and not candidates.empty:
                tokens = [str(t) for t in candidates["token"].tolist()][:45]
                try:
                    bulk = self.smart.getMarketData("LTP", {self.opt_exchange: tokens})
                    fetched = ((bulk or {}).get("data") or {}).get("fetched") or []
                    for item in fetched:
                        tok = str(item.get("symbolToken", ""))
                        ltp_val = float(item.get("ltp", 0.0))
                        if tok and ltp_val > 0:
                            ltp_map[tok] = ltp_val
                except Exception as exc:
                    print(f"⚠️ Angel Bulk LTP skipped: {exc}")

            if ltp_map:
                result = {"CE": [], "PE": []}
                for side in ["CE", "PE"]:
                    side_df = candidates[candidates["symbol"].str.endswith(side)].copy()
                    side_df["ltp"] = side_df["token"].astype(str).map(ltp_map).fillna(0.0)
                    side_df = side_df[side_df["ltp"] > 0]

                    otm_low = side_df[(side_df["ltp"] >= 6.0) & (side_df["ltp"] <= 30.0)].sort_values("ltp", ascending=False)
                    atm_opt = side_df[(side_df["ltp"] > 70.0) & (side_df["ltp"] <= 175.0)].sort_values("ltp")
                    itm_opt = side_df[(side_df["ltp"] > 175.0) & (side_df["ltp"] <= 350.0)].sort_values("ltp")

                    if not otm_low.empty:
                        r = otm_low.iloc[0]
                        result[side].append({"tier": "OTM LOW-PREM (₹6-₹30)", "symbol": r["symbol"], "ltp": float(r["ltp"])})
                    if not atm_opt.empty:
                        r = atm_opt.iloc[0]
                        result[side].append({"tier": "ATM (High Delta)", "symbol": r["symbol"], "ltp": float(r["ltp"])})
                    if not itm_opt.empty:
                        r = itm_opt.iloc[0]
                        result[side].append({"tier": "ITM (Safe Trend)", "symbol": r["symbol"], "ltp": float(r["ltp"])})

                if result["CE"] or result["PE"]:
                    return result

        # Fallback strikes jab Angel One bulk LTP block ho
        atm = int(round(spot_price / 50.0) * 50)
        expiry_tag = "WEEKLY"
        if not self.master_df.empty:
            sample_sym = str(self.master_df["symbol"].iloc[0])
            expiry_tag = sample_sym[len(self.index_name):len(self.index_name) + 7]

        return {
            "CE": [
                {"tier": "OTM LOW-PREM (₹6-₹30)", "symbol": f"{self.index_name}{expiry_tag}{atm + 350}CE", "ltp": 14.0},
                {"tier": "ATM (High Delta)", "symbol": f"{self.index_name}{expiry_tag}{atm}CE", "ltp": 125.0},
                {"tier": "ITM (Safe Trend)", "symbol": f"{self.index_name}{expiry_tag}{atm - 150}CE", "ltp": 220.0},
            ],
            "PE": [
                {"tier": "OTM LOW-PREM (₹6-₹30)", "symbol": f"{self.index_name}{expiry_tag}{atm - 350}PE", "ltp": 14.0},
                {"tier": "ATM (High Delta)", "symbol": f"{self.index_name}{expiry_tag}{atm}PE", "ltp": 125.0},
                {"tier": "ITM (Safe Trend)", "symbol": f"{self.index_name}{expiry_tag}{atm + 150}PE", "ltp": 220.0},
            ],
        }


def run_once(trader: AngelSmartTrader, bot: ProOptionsBot, state: dict):
    df = trader.get_candles(days_back=18)
    spot = float(df.iloc[-1]["close"])
    tiered_strikes = trader.get_tiered_options(spot_price=spot)
    sig = bot.generate_signal(df=df, tiered_strikes=tiered_strikes)
    now_ts = time.time()

    print(f"[{now_ist().strftime('%H:%M:%S IST')}] Spot: {spot:.2f} | Status: {sig['status']}")

    if sig["status"] == "CONFIRMED SIGNAL":
        key = f"{sig['option_type']}_{round(spot, -1)}"
        if key != state.get("last_signal_key") or (now_ts - state.get("last_signal_ts", 0)) > 1500:
            state["last_signal_key"] = key
            state["last_signal_ts"] = now_ts
            state["last_status_ts"] = now_ts
            print("\n✅ ADVANCE PRO CONFIRMED SIGNAL:")
            print(format_signal_for_telegram(sig))
            send_telegram_message(format_signal_for_telegram(sig))
    else:
        sr_sm = sig["support_resistance"]
        print(
            f"ℹ️ Waiting (15m: {sig['htf_trend']} | Bull: {sig['bull_count']}/9 | Bear: {sig['bear_count']}/9)"
        )
        if (now_ts - state.get("last_status_ts", 0)) >= 1800:
            state["last_status_ts"] = now_ts
            send_telegram_message(
                f"📡 NIFTY ADVANCE PRO SCANNER UPDATE\n"
                f"⏰ Time: {now_ist().strftime('%I:%M %p IST')}\n"
                f"📊 Nifty Spot: {spot:.2f} | 15m Trend: {sig['htf_trend']}\n"
                f"📈 Bull Checks: {sig['bull_count']}/9 | 📉 Bear Checks: {sig['bear_count']}/9\n"
                f"🛡️ Support: {sr_sm['support']} | 🚧 Resistance: {sr_sm['resistance']}\n"
                f"ℹ️ Status: Market range-bound — 3+ confirmed checks hote hi OTM + ATM + ITM signal aayega!"
            )


def main():
    trader = AngelSmartTrader(
        api_key=API_KEY,
        client_id=CLIENT_ID,
        password=PASSWORD,
        totp_secret=TOTP_SECRET,
        index_name="NIFTY",
        index_exchange="NSE",
        index_token="99926000",
        opt_exchange="NFO",
        interval="FIVE_MINUTE",
    )
    bot = ProOptionsBot(
        otm_range=(6.0, 30.0),
        atm_range=(70.0, 175.0),
        itm_range=(175.0, 350.0),
        min_confirmations=3,
    )
    state = load_state()

    if "--once" in sys.argv:
        run_once(trader, bot, state)
        save_state(state)
        return

    send_telegram_message(f"🤖 Advance Pro Options Bot online for {trader.index_name}!")
    while True:
        try:
            run_once(trader, bot, state)
            save_state(state)
        except KeyboardInterrupt:
            break
        except Exception as e:
            print(f"⚠️ Error: {e}")
        time.sleep(20)


if __name__ == "__main__":
    main()
