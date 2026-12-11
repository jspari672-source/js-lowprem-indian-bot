import os
import sys
import time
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

INSTRUMENT_MASTER_URL = (
    "https://margincalculator.angelbroking.com/OpenAPI_File/files/OpenAPIScripMaster.json"
)


def now_ist() -> datetime:
    return datetime.now(IST)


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
    return (
        f"🚨 CONFIRMED OPTIONS SIGNAL 🚨\n"
        f"Time: {sig.get('timestamp')}\n"
        f"Spot: {sig.get('spot_price')} | Bias: {sig.get('market_bias')}\n"
        f"Contract: {sig.get('instrument')}\n"
        f"Action: {sig.get('action')} ({sig.get('premium_zone')})\n"
        f"Entry: ₹{sig.get('entry_premium')} | SL: ₹{sig.get('stop_loss')}\n"
        f"Target 1: ₹{sig.get('target_1')} | Target 2: ₹{sig.get('target_2')}\n"
        f"Confirmations: {sig.get('confirmation_score')}\n"
        f"Reasons: {reasons_text}\n"
        f"Logic: {sig.get('logic')}"
    )


class ProOptionsBot:
    def __init__(
        self,
        low_prem_range=(6.0, 10.0),
        high_prem_range=(10.0, 30.0),
        min_confirmations=4,
    ):
        self.low_prem_range = low_prem_range
        self.high_prem_range = high_prem_range
        self.min_confirmations = min_confirmations

    def compute_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        close = df["close"]

        for period in [8, 20, 50, 200]:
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

    def analyze_sr_and_smart_money(self, df: pd.DataFrame, pcr: float = 1.0, oi_shift: str = "NEUTRAL") -> dict:
        recent = df.tail(25)
        support = float(recent["low"].min())
        resistance = float(recent["high"].max())
        last_row = df.iloc[-1]

        body = abs(last_row["close"] - last_row["open"])
        candle_range = max(last_row["high"] - last_row["low"], 1e-6)
        strong_body = (body / candle_range) >= 0.55
        high_vol = pd.notna(last_row["vol_ratio"]) and last_row["vol_ratio"] >= 1.35

        smart_money_bias = "NEUTRAL"
        sm_reasons = []

        if strong_body and high_vol and last_row["close"] > last_row["open"]:
            if last_row["close"] > last_row["ema_20"] or pcr >= 1.15:
                smart_money_bias = "BULLISH"
                sm_reasons.append("Bullish Smart Money Candle + Volume Spike")
        elif strong_body and high_vol and last_row["close"] < last_row["open"]:
            if last_row["close"] < last_row["ema_20"] or pcr <= 0.85:
                smart_money_bias = "BEARISH"
                sm_reasons.append("Bearish Smart Money Candle + Volume Spike")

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

    def get_confirmed_direction(self, df: pd.DataFrame, sr_sm: dict) -> dict:
        row = df.iloc[-1]
        prev = df.iloc[-2]

        bull_checks = []
        bear_checks = []

        if row["ema_8"] > row["ema_20"] > row["ema_50"]:
            bull_checks.append("EMA Alignment (8>20>50)")
        elif row["ema_8"] < row["ema_20"] < row["ema_50"]:
            bear_checks.append("EMA Alignment (8<20<50)")

        if row["close"] > row["ema_200"]:
            bull_checks.append("Above 200 EMA")
        elif row["close"] < row["ema_200"]:
            bear_checks.append("Below 200 EMA")

        if 50 <= row["rsi"] <= 75 and row["rsi"] >= prev["rsi"]:
            bull_checks.append(f"RSI Bullish ({row['rsi']:.1f})")
        elif 25 <= row["rsi"] <= 50 and row["rsi"] <= prev["rsi"]:
            bear_checks.append(f"RSI Bearish ({row['rsi']:.1f})")

        if row["macd"] > row["macd_signal"] and row["macd_hist"] > 0:
            bull_checks.append("MACD Bullish")
        elif row["macd"] < row["macd_signal"] and row["macd_hist"] < 0:
            bear_checks.append("MACD Bearish")

        if row["close"] > row["bb_mid"]:
            bull_checks.append("Above BB Mid")
        elif row["close"] < row["bb_mid"]:
            bear_checks.append("Below BB Mid")

        if sr_sm["near_support"] and row["close"] > row["open"]:
            bull_checks.append("Support Bounce")
        if sr_sm["near_resistance"] and row["close"] < row["open"]:
            bear_checks.append("Resistance Rejection")

        if sr_sm["vol_ratio"] >= 1.35:
            if row["close"] > row["open"]:
                bull_checks.append(f"Volume Spike ({sr_sm['vol_ratio']}x)")
            elif row["close"] < row["open"]:
                bear_checks.append(f"Volume Spike ({sr_sm['vol_ratio']}x)")

        if sr_sm["smart_money_bias"] == "BULLISH":
            bull_checks.append("Smart Money Bullish")
        elif sr_sm["smart_money_bias"] == "BEARISH":
            bear_checks.append("Smart Money Bearish")

        if len(bull_checks) >= self.min_confirmations and len(bull_checks) > len(bear_checks):
            return {
                "confirmed": True,
                "direction": "BULLISH",
                "option_type": "CE",
                "score": len(bull_checks),
                "reasons": bull_checks + sr_sm["sm_reasons"],
            }

        if len(bear_checks) >= self.min_confirmations and len(bear_checks) > len(bull_checks):
            return {
                "confirmed": True,
                "direction": "BEARISH",
                "option_type": "PE",
                "score": len(bear_checks),
                "reasons": bear_checks + sr_sm["sm_reasons"],
            }

        return {
            "confirmed": False,
            "direction": "NO_TRADE",
            "option_type": None,
            "score": max(len(bull_checks), len(bear_checks)),
            "reasons": ["Insufficient multi-indicator confirmation"],
        }

    def decide_option_action(self, option_type: str, premium: float, confirmed_bull: bool, confirmed_bear: bool) -> dict:
        low_min, low_max = self.low_prem_range
        high_min, high_max = self.high_prem_range

        if low_min <= premium <= low_max:
            zone = "LOW_PREMIUM (6-10)"
            if (option_type == "CE" and confirmed_bull) or (option_type == "PE" and confirmed_bear):
                action = "BUY"
                moneyness = "OTM"
                logic = "Low Premium (6-10) + Confirmed Momentum -> OTM BUY for fast move with tight SL."
            else:
                action = "SELL"
                moneyness = "OTM"
                logic = "Low Premium (6-10) without strong breakout -> OTM SELL for decay."
        elif high_min < premium <= high_max:
            zone = "HIGH_PREMIUM (10-30)"
            if (option_type == "CE" and confirmed_bull) or (option_type == "PE" and confirmed_bear):
                action = "BUY"
                moneyness = "ATM / ITM"
                logic = "High Premium (10-30) + Confirmed Trend -> ATM/ITM BUY for strong Delta."
            else:
                action = "SELL"
                moneyness = "ATM / ITM"
                logic = "High Premium (10-30) at rejection/range -> SELL with strict SL/hedge."
        else:
            zone = "OUT_OF_DEFINED_RANGE"
            action = "WAIT"
            moneyness = "ATM"
            logic = f"Premium {premium} is outside configured 6-10 and 10-30 zones."

        if action == "BUY":
            stop_loss = round(premium * 0.75, 2)
            target_1 = round(premium * 1.35, 2)
            target_2 = round(premium * 1.70, 2)
        elif action == "SELL":
            stop_loss = round(premium * 1.30, 2)
            target_1 = round(premium * 0.70, 2)
            target_2 = round(premium * 0.45, 2)
        else:
            stop_loss = target_1 = target_2 = None

        return {
            "premium_zone": zone,
            "moneyness": moneyness,
            "action": action,
            "entry_premium": premium,
            "stop_loss": stop_loss,
            "target_1": target_1,
            "target_2": target_2,
            "logic": logic,
        }

    def generate_signal(
        self,
        df: pd.DataFrame,
        option_ltp: float,
        pcr: float = 1.0,
        oi_shift: str = "NEUTRAL",
        strike_label: str = "",
    ) -> dict:
        ind_df = self.compute_indicators(df)
        sr_sm = self.analyze_sr_and_smart_money(ind_df, pcr=pcr, oi_shift=oi_shift)
        conf = self.get_confirmed_direction(ind_df, sr_sm)

        if not conf["confirmed"]:
            return {
                "status": "NO CONFIRMED SIGNAL",
                "spot_price": round(float(ind_df.iloc[-1]["close"]), 2),
                "confirmations_found": conf["score"],
                "required_confirmations": self.min_confirmations,
            }

        is_bull = conf["direction"] == "BULLISH"
        is_bear = conf["direction"] == "BEARISH"
        opt_type = conf["option_type"]

        if strike_label.endswith(("CE", "PE")) and not strike_label.endswith(opt_type):
            return {"status": "NO CONFIRMED SIGNAL"}

        trade_plan = self.decide_option_action(
            option_type=opt_type,
            premium=option_ltp,
            confirmed_bull=is_bull,
            confirmed_bear=is_bear,
        )

        return {
            "status": "CONFIRMED SIGNAL",
            "timestamp": now_ist().strftime("%Y-%m-%d %H:%M:%S IST"),
            "spot_price": round(float(ind_df.iloc[-1]["close"]), 2),
            "market_bias": conf["direction"],
            "instrument": f"{strike_label} ({trade_plan['moneyness']})".strip(),
            "action": trade_plan["action"],
            "premium_zone": trade_plan["premium_zone"],
            "entry_premium": trade_plan["entry_premium"],
            "stop_loss": trade_plan["stop_loss"],
            "target_1": trade_plan["target_1"],
            "target_2": trade_plan["target_2"],
            "confirmation_score": f"{conf['score']} checks passed",
            "reasons": conf["reasons"],
            "support_resistance": sr_sm,
            "logic": trade_plan["logic"],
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

        # Safe Angel One Login (Foreign IP block ho to crash na kare)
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
        # 1. Try Angel One Candles first if connected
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

        # 2. Reliable Yahoo Finance Live Nifty 5m Data (No IP block)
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
        # Agar Nifty index volume 0 ho to candle range se proxy volume banayein
        if (df["volume"] <= 0).all():
            df["volume"] = (df["high"] - df["low"]).clip(lower=1.0) * 1000.0
        return df.dropna().reset_index(drop=True)

    def find_matching_options(self, spot_price: float, min_prem: float = 6.0, max_prem: float = 30.0) -> list[dict]:
        matched = []
        ltp_map = {}

        if not self.master_df.empty:
            window = 1200 if self.index_name in ("NIFTY", "SENSEX") else 2500
            candidates = self.master_df[
                (self.master_df["strike_price"] >= spot_price - window)
                & (self.master_df["strike_price"] <= spot_price + window)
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
                for _, row in candidates.iterrows():
                    sym = str(row["symbol"])
                    tok = str(row["token"])
                    ltp = ltp_map.get(tok, 0.0)
                    if min_prem <= ltp <= max_prem:
                        opt_side = "CE" if sym.endswith("CE") else ("PE" if sym.endswith("PE") else "")
                        matched.append({
                            "symbol": sym,
                            "token": tok,
                            "strike": float(row["strike_price"]),
                            "side": opt_side,
                            "ltp": ltp,
                        })
                return matched

        # Fallback: Nearest OTM strikes with ₹8 (Low Prem) & ₹18 (High Prem) zones
        atm = round(spot_price / 50.0) * 50
        expiry_tag = "WEEKLY"
        if not self.master_df.empty:
            sample_sym = str(self.master_df["symbol"].iloc[0])
            expiry_tag = sample_sym[len(self.index_name):len(self.index_name) + 7]

        fallback_strikes = [
            (f"{self.index_name}{expiry_tag}{int(atm + 250)}CE", atm + 250, "CE", 18.0),
            (f"{self.index_name}{expiry_tag}{int(atm + 400)}CE", atm + 400, "CE", 8.0),
            (f"{self.index_name}{expiry_tag}{int(atm - 250)}PE", atm - 250, "PE", 18.0),
            (f"{self.index_name}{expiry_tag}{int(atm - 400)}PE", atm - 400, "PE", 8.0),
        ]
        for sym, strike, side, est_prem in fallback_strikes:
            matched.append({
                "symbol": sym,
                "token": "0",
                "strike": float(strike),
                "side": side,
                "ltp": est_prem,
            })
        return matched


def run_once(trader: AngelSmartTrader, bot: ProOptionsBot, last_alert=None):
    df = trader.get_candles(days_back=18)
    spot = float(df.iloc[-1]["close"])
    options = trader.find_matching_options(spot_price=spot, min_prem=6.0, max_prem=30.0)
    print(f"[{now_ist().strftime('%H:%M:%S IST')}] Spot: {spot:.2f} | Matching (₹6-₹30) strikes: {len(options)}")

    best_signals = {}
    for opt in options:
        sig = bot.generate_signal(
            df=df,
            option_ltp=opt["ltp"],
            pcr=1.0,
            oi_shift="NEUTRAL",
            strike_label=opt["symbol"],
        )
        if sig["status"] == "CONFIRMED SIGNAL":
            zone = sig["premium_zone"]
            if zone not in best_signals:
                best_signals[zone] = sig

    if not best_signals:
        ind_df = bot.compute_indicators(df)
        sr_sm = bot.analyze_sr_and_smart_money(ind_df)
        conf = bot.get_confirmed_direction(ind_df, sr_sm)
        print(f"ℹ️ Abhi koi confirmed signal nahi bana (Checks: {conf['score']}/{bot.min_confirmations})")

    for zone, sig in best_signals.items():
        key = (sig["instrument"], sig["action"], zone, round(spot, 0))
        if key != last_alert:
            last_alert = key
            print("\n✅ CONFIRMED SIGNAL:")
            for k, v in sig.items():
                print(f"  {k}: {v}")
            send_telegram_message(format_signal_for_telegram(sig))

    return last_alert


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
    bot = ProOptionsBot(low_prem_range=(6.0, 10.0), high_prem_range=(10.0, 30.0), min_confirmations=4)
    last_alert = None

    if "--once" in sys.argv:
        run_once(trader, bot, last_alert)
        return

    send_telegram_message(f"🤖 Angel One ProOptionsBot online for {trader.index_name}!")
    print("🚀 Angel One Live Bot + Telegram Alert chal raha hai...")

    while True:
        try:
            last_alert = run_once(trader, bot, last_alert)
        except KeyboardInterrupt:
            send_telegram_message("🛑 Angel One ProOptionsBot band kar diya gaya.")
            print("\n🛑 Bot band kar diya gaya.")
            break
        except Exception as e:
            print(f"⚠️ Error: {e}")

        time.sleep(20)


if __name__ == "__main__":
    main()
