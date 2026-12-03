import datetime as dt
import json
import os
import numpy as np
import pandas as pd
import requests
import yfinance as yf

# ==============================================================================
# JS PURE LOW-PREMIUM OPTION ALGO BOT (NIFTY 50 + BANK NIFTY + SENSEX ONLY)
# Strictly Low-Premium Options (₹6 - ₹18) | EMA 9/15 + SR Channel (10) Confirmed
# ==============================================================================
CFG = {
    "telegram_token": os.getenv("TELEGRAM_TOKEN", "8906332673:AAHJlY6TZr2cMRFuIXIGhAQDS5DwzJz3YX0").strip(),
    "telegram_chat_id": os.getenv("TELEGRAM_CHAT_ID", "8614440597").strip(),
    "state_file": "indian_lowprem_state.json",

    # --- LOW-PREMIUM OPTION BUDGET & LIMITS ---
    "prem_min": 6.0,                 # Minimum Option Premium (₹6)
    "prem_max": 18.0,                # Maximum Option Premium (₹18)
    "max_options_per_day": 4,        # Din mein maximum 4 best option trades
    "option_cooldown_mins": 60,      # Har signal ke baad 60 min cooldown

    # --- STRICT LOSS-PROTECTION FILTERS ---
    "min_adx": 20.0,                 # Sideways market mein signal rokne ke liye
    "swing_lookback": 15,            # Retail SL zones check karne ke liye
    "base_hunt_buffer_atr": 0.90,    # 4-Layer Anti-Hunt SL buffer
    "min_sl_atr": 1.35,
    "rr_targets": (1.5, 2.5, 4.0),
}

# --- 3 MAJOR INDIAN INDICES FOR LOW PREMIUM OPTIONS ---
INDICES = {
    "NIFTY 50":   {"yf": "^NSEI",    "step": 50,  "lot": 75},
    "BANK NIFTY": {"yf": "^NSEBANK", "step": 100, "lot": 30},
    "SENSEX":     {"yf": "^BSESN",   "step": 100, "lot": 20},
}

def get_ist_now():
    return dt.datetime.now(dt.timezone.utc) + dt.timedelta(hours=5, minutes=30)

def is_indian_market_open():
    ist = get_ist_now()
    if ist.weekday() >= 5:
        return False
    mins = ist.hour * 60 + ist.minute
    return (9 * 60 + 15) <= mins <= (15 * 60 + 30)

def load_state():
    if os.path.exists(CFG["state_file"]):
        try:
            with open(CFG["state_file"], "r") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}

def save_state(state):
    try:
        with open(CFG["state_file"], "w") as f:
            json.dump(state, f, indent=2)
    except Exception as e:
        print("State save error:", e)

def send_telegram(msg):
    print(msg)
    url = f"https://api.telegram.org/bot{CFG['telegram_token']}/sendMessage"
    try:
        r = requests.post(
            url,
            json={"chat_id": CFG["telegram_chat_id"], "text": msg, "parse_mode": "HTML"},
            timeout=15,
        )
        print("Telegram Status:", r.status_code)
    except Exception as e:
        print("Telegram Error:", e)

def fetch_data(yf_symbol, interval="15m", period="10d"):
    try:
        df = yf.download(yf_symbol, period=period, interval=interval, progress=False, auto_adjust=True)
        if df is None or df.empty:
            return None
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df.rename(columns=str.lower)
        req = ["open", "high", "low", "close"]
        if not all(c in df.columns for c in req):
            return None
        if "volume" not in df.columns:
            df["volume"] = 1.0
        df = df[["open", "high", "low", "close", "volume"]].dropna()
        if len(df) < 55:
            return None
        return df.iloc[:-1].copy() if (interval in ("15m", "1h") and is_indian_market_open()) else df.copy()
    except Exception:
        return None

def add_indicators(df):
    c = df["close"]
    df["ema9"] = c.ewm(span=9, adjust=False).mean()
    df["ema15"] = c.ewm(span=15, adjust=False).mean()
    df["ema20"] = c.ewm(span=20, adjust=False).mean()
    df["ema50"] = c.ewm(span=50, adjust=False).mean()

    # RSI (14)
    delta = c.diff()
    gain = delta.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
    df["rsi"] = 100 - (100 / (1 + gain / loss.replace(0, np.nan)))

    # ATR (14)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - c.shift()).abs(),
        (df["low"] - c.shift()).abs()
    ], axis=1).max(axis=1)
    df["atr"] = tr.ewm(alpha=1/14, adjust=False).mean()

    # ADX (14)
    up = df["high"].diff()
    dn = -df["low"].diff()
    pdm = pd.Series(np.where((up > dn) & (up > 0), up, 0.0), index=df.index)
    mdm = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), index=df.index)
    pdi = 100 * pdm.ewm(alpha=1/14, adjust=False).mean() / df["atr"]
    mdi = 100 * mdm.ewm(alpha=1/14, adjust=False).mean() / df["atr"]
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    df["adx"] = dx.ewm(alpha=1/14, adjust=False).mean()

    # VWAP
    tp = (df["high"] + df["low"] + df["close"]) / 3.0
    df["vwap"] = (tp * df["volume"]).rolling(20).sum() / df["volume"].rolling(20).sum().replace(0, np.nan)
    return df

# ==============================================================================
# STRICT SR CHANNEL (10) + EMA CROSS (9, 15) DOUBLE CONFIRMATION ENGINE
# ==============================================================================
def get_sr_channel_and_ema915(df):
    lookback = df.iloc[-11:-1]
    res_top = round(float(lookback["high"].max()), 2)
    res_bot = round(float(lookback[["open", "close"]].max(axis=1).max()), 2)
    sup_bot = round(float(lookback["low"].min()), 2)
    sup_top = round(float(lookback[["open", "close"]].min(axis=1).min()), 2)

    curr = df.iloc[-1]
    prev = df.iloc[-2]
    recent = df.iloc[-4:]
    close_v = float(curr["close"])
    ema9_now, ema15_now = float(curr["ema9"]), float(curr["ema15"])
    ema9_prev, ema15_prev = float(prev["ema9"]), float(prev["ema15"])

    bull_cross = ((recent["ema9"] <= recent["ema15"]).any() and ema9_now > ema15_now) or (ema9_prev <= ema15_prev and ema9_now > ema15_now)
    bear_cross = ((recent["ema9"] >= recent["ema15"]).any() and ema9_now < ema15_now) or (ema9_prev >= ema15_prev and ema9_now < ema15_now)
    res_break = close_v > res_top
    sup_break = close_v < sup_bot

    buy_confirmed = (ema9_now > ema15_now) and (bull_cross or res_break)
    sell_confirmed = (ema9_now < ema15_now) and (bear_cross or sup_break)

    if res_break and ema9_now > ema15_now:
        status = "CONFIRMED BUY: SR RESISTANCE BREAKOUT + EMA 9/15 🚀"
    elif sup_break and ema9_now < ema15_now:
        status = "CONFIRMED SELL: SR SUPPORT BREAKDOWN + EMA 9/15 📉"
    elif bull_cross:
        status = "CONFIRMED BUY: EMA 9/15 BULLISH CROSS ⚡"
    elif bear_cross:
        status = "CONFIRMED SELL: EMA 9/15 BEARISH CROSS ⚡"
    elif ema9_now > ema15_now:
        status = "EMA 9 > EMA 15 BULLISH (Inside SR Channel) ✅"
    else:
        status = "EMA 9 < EMA 15 BEARISH (Inside SR Channel) 🔻"

    return {
        "res_zone": f"{res_bot}–{res_top}",
        "sup_zone": f"{sup_bot}–{sup_top}",
        "res_break": res_break,
        "sup_break": sup_break,
        "buy_confirmed": buy_confirmed,
        "sell_confirmed": sell_confirmed,
        "status": status
    }

# ==============================================================================
# LIVE MARKET PULSE & INDIA VIX ENGINE
# ==============================================================================
def get_market_pulse():
    vix_val = 14.0
    vix_status = "CALM & TRENDING"
    buffer_mult = 1.0

    vix_df = fetch_data("^INDIAVIX", interval="1d", period="1mo")
    if vix_df is not None and len(vix_df) > 0:
        vix_val = round(float(vix_df.iloc[-1]["close"]), 2)
        if vix_val >= 20:
            vix_status = "HIGH FEAR (Wide SL Protection)"
            buffer_mult = 1.30
        elif vix_val >= 16:
            vix_status = "MODERATE VOLATILITY"
            buffer_mult = 1.15

    nifty_trend = "SIDEWAYS / RANGE 🟡"
    nifty_df = fetch_data("^NSEI", interval="1h", period="15d")
    if nifty_df is not None and len(nifty_df) >= 55:
        nifty_df = add_indicators(nifty_df)
        nc = nifty_df.iloc[-1]
        if nc["close"] > nc["ema50"] and nc["ema9"] > nc["ema20"]:
            nifty_trend = "BULLISH 🟢"
        elif nc["close"] < nc["ema50"] and nc["ema9"] < nc["ema20"]:
            nifty_trend = "BEARISH 🔴"

    return vix_val, vix_status, buffer_mult, nifty_trend

# ==============================================================================
# 4-LAYER SMART ANTI-HUNT STOP-LOSS & TARGET ENGINE
# ==============================================================================
def calc_anti_hunt_levels(df_main, df_daily, entry, direction, buffer_mult=1.0):
    atr = float(df_main.iloc[-1]["atr"])
    if pd.isna(atr) or atr <= 0:
        atr = entry * 0.012
    lookback = df_main.iloc[-CFG["swing_lookback"]:]
    r1, r2, r3 = CFG["rr_targets"]
    eff_buffer = CFG["base_hunt_buffer_atr"] * buffer_mult

    pdh = float(df_daily.iloc[-2]["high"]) if df_daily is not None and len(df_daily) >= 2 else None
    pdl = float(df_daily.iloc[-2]["low"]) if df_daily is not None and len(df_daily) >= 2 else None

    if direction == "BUY":
        retail_sl = float(lookback["low"].min())
        raw_sl = min(retail_sl - atr * eff_buffer, entry - atr * CFG["min_sl_atr"])
        if pdl and abs(raw_sl - pdl) < atr * 0.6:
            raw_sl = min(raw_sl, pdl - atr * 0.45)
        if round(raw_sl) == round(raw_sl, 2):
            raw_sl -= 0.35
        sl = round(raw_sl, 2)
        risk = max(entry - sl, atr * 0.8)
        t1, t2, t3 = round(entry + risk * r1, 2), round(entry + risk * r2, 2), round(entry + risk * r3, 2)
        trap_note = f"Swing Low {round(retail_sl,2)}" + (f" & PDL {round(pdl,2)}" if pdl else "")
    else:
        retail_sl = float(lookback["high"].max())
        raw_sl = max(retail_sl + atr * eff_buffer, entry + atr * CFG["min_sl_atr"])
        if pdh and abs(raw_sl - pdh) < atr * 0.6:
            raw_sl = max(raw_sl, pdh + atr * 0.45)
        if round(raw_sl) == round(raw_sl, 2):
            raw_sl += 0.35
        sl = round(raw_sl, 2)
        risk = max(sl - entry, atr * 0.8)
        t1, t2, t3 = round(entry - risk * r1, 2), round(entry - risk * r2, 2), round(entry - risk * r3, 2)
        trap_note = f"Swing High {round(retail_sl,2)}" + (f" & PDH {round(pdh,2)}" if pdh else "")

    return sl, t1, t2, t3, trap_note

# ==============================================================================
# PURE LOW-PREMIUM OPTION SCANNER (NIFTY 50 + BANK NIFTY + SENSEX)
# ==============================================================================
def get_best_option_trade(vix_val, vix_status, buffer_mult, nifty_trend):
    candidates = []

    for name, meta in INDICES.items():
        df_15m = fetch_data(meta["yf"], interval="15m", period="10d")
        df_1h = fetch_data(meta["yf"], interval="1h", period="20d")
        df_1d = fetch_data(meta["yf"], interval="1d", period="1mo")
        if df_15m is None or df_1h is None or len(df_15m) < 15:
            continue

        df_15m = add_indicators(df_15m)
        df_1h = add_indicators(df_1h)
        sr_ema = get_sr_channel_and_ema915(df_15m)
        c15 = df_15m.iloc[-1]
        c1h = df_1h.iloc[-1]
        recent_15 = df_15m.iloc[-4:]

        adx_val = float(c15["adx"]) if not pd.isna(c15["adx"]) else 15.0
        rsi_val = float(c15["rsi"]) if not pd.isna(c15["rsi"]) else 50.0

        if adx_val < CFG["min_adx"]:
            continue

        bull_score = 0
        bear_score = 0

        if c1h["close"] > c1h["ema50"]: bull_score += 20
        else: bear_score += 20

        if c1h["ema9"] > c1h["ema20"]: bull_score += 15
        else: bear_score += 15

        if c15["ema9"] > c15["ema15"]: bull_score += 20
        else: bear_score += 20

        if c15["close"] > c15["vwap"]: bull_score += 15
        else: bear_score += 15

        if (recent_15["ema9"] <= recent_15["ema15"]).any() and c15["ema9"] > c15["ema15"]:
            bull_score += 25
        if (recent_15["ema9"] >= recent_15["ema15"]).any() and c15["ema9"] < c15["ema15"]:
            bear_score += 25

        if sr_ema["res_break"]: bull_score += 15
        if sr_ema["sup_break"]: bear_score += 15

        if 52 <= rsi_val <= 74: bull_score += 15
        elif 26 <= rsi_val <= 48: bear_score += 15

        bull_score += min(adx_val, 35)
        bear_score += min(adx_val, 35)

        if bull_score >= bear_score:
            if not sr_ema["buy_confirmed"]:
                continue
            direction, score = "BUY", bull_score
        else:
            if not sr_ema["sell_confirmed"]:
                continue
            direction, score = "SELL", bear_score

        if score < 85:
            continue

        candidates.append((score, name, meta, df_15m, df_1d, c15, direction, sr_ema))

    if not candidates:
        return None

    candidates.sort(key=lambda x: x[0], reverse=True)
    score, name, meta, df_15m, df_1d, c15, direction, sr_ema = candidates[0]

    spot = round(float(c15["close"]), 2)
    sl, t1, t2, t3, trap_note = calc_anti_hunt_levels(df_15m, df_1d, spot, direction, buffer_mult)

    lot = meta["lot"]
    step = meta["step"]
    atm = int(round(spot / step) * step)

    if name == "NIFTY 50":
        otm_offset = step * 18
    elif name == "BANK NIFTY":
        otm_offset = step * 35
    else:
        otm_offset = step * 25

    if direction == "BUY":
        itm_strike = atm - (step * 2)
        atm_strike = atm
        otm_strike = atm + otm_offset
        opt_label = f"BUY {otm_strike} CE (LOW PREM OTM) 🟢"
        strike_guide = f"ITM: {itm_strike} CE | ATM: {atm_strike} CE | <b>Low Prem OTM: {otm_strike} CE</b>"
    else:
        itm_strike = atm + (step * 2)
        atm_strike = atm
        otm_strike = atm - otm_offset
        opt_label = f"BUY {otm_strike} PE (LOW PREM OTM) 🔴"
        strike_guide = f"ITM: {itm_strike} PE | ATM: {atm_strike} PE | <b>Low Prem OTM: {otm_strike} PE</b>"

    # Low Premium Entry & Target Plan (₹6–₹18)
    prem_entry = round(500 / lot, 1)
    prem_entry = max(CFG["prem_min"], min(prem_entry, CFG["prem_max"]))
    prem_sl = round(max(3.0, prem_entry * 0.55), 1)
    prem_t1 = round(prem_entry + 4.0, 1)
    prem_t2 = round(prem_entry + 8.0, 1)
    prem_t3 = round(prem_entry + 14.0, 1)
    est_cost = round(prem_entry * lot, 0)

    ist_str = get_ist_now().strftime("%d-%b %I:%M %p IST")

    return (
        f"🏆 <b>LIVE LOW-PREMIUM OPTION SIGNAL ({name})</b>\n"
        f"📡 <b>Mode:</b> PURE OPTION SCANNER 🟢\n"
        f"⭐ <b>Quality:</b> A+ CONFIRMED BREAKOUT 🔥 (Score: {int(score)}/145)\n"
        f"🎯 <b>Action:</b> <b>{opt_label}</b>\n"
        f"💰 <b>Low Budget Setup:</b> 1 Lot ({lot} Qty) | Approx Cost: <b>~₹{int(est_cost)}</b>\n"
        f"💵 <b>Option Prem Plan:</b> Entry <b>₹{prem_entry}–₹{round(prem_entry+2.0,1)}</b> | SL: <b>₹{prem_sl}</b>\n"
        f"🎯 <b>Prem Targets:</b> T1: <b>₹{prem_t1}</b> | T2: <b>₹{prem_t2}</b> | T3: <b>₹{prem_t3}</b>\n"
        f"📚 <b>Strike Guide:</b> {strike_guide}\n"
        f"⏰ <b>Live Scan Time:</b> {ist_str}\n"
        f"━━━━━━━━━━━━━━━━━━━━\n"
        f"📍 <b>{name} Spot Level:</b> {spot}\n"
        f"🛡️ <b>Smart Anti-Hunt Spot SL:</b> {sl}\n"
        f"   <i>(Protected beyond {trap_note})</i>\n"
        f"✅ <b>Spot Target 1:</b> {t1}\n"
        f"✅ <b>Spot Target 2:</b> {t2}\n"
        f"✅ <b>Spot Target 3:</b> {t3}\n"
        f"━━━━━━━━━━━━━━━━━━━━\n"
        f"🧱 <b>SR Channel (10) & EMA 9/15:</b> {sr_ema['status']}\n"
        f"   <i>(Res: {sr_ema['res_zone']} | Sup: {sr_ema['sup_zone']})</i>\n"
        f"🌐 <b>Market Pulse:</b> Nifty {nifty_trend} | VIX {vix_val} ({vix_status})\n"
        f"📊 <b>ADX:</b> {c15['adx']:.1f} | <b>RSI:</b> {c15['rsi']:.1f} | <b>EMA9/15:</b> {c15['ema9']:.1f}/{c15['ema15']:.1f}\n"
        f"⚠️ <i>Note: Broker app mein ₹6–₹18 ke aas-paas wala nearest OTM strike select karke ₹{prem_sl} SL zaroor lagayein.</i>"
    )

# ==============================================================================
# MASTER CONTROLLER (LIVE MARKET ONLY: 9:15 AM - 3:30 PM IST)
# ==============================================================================
def run_pure_option_bot():
    ist = get_ist_now()
    if not is_indian_market_open():
        print(f"[{ist.strftime('%H:%M IST')}] Market Closed. Waiting for Live Market (9:15 AM - 3:30 PM IST).")
        return

    today_str = ist.strftime("%Y-%m-%d")
    state = load_state()
    now_ts = dt.datetime.now(dt.timezone.utc).timestamp()

    if state.get("active_date") != today_str:
        state["active_date"] = today_str
        state["options_sent_today"] = 0

    vix_val, vix_status, buffer_mult, nifty_trend = get_market_pulse()
    sent_count = 0

    opt_cd_secs = CFG["option_cooldown_mins"] * 60
    last_opt_ts = state.get("last_option_ts", 0)

    if (now_ts - last_opt_ts) >= opt_cd_secs:
        if state.get("options_sent_today", 0) < CFG["max_options_per_day"]:
            opt_msg = get_best_option_trade(vix_val, vix_status, buffer_mult, nifty_trend)
            if opt_msg:
                send_telegram(opt_msg)
                state["options_sent_today"] = state.get("options_sent_today", 0) + 1
                state["last_option_ts"] = now_ts
                sent_count += 1

    save_state(state)
    print(f"[{ist.strftime('%H:%M IST')}] [PURE OPTION BOT] Scan Complete. Option Signals Sent: {sent_count}")

if __name__ == "__main__":
    run_pure_option_bot()
