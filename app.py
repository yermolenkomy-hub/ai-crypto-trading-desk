import io
import time
from datetime import datetime, timezone

import pandas as pd
import requests
import streamlit as st

BASE = "https://fapi.binance.com"
TIMEFRAMES = ["15m", "1h", "4h"]
DEFAULT_WATCHLIST = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT", "DOGEUSDT", "LINKUSDT", "AVAXUSDT"]

st.set_page_config(page_title="AI Crypto Trading Desk", page_icon="📊", layout="wide")
st.title("📊 AI Crypto Trading Desk")
st.caption("Binance USDⓈ-M Futures · Только публичные рыночные данные · Без выставления ордеров")

st.warning(
    "Инструмент для исследования и paper trading. Он не отправляет ордера и не является "
    "персональной инвестиционной рекомендацией. Все уровни и индикаторы требуют проверки."
)

@st.cache_data(ttl=30, show_spinner=False)
def get_json(path, params=None):
    response = requests.get(
        BASE + path,
        params=params or {},
        timeout=15,
        headers={"User-Agent": "Mozilla/5.0"}
    )

    if response.status_code in (418, 429):
        retry_after = response.headers.get("Retry-After", "not provided")
        details = response.text[:300].replace("\n", " ")
        raise RuntimeError(
            f"Binance HTTP {response.status_code}; "
            f"Retry-After={retry_after}; response={details}"
        )

    response.raise_for_status()
    return response.json()

def candles(symbol, interval, limit=300):
    raw = get_json("/fapi/v1/klines", {"symbol": symbol, "interval": interval, "limit": limit})
    cols = ["open_time","open","high","low","close","volume","close_time","quote_volume",
            "trades","taker_buy_base","taker_buy_quote","ignore"]
    df = pd.DataFrame(raw, columns=cols)
    for c in ["open","high","low","close","volume","quote_volume","taker_buy_base","taker_buy_quote"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["open_time"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    df["close_time"] = pd.to_datetime(df["close_time"], unit="ms", utc=True)
    # Exclude the still-forming last candle to avoid look-ahead / premature signals.
    now = pd.Timestamp.now(tz="UTC")
    df = df[df["close_time"] < now].copy()
    return df

def enrich(df):
    d = df.copy()
    d["ema20"] = d["close"].ewm(span=20, adjust=False).mean()
    d["ema50"] = d["close"].ewm(span=50, adjust=False).mean()
    d["ema200"] = d["close"].ewm(span=200, adjust=False).mean()
    delta = d["close"].diff()
    gain = delta.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
    rs = gain / loss.replace(0, pd.NA)
    d["rsi14"] = 100 - (100 / (1 + rs))
    tr = pd.concat([
        d["high"] - d["low"],
        (d["high"] - d["close"].shift()).abs(),
        (d["low"] - d["close"].shift()).abs()
    ], axis=1).max(axis=1)
    d["atr14"] = tr.ewm(alpha=1/14, adjust=False).mean()
    d["vol_sma20"] = d["volume"].rolling(20).mean()
    d["vol_ratio"] = d["volume"] / d["vol_sma20"]
    d["taker_buy_ratio"] = d["taker_buy_base"] / d["volume"].replace(0, pd.NA)
    return d

def fmt(x, digits=4):
    try:
        return f"{float(x):,.{digits}f}"
    except Exception:
        return "н/д"

def market_snapshot(symbol):
    premium = get_json("/fapi/v1/premiumIndex", {"symbol": symbol})
    oi = get_json("/fapi/v1/openInterest", {"symbol": symbol})
    funding = get_json("/fapi/v1/fundingRate", {"symbol": symbol, "limit": 5})
    try:
        ratio = get_json("/futures/data/globalLongShortAccountRatio",
                         {"symbol": symbol, "period": "1h", "limit": 5})
    except Exception:
        ratio = []
    try:
        oi_hist = get_json("/futures/data/openInterestHist",
                           {"symbol": symbol, "period": "1h", "limit": 6})
    except Exception:
        oi_hist = []
    return premium, oi, funding, ratio, oi_hist

with st.sidebar:
    st.header("Настройки")
    watch_text = st.text_area("Список USDT perpetual-пар", ",".join(DEFAULT_WATCHLIST), height=130)
    watchlist = [x.strip().upper() for x in watch_text.split(",") if x.strip()]
    selected = st.selectbox("Актив для подробного анализа", watchlist or DEFAULT_WATCHLIST)
    timeframe = st.selectbox("График", TIMEFRAMES, index=0)
    refresh = st.button("🔄 Обновить данные")
    st.caption("Кэш обновляется примерно каждые 30 секунд. Не используйте приложение как источник исполнения.")

if refresh:
    st.cache_data.clear()

try:
    exchange_info = get_json("/fapi/v1/exchangeInfo")
    valid_symbols = {s["symbol"] for s in exchange_info.get("symbols", [])
                     if s.get("contractType") == "PERPETUAL"
                     and s.get("quoteAsset") == "USDT"
                     and s.get("status") == "TRADING"}
    tickers = [
    get_json("/fapi/v1/ticker/24hr", {"symbol": s})
    for s in DEFAULT_WATCHLIST
]
    ticker_map = {t["symbol"]: t for t in tickers}
except Exception as e:
    st.error(f"Не удалось получить данные Binance: {e}")
    st.stop()

active = [s for s in watchlist if s in valid_symbols and s in ticker_map]
if not active:
    st.error("В списке нет доступных USDT perpetual-контрактов. Проверьте тикеры.")
    st.stop()

st.subheader("Рыночный скрининг")
rows = []
for sym in active:
    t = ticker_map[sym]
    try:
        px = float(t["lastPrice"])
        change = float(t["priceChangePercent"])
        qvol = float(t["quoteVolume"])
        rows.append({"Пара": sym, "Цена": px, "Изменение 24ч, %": change,
                     "Оборот 24ч, USDT": qvol})
    except Exception:
        continue

screen = pd.DataFrame(rows).sort_values("Оборот 24ч, USDT", ascending=False)
st.dataframe(
    screen.style.format({"Цена":"{:,.6g}", "Изменение 24ч, %":"{:+.2f}",
                         "Оборот 24ч, USDT":"{:,.0f}"}),
    use_container_width=True, hide_index=True
)
st.download_button("Скачать скрининг CSV", screen.to_csv(index=False).encode("utf-8-sig"),
                   "market_scanner.csv", "text/csv")

st.divider()
st.subheader(f"Подробный анализ: {selected}")
try:
    premium, oi, funding, ratio, oi_hist = market_snapshot(selected)
    d = enrich(candles(selected, timeframe))
    if d.empty:
        st.error("Недостаточно закрытых свечей.")
        st.stop()

    last = d.iloc[-1]
    prev = d.iloc[-2] if len(d) > 1 else last
    a, b, c, e = st.columns(4)
    a.metric("Mark Price", fmt(premium.get("markPrice"), 2))
    b.metric("Изменение последней закрытой свечи",
             f"{(last.close / prev.close - 1) * 100:+.2f}%")
    c.metric("RSI 14", fmt(last.rsi14, 1))
    e.metric("ATR 14", fmt(last.atr14, 4))

    st.markdown("**Технический контекст (не торговый сигнал)**")
    trend = "Выше EMA20 и EMA50" if last.close > last.ema20 and last.ema20 > last.ema50 else \
            "Ниже EMA20 и EMA50" if last.close < last.ema20 and last.ema20 < last.ema50 else "Смешанная структура"
    st.write(f"- EMA-контекст: **{trend}**")
    st.write(f"- Объём / средний объём 20 свечей: **{fmt(last.vol_ratio, 2)}x**")
    st.write(f"- Доля taker buy в объёме последней свечи: **{fmt(last.taker_buy_ratio * 100, 1)}%**")
    st.write(f"- Последняя закрытая свеча: **{last.close_time} UTC**")

    st.markdown("**Данные деривативов Binance**")
    f1, f2, f3 = st.columns(3)
    f1.metric("Open Interest (контракты)", fmt(oi.get("openInterest"), 2))
    f2.metric("Последний Funding Rate", fmt(funding[-1]["fundingRate"] if funding else None, 6))
    f3.metric("Mark / Index basis", fmt(
        (float(premium["markPrice"]) / float(premium["indexPrice"]) - 1) * 100, 4) + "%")

    if ratio:
        st.write("Global Long/Short Account Ratio (последние наблюдения)")
        rdf = pd.DataFrame(ratio)
        rdf["timestamp"] = pd.to_datetime(rdf["timestamp"], unit="ms", utc=True)
        rdf["longShortRatio"] = pd.to_numeric(rdf["longShortRatio"])
        st.dataframe(rdf[["timestamp","longShortRatio","longAccount","shortAccount"]].tail(),
                     use_container_width=True, hide_index=True)
    else:
        st.info("Long/Short Ratio недоступен для этого запроса или пары.")

    if oi_hist:
        odf = pd.DataFrame(oi_hist)
        odf["timestamp"] = pd.to_datetime(odf["timestamp"], unit="ms", utc=True)
        odf["sumOpenInterestValue"] = pd.to_numeric(odf["sumOpenInterestValue"])
        st.line_chart(odf.set_index("timestamp")["sumOpenInterestValue"],
                      y_label="Open Interest value (USDT)")

    st.markdown("**График закрытий и EMA**")
    chart = d.set_index("open_time")[["close","ema20","ema50","ema200"]].tail(200)
    st.line_chart(chart, use_container_width=True)

    st.markdown("**Последние свечи**")
    view = d[["open_time","open","high","low","close","volume","rsi14","atr14","vol_ratio"]].tail(30)
    st.dataframe(view.sort_values("open_time", ascending=False), use_container_width=True, hide_index=True)

    # Export one analysis package for manual upload to ChatGPT.
    package = io.StringIO()
    d.tail(250).to_csv(package, index=False)
    st.download_button(f"Скачать свечи {selected} {timeframe} для анализа",
                       package.getvalue().encode("utf-8-sig"),
                       f"{selected}_{timeframe}_candles.csv", "text/csv")
except Exception as e:
    st.error(f"Ошибка при получении данных по {selected}: {e}")

st.divider()
st.subheader("Ручная передача данных в ChatGPT")
st.write(
    "Скачайте CSV свечей, приложите его в отдельный чат ChatGPT и используйте промпт "
    "из папки prompts. Данные OI/Funding/Long-Short из этого дашборда можно передать "
    "скриншотом или скопировать текстом."
)
st.info(
    "Ограничения первой версии: нет footprint, полной исторической CVD, межбиржевой "
    "ликвидационной карты и автоматического вызова модели. Для них нужны отдельные "
    "поставщики данных/интеграции. Приложение не отправляет ордера."
)
