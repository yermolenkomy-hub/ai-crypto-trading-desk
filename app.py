import io
import json
import time
import zipfile
from datetime import datetime, timezone, timedelta

import pandas as pd
import requests
import streamlit as st
import websocket
from websocket import WebSocketTimeoutException

# Binance USDⓈ-M Futures public market-data endpoints. No API keys are used.
REST_BASE = "https://fapi.binance.com"
WS_BASE = "wss://fstream.binance.com/market/stream?streams="
VISION_BASE = "https://data.binance.vision/data/futures/um"
TIMEFRAMES = ["15m", "1h", "4h"]
DEFAULT_WATCHLIST = [
    "BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT",
    "XRPUSDT", "DOGEUSDT", "LINKUSDT", "AVAXUSDT",
]
KLINE_COLUMNS = [
    "open_time", "open", "high", "low", "close", "volume", "close_time",
    "quote_volume", "trades", "taker_buy_base", "taker_buy_quote", "ignore",
]

st.set_page_config(page_title="AI Crypto Trading Desk", page_icon="📊", layout="wide")
st.title("📊 AI Crypto Trading Desk")
st.caption("Binance USDⓈ-M Futures · Публичные рыночные данные · Без выставления ордеров")
st.warning(
    "Инструмент предназначен для исследований и paper trading. Он не отправляет ордера. "
    "Проверяйте свежесть данных, комиссии, проскальзывание и риск самостоятельно."
)
st.info(
    "Свечи и деривативные метрики сначала запрашиваются через публичный Futures REST API. "
    "Если REST недоступен, свечи могут подгружаться из Binance Vision; архивы публикуются с задержкой. "
    "Приложение явно показывает источник и время последнего обновления."
)


def utc_now():
    return datetime.now(timezone.utc)


def fmt(value, digits=4):
    try:
        if value is None or pd.isna(value):
            return "н/д"
        return f"{float(value):,.{digits}f}"
    except (TypeError, ValueError):
        return "н/д"


def request_json(path, params=None, timeout=12):
    """One public REST request. Do not retry 418/429: respect Binance IP limits."""
    url = REST_BASE + path
    response = requests.get(
        url,
        params=params or {},
        timeout=timeout,
        headers={"User-Agent": "AI-Crypto-Trading-Desk/4.0"},
    )
    if response.status_code in (418, 429):
        raise RuntimeError(
            f"Binance вернул HTTP {response.status_code}. Это ограничение запросов/IP. "
            "Повторные запросы автоматически не выполняются; попробуйте позже."
        )
    response.raise_for_status()
    return response.json()


@st.cache_data(ttl=15, show_spinner=False)
def get_live_snapshot(symbols, selected, interval):
    streams = [f"{symbol.lower()}@ticker" for symbol in symbols]
    streams.extend([f"{selected.lower()}@kline_{interval}", f"{selected.lower()}@markPrice@1s"])
    url = WS_BASE + "/".join(streams)
    ticker_map, live_kline, mark_price, errors = {}, None, None, []
    ws = None
    try:
        ws = websocket.create_connection(url, timeout=3, enable_multithread=True)
        deadline = time.monotonic() + 7
        while time.monotonic() < deadline:
            try:
                raw = ws.recv()
            except WebSocketTimeoutException:
                continue
            if not raw:
                continue
            message = json.loads(raw)
            data = message.get("data", message)
            event = data.get("e")
            if event == "24hrTicker" and data.get("s"):
                ticker_map[data["s"]] = data
            elif event == "kline":
                live_kline = data.get("k")
            elif event == "markPriceUpdate":
                mark_price = data
            if len(ticker_map) >= len(symbols) and live_kline and mark_price:
                break
    except Exception as exc:
        errors.append(f"WebSocket: {type(exc).__name__}: {exc}")
    finally:
        if ws is not None:
            try:
                ws.close()
            except Exception:
                pass
    return {
        "tickers": ticker_map,
        "kline": live_kline,
        "mark_price": mark_price,
        "errors": errors,
        "received_at": utc_now().isoformat(),
    }


@st.cache_data(ttl=60, show_spinner=False)
def load_rest_candles(symbol, interval, limit=1200):
    """Fetch recent candles from Futures REST, including today's already-closed bars."""
    rows = request_json("/fapi/v1/klines", {"symbol": symbol, "interval": interval, "limit": limit})
    if not isinstance(rows, list) or not rows:
        return pd.DataFrame(columns=KLINE_COLUMNS)
    df = pd.DataFrame(rows, columns=KLINE_COLUMNS)
    for col in [
        "open_time", "close_time", "open", "high", "low", "close", "volume",
        "quote_volume", "trades", "taker_buy_base", "taker_buy_quote", "ignore",
    ]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["open_time"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    df["close_time"] = pd.to_datetime(df["close_time"], unit="ms", utc=True)
    # Never treat the currently-forming candle as a closed signal.
    df = df[df["close_time"] < pd.Timestamp.now(tz="UTC")].copy()
    return df.dropna(subset=["open_time", "close", "close_time"]).drop_duplicates("open_time").sort_values("open_time").tail(limit).reset_index(drop=True)


@st.cache_data(ttl=300, show_spinner=False)
def download_archive_file(url):
    response = requests.get(url, timeout=25, headers={"User-Agent": "AI-Crypto-Trading-Desk/4.0"})
    if response.status_code == 404:
        return None
    if response.status_code in (418, 429):
        raise RuntimeError(f"Binance Vision вернул HTTP {response.status_code}; запрос остановлен.")
    response.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        csv_names = [name for name in archive.namelist() if name.lower().endswith(".csv")]
        if not csv_names:
            raise ValueError("В ZIP-архиве не найден CSV-файл.")
        with archive.open(csv_names[0]) as csv_file:
            return csv_file.read()


def parse_kline_csv(content):
    if content is None:
        return pd.DataFrame(columns=KLINE_COLUMNS)
    raw = pd.read_csv(io.BytesIO(content), header=None)
    if not raw.empty and str(raw.iloc[0, 0]).strip().lower() in ("open_time", "open time"):
        raw = raw.iloc[1:].copy()
    if raw.shape[1] < 12:
        raise ValueError(f"Неожиданный формат свечного CSV: {raw.shape[1]} столбцов.")
    raw = raw.iloc[:, :12]
    raw.columns = KLINE_COLUMNS
    for col in [
        "open_time", "close_time", "open", "high", "low", "close", "volume",
        "quote_volume", "trades", "taker_buy_base", "taker_buy_quote", "ignore",
    ]:
        raw[col] = pd.to_numeric(raw[col], errors="coerce")
    raw = raw.dropna(subset=["open_time", "close_time", "close"])
    raw["open_time"] = pd.to_datetime(raw["open_time"], unit="ms", utc=True)
    raw["close_time"] = pd.to_datetime(raw["close_time"], unit="ms", utc=True)
    return raw


@st.cache_data(ttl=1800, show_spinner=False)
def load_archive_candles(symbol, interval):
    """Fallback history. Request daily files through today; a missing/incomplete file is harmless."""
    today = utc_now().date()
    frames = []
    # Three completed monthly archives provide enough lookback for EMA200 on 15m/1h/4h.
    first_month = (today.replace(day=1) - timedelta(days=1)).replace(day=1)
    month_dates = []
    cursor = first_month
    for _ in range(3):
        month_dates.append(cursor)
        cursor = (cursor - timedelta(days=1)).replace(day=1)
    for month_date in reversed(month_dates):
        month = month_date.strftime("%Y-%m")
        url = f"{VISION_BASE}/monthly/klines/{symbol}/{interval}/{symbol}-{interval}-{month}.zip"
        try:
            content = download_archive_file(url)
            if content:
                frames.append(parse_kline_csv(content))
        except Exception:
            continue

    day = today.replace(day=1)
    while day <= today:  # include today's archive if Binance has published it already
        day_text = day.strftime("%Y-%m-%d")
        url = f"{VISION_BASE}/daily/klines/{symbol}/{interval}/{symbol}-{interval}-{day_text}.zip"
        try:
            content = download_archive_file(url)
            if content:
                frames.append(parse_kline_csv(content))
        except Exception:
            pass
        day += timedelta(days=1)

    if not frames:
        return pd.DataFrame(columns=KLINE_COLUMNS)
    df = pd.concat(frames, ignore_index=True)
    df = df.drop_duplicates(subset=["open_time"]).sort_values("open_time")
    df = df[df["close_time"] < pd.Timestamp.now(tz="UTC")].copy()
    return df.tail(1200).reset_index(drop=True)


@st.cache_data(ttl=60, show_spinner=False)
def load_candles(symbol, interval):
    """REST is primary for current-day data; Binance Vision is fallback for history."""
    rest_error = None
    try:
        rest_df = load_rest_candles(symbol, interval)
        if not rest_df.empty:
            return rest_df, "Binance Futures REST API", None
        rest_error = "REST API вернул пустой набор свечей."
    except Exception as exc:
        rest_error = f"REST API: {type(exc).__name__}: {exc}"
    try:
        archive_df = load_archive_candles(symbol, interval)
        if not archive_df.empty:
            return archive_df, "Binance Vision (резервный архив)", rest_error
        return archive_df, "Нет данных", rest_error or "Архив не содержит свечей."
    except Exception as exc:
        return pd.DataFrame(columns=KLINE_COLUMNS), "Нет данных", f"{rest_error}; архив: {type(exc).__name__}: {exc}"


@st.cache_data(ttl=60, show_spinner=False)
def load_derivatives(symbol):
    """Load current OI, recent OI history, funding history, premium index and long/short ratio."""
    result = {"oi_now": None, "oi_history": pd.DataFrame(), "funding": pd.DataFrame(),
              "premium": None, "long_short": pd.DataFrame(), "errors": []}

    try:
        result["oi_now"] = request_json("/fapi/v1/openInterest", {"symbol": symbol})
    except Exception as exc:
        result["errors"].append(f"Текущий OI: {type(exc).__name__}: {exc}")

    try:
        rows = request_json("/futures/data/openInterestHist", {"symbol": symbol, "period": "5m", "limit": 500})
        oi = pd.DataFrame(rows)
        if not oi.empty:
            oi["timestamp"] = pd.to_datetime(pd.to_numeric(oi["timestamp"]), unit="ms", utc=True)
            for col in ["sumOpenInterest", "sumOpenInterestValue"]:
                if col in oi:
                    oi[col] = pd.to_numeric(oi[col], errors="coerce")
            result["oi_history"] = oi.sort_values("timestamp")
    except Exception as exc:
        result["errors"].append(f"История OI: {type(exc).__name__}: {exc}")

    try:
        premium = request_json("/fapi/v1/premiumIndex", {"symbol": symbol})
        result["premium"] = premium
    except Exception as exc:
        result["errors"].append(f"Mark Price/Funding сейчас: {type(exc).__name__}: {exc}")

    try:
        rows = request_json("/fapi/v1/fundingRate", {"symbol": symbol, "limit": 100})
        funding = pd.DataFrame(rows)
        if not funding.empty:
            funding["fundingTime"] = pd.to_datetime(pd.to_numeric(funding["fundingTime"]), unit="ms", utc=True)
            funding["fundingRate"] = pd.to_numeric(funding["fundingRate"], errors="coerce")
            funding["markPrice"] = pd.to_numeric(funding["markPrice"], errors="coerce")
            result["funding"] = funding.sort_values("fundingTime")
    except Exception as exc:
        result["errors"].append(f"История Funding: {type(exc).__name__}: {exc}")

    try:
        rows = request_json("/futures/data/globalLongShortAccountRatio", {"symbol": symbol, "period": "5m", "limit": 100})
        ls = pd.DataFrame(rows)
        if not ls.empty:
            ls["timestamp"] = pd.to_datetime(pd.to_numeric(ls["timestamp"]), unit="ms", utc=True)
            for col in ["longShortRatio", "longAccount", "shortAccount"]:
                if col in ls:
                    ls[col] = pd.to_numeric(ls[col], errors="coerce")
            result["long_short"] = ls.sort_values("timestamp")
    except Exception as exc:
        result["errors"].append(f"Long/Short Ratio: {type(exc).__name__}: {exc}")

    result["loaded_at"] = utc_now().isoformat()
    return result


def enrich(df):
    d = df.copy()
    for col in ["open", "high", "low", "close", "volume", "taker_buy_base"]:
        d[col] = pd.to_numeric(d[col], errors="coerce")
    d["ema20"] = d["close"].ewm(span=20, adjust=False).mean()
    d["ema50"] = d["close"].ewm(span=50, adjust=False).mean()
    d["ema200"] = d["close"].ewm(span=200, adjust=False).mean()
    delta = d["close"].diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    rs = gain / loss.replace(0, pd.NA)
    d["rsi14"] = 100 - (100 / (1 + rs))
    true_range = pd.concat([
        d["high"] - d["low"],
        (d["high"] - d["close"].shift()).abs(),
        (d["low"] - d["close"].shift()).abs(),
    ], axis=1).max(axis=1)
    d["atr14"] = true_range.ewm(alpha=1 / 14, adjust=False).mean()
    d["vol_sma20"] = d["volume"].rolling(20).mean()
    d["vol_ratio"] = d["volume"] / d["vol_sma20"].replace(0, pd.NA)
    d["taker_buy_ratio"] = d["taker_buy_base"] / d["volume"].replace(0, pd.NA)
    return d


with st.sidebar:
    st.header("Настройки")
    watch_text = st.text_area("Список USDT perpetual-пар", ",".join(DEFAULT_WATCHLIST), height=130)
    watchlist = list(dict.fromkeys(x.strip().upper() for x in watch_text.split(",") if x.strip()))[:20]
    if not watchlist:
        watchlist = DEFAULT_WATCHLIST.copy()
    selected = st.selectbox("Актив для подробного анализа", watchlist)
    timeframe = st.selectbox("Таймфрейм", TIMEFRAMES, index=0)
    st.caption("Исторические свечи: REST API → резерв Binance Vision. Формирующаяся свеча исключается из сигналов.")
    refresh_live = st.button("🔄 Обновить live-данные", use_container_width=True)
    refresh_history = st.button("📚 Обновить исторические данные", use_container_width=True)

if refresh_live or refresh_history:
    get_live_snapshot.clear()
    load_rest_candles.clear()
    load_candles.clear()
    load_derivatives.clear()
    if refresh_history:
        download_archive_file.clear()
        load_archive_candles.clear()
    st.rerun()

with st.spinner("Получаем live-данные через Binance WebSocket…"):
    snapshot = get_live_snapshot(tuple(watchlist), selected, timeframe)
for error in snapshot["errors"]:
    st.warning(error)

if snapshot["tickers"]:
    st.success(f"Live-котировки получены: {len(snapshot['tickers'])} из {len(watchlist)} пар. Время получения: {snapshot['received_at']} UTC")
    rows = []
    for symbol in watchlist:
        ticker = snapshot["tickers"].get(symbol)
        if ticker:
            rows.append({
                "Пара": symbol,
                "Последняя цена": pd.to_numeric(ticker.get("c"), errors="coerce"),
                "Изменение 24ч, %": pd.to_numeric(ticker.get("P"), errors="coerce"),
                "Оборот 24ч, USDT": pd.to_numeric(ticker.get("q"), errors="coerce"),
            })
    scanner = pd.DataFrame(rows)
    if not scanner.empty:
        st.subheader("Live-скрининг фьючерсов USDⓈ-M")
        st.dataframe(scanner.sort_values("Оборот 24ч, USDT", ascending=False).style.format({
            "Последняя цена": "{:,.6g}", "Изменение 24ч, %": "{:+.2f}", "Оборот 24ч, USDT": "{:,.0f}"
        }), use_container_width=True, hide_index=True)
        st.download_button("Скачать live-скрининг CSV", scanner.to_csv(index=False).encode("utf-8-sig"),
                           "market_scanner_live.csv", "text/csv")
else:
    st.warning("Live-котировки не получены. Исторические данные можно проверить отдельно.")

st.divider()
st.subheader(f"Live-данные: {selected}")
mark_ws = snapshot.get("mark_price") or {}
live_kline = snapshot.get("kline") or {}
if mark_ws:
    c1, c2, c3 = st.columns(3)
    c1.metric("Mark Price", fmt(mark_ws.get("p"), 2))
    c2.metric("Index Price", fmt(mark_ws.get("i"), 2))
    c3.metric("Funding Rate (live)", fmt(float(mark_ws.get("r", 0)) * 100, 5) + "%")
    if mark_ws.get("T"):
        st.caption("Следующее финансирование: " + datetime.fromtimestamp(mark_ws["T"] / 1000, tz=timezone.utc).isoformat())
if live_kline:
    st.markdown("**Текущая формирующаяся свеча — не использовать как закрытый сигнал**")
    st.json({
        "Интервал": live_kline.get("i"), "Открытие": live_kline.get("o"),
        "Текущая цена": live_kline.get("c"), "Максимум": live_kline.get("h"),
        "Минимум": live_kline.get("l"), "Объём": live_kline.get("v"),
        "Свеча закрыта": live_kline.get("x"),
    })

st.divider()
st.subheader("Исторические свечи и технические индикаторы")
with st.spinner(f"Загружаем {selected} {timeframe}: REST API, затем резервный архив…"):
    candles, candle_source, candle_error = load_candles(selected, timeframe)
if candle_error:
    st.warning("Основной источник: " + candle_error)
if candles.empty:
    st.error("Не удалось получить исторические свечи ни через REST API, ни из архива. Торговые сигналы отключены.")
else:
    df = enrich(candles)
    last = df.iloc[-1]
    previous = df.iloc[-2] if len(df) > 1 else last
    latest_close_time = pd.to_datetime(last["close_time"], utc=True)
    age_minutes = max(0, (pd.Timestamp.now(tz="UTC") - latest_close_time).total_seconds() / 60)
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Последняя закрытая цена", fmt(last["close"], 2))
    col2.metric("Изменение свечи", f"{(last['close'] / previous['close'] - 1) * 100:+.2f}%")
    col3.metric("RSI 14", fmt(last["rsi14"], 1))
    col4.metric("ATR 14", fmt(last["atr14"], 4))
    st.caption(f"Источник: {candle_source} · Последняя закрытая свеча: {latest_close_time.isoformat()} UTC · Возраст закрытия: {age_minutes:.1f} мин · Свечей: {len(df)}")
    expected_minutes = {"15m": 15, "1h": 60, "4h": 240}[timeframe]
    if age_minutes > expected_minutes * 2:
        st.error("ИСТОРИЧЕСКИЕ ДАННЫЕ УСТАРЕЛИ: последняя закрытая свеча старше двух интервалов. Не использовать для торгового решения.")
    else:
        st.success("Время последней закрытой свечи соответствует выбранному таймфрейму.")
    trend = (
        "Бычий EMA-контекст" if last["close"] > last["ema20"] > last["ema50"] else
        "Медвежий EMA-контекст" if last["close"] < last["ema20"] < last["ema50"] else
        "Смешанная структура"
    )
    st.write(f"- **Структура:** {trend}")
    st.write(f"- **Объём / средний объём:** {fmt(last['vol_ratio'], 2)}x")
    st.write(f"- **Доля taker buy:** {fmt(last['taker_buy_ratio'] * 100, 1)}% — это не полное CVD")
    chart = df.set_index("open_time")[["close", "ema20", "ema50", "ema200"]].tail(300)
    st.line_chart(chart)
    st.dataframe(df[["open_time", "open", "high", "low", "close", "volume", "rsi14", "atr14", "vol_ratio"]].tail(30).sort_values("open_time", ascending=False),
                 use_container_width=True, hide_index=True)
    st.download_button(f"Скачать свечи {selected} {timeframe} CSV", df.to_csv(index=False).encode("utf-8-sig"),
                       f"{selected}_{timeframe}_candles.csv", "text/csv")

st.divider()
st.subheader("Деривативные метрики: OI, Funding и Long/Short")
with st.spinner("Запрашиваем текущие и исторические метрики…"):
    derivatives = load_derivatives(selected)
for error in derivatives["errors"]:
    st.warning(error)

premium = derivatives.get("premium")
oi_now = derivatives.get("oi_now")
if premium or oi_now:
    a, b, c = st.columns(3)
    if premium:
        a.metric("Mark Price (REST)", fmt(premium.get("markPrice"), 2))
        b.metric("Текущий Funding Rate", fmt(float(premium.get("lastFundingRate", 0)) * 100, 5) + "%")
    if oi_now:
        c.metric("Текущий Open Interest", fmt(oi_now.get("openInterest"), 2))
        st.caption("Время ответа OI: " + datetime.fromtimestamp(oi_now.get("time", 0) / 1000, tz=timezone.utc).isoformat() + " UTC")

oi_hist = derivatives["oi_history"]
if not oi_hist.empty:
    st.markdown("### История Open Interest (последний месяц, доступная выборка)")
    oi_cols = [c for c in ["timestamp", "sumOpenInterest", "sumOpenInterestValue"] if c in oi_hist.columns]
    st.dataframe(oi_hist[oi_cols].tail(40).sort_values("timestamp", ascending=False), use_container_width=True, hide_index=True)
    if "sumOpenInterestValue" in oi_hist:
        st.line_chart(oi_hist.set_index("timestamp")["sumOpenInterestValue"], y_label="OI value (USDT)")
    st.download_button("Скачать OI CSV", oi_hist.to_csv(index=False).encode("utf-8-sig"), f"{selected}_oi_history.csv", "text/csv")
else:
    st.info("История OI сейчас недоступна. Binance Futures API предоставляет этот ряд только за ограниченный недавний период.")

funding = derivatives["funding"]
if not funding.empty:
    st.markdown("### История Funding Rate")
    st.dataframe(funding.tail(30).sort_values("fundingTime", ascending=False), use_container_width=True, hide_index=True)
    st.download_button("Скачать Funding CSV", funding.to_csv(index=False).encode("utf-8-sig"), f"{selected}_funding.csv", "text/csv")
else:
    st.info("История Funding Rate не получена.")

long_short = derivatives["long_short"]
if not long_short.empty:
    st.markdown("### Global Long/Short Account Ratio")
    st.dataframe(long_short.tail(30).sort_values("timestamp", ascending=False), use_container_width=True, hide_index=True)
    if "longShortRatio" in long_short:
        st.line_chart(long_short.set_index("timestamp")["longShortRatio"], y_label="Long / Short account ratio")
    st.download_button("Скачать Long/Short CSV", long_short.to_csv(index=False).encode("utf-8-sig"), f"{selected}_long_short.csv", "text/csv")

st.divider()
st.subheader("Передача данных в ChatGPT")
st.write(
    "Скачайте CSV свечей, OI, Funding и Long/Short и приложите их в чат для анализа 4H → 1H → 15M. "
    "Текущая версия не вызывает языковую модель автоматически и не отправляет ордера."
)
st.info(
    "Ограничения: REST API Binance может ограничивать IP-адрес Render (HTTP 418/429). В этом случае приложение "
    "не делает частых повторов и пытается получить свечи из Binance Vision. Архив за текущий день может ещё не быть опубликован. "
    "История OI доступна только за последний месяц. Данные не сохраняются в постоянную базу между перезапусками Render. "
    "Полный CVD, footprint, потоковый стакан и liquidation heatmap здесь не реализованы."
)
