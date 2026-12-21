import io
import json
import time
import zipfile
from datetime import datetime, timezone, date, timedelta

import pandas as pd
import requests
import streamlit as st
import websocket
from websocket import WebSocketTimeoutException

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
st.caption("Binance USDⓈ-M Futures · Публичные данные · Без выставления ордеров")
st.warning(
    "Инструмент для исследований и paper trading. Он не отправляет ордера и не является "
    "персональной инвестиционной рекомендацией. Проверяйте данные и риск самостоятельно."
)
st.info(
    "Live-котировки поступают через Binance Futures WebSocket. Исторические свечи, "
    "метрики Open Interest и Funding Rate загружаются из публичного архива Binance Vision "
    "(data.binance.vision), а не через REST API Binance Futures."
)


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
            data = json.loads(raw).get("data", {})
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
        "tickers": ticker_map, "kline": live_kline, "mark_price": mark_price,
        "errors": errors, "received_at": datetime.now(timezone.utc).isoformat(),
    }


@st.cache_data(ttl=3600, show_spinner=False)
def download_archive_file(url):
    """Download one public Binance Vision ZIP. No Binance REST endpoint is called."""
    response = requests.get(
        url, timeout=25, headers={"User-Agent": "AI-Crypto-Trading-Desk/3.0"}
    )
    if response.status_code == 404:
        return None
    response.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        names = [name for name in archive.namelist() if name.lower().endswith(".csv")]
        if not names:
            raise ValueError("В ZIP-архиве не найден CSV-файл.")
        with archive.open(names[0]) as csv_file:
            return csv_file.read()


def parse_kline_csv(content):
    if content is None:
        return pd.DataFrame(columns=KLINE_COLUMNS)
    raw = pd.read_csv(io.BytesIO(content), header=None)
    # Some archive batches include a header row; others are headerless.
    if not raw.empty and str(raw.iloc[0, 0]).strip().lower() in ("open_time", "open time"):
        raw = raw.iloc[1:].copy()
    if raw.shape[1] < 12:
        raise ValueError(f"Неожиданный формат свечного CSV: {raw.shape[1]} столбцов.")
    raw = raw.iloc[:, :12]
    raw.columns = KLINE_COLUMNS
    for column in [
        "open_time", "close_time", "open", "high", "low", "close", "volume",
        "quote_volume", "trades", "taker_buy_base", "taker_buy_quote",
    ]:
        raw[column] = pd.to_numeric(raw[column], errors="coerce")
    raw = raw.dropna(subset=["open_time", "close_time", "close"])
    raw["open_time"] = pd.to_datetime(raw["open_time"], unit="ms", utc=True)
    raw["close_time"] = pd.to_datetime(raw["close_time"], unit="ms", utc=True)
    return raw


@st.cache_data(ttl=3600, show_spinner=False)
def load_archive_candles(symbol, interval):
    today = datetime.now(timezone.utc).date()
    frames = []

    # Completed monthly archives provide the longer lookback needed for EMA200.
    first_month = (today.replace(day=1) - timedelta(days=1)).replace(day=1)
    for offset in range(2, -1, -1):
        month_date = first_month
        for _ in range(offset):
            month_date = (month_date - timedelta(days=1)).replace(day=1)
        month = month_date.strftime("%Y-%m")
        url = (
            f"{VISION_BASE}/monthly/klines/{symbol}/{interval}/"
            f"{symbol}-{interval}-{month}.zip"
        )
        try:
            content = download_archive_file(url)
            if content:
                frames.append(parse_kline_csv(content))
        except Exception:
            pass

    # Current month is published as daily files. Skip today: it is still forming.
    month_start = today.replace(day=1)
    day = month_start
    while day < today:
        day_text = day.strftime("%Y-%m-%d")
        url = (
            f"{VISION_BASE}/daily/klines/{symbol}/{interval}/"
            f"{symbol}-{interval}-{day_text}.zip"
        )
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
    # Exclude any still-forming bar.
    df = df[df["close_time"] < pd.Timestamp.now(tz="UTC")].copy()
    return df.tail(1200).reset_index(drop=True)


@st.cache_data(ttl=3600, show_spinner=False)
def load_archive_metrics(symbol):
    today = datetime.now(timezone.utc).date()
    frames = []
    # Recent daily OI/long-short metrics; archive publication can lag.
    for days_ago in range(1, 6):
        day = today - timedelta(days=days_ago)
        day_text = day.strftime("%Y-%m-%d")
        url = f"{VISION_BASE}/daily/metrics/{symbol}/{symbol}-metrics-{day_text}.zip"
        try:
            content = download_archive_file(url)
            if content:
                frame = pd.read_csv(io.BytesIO(content))
                frames.append(frame)
        except Exception:
            continue
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    if "create_time" in df:
        df["create_time"] = pd.to_datetime(df["create_time"], utc=True, errors="coerce")
    for col in df.columns:
        if col != "create_time":
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df.dropna(subset=["create_time"]).drop_duplicates("create_time").sort_values("create_time")


@st.cache_data(ttl=3600, show_spinner=False)
def load_archive_funding(symbol):
    today = datetime.now(timezone.utc).date()
    frames = []
    # Funding archive is monthly; request current and previous month.
    for month_date in [today.replace(day=1), (today.replace(day=1) - timedelta(days=1)).replace(day=1)]:
        month = month_date.strftime("%Y-%m")
        url = (
            f"{VISION_BASE}/monthly/fundingRate/{symbol}/"
            f"{symbol}-fundingRate-{month}.zip"
        )
        try:
            content = download_archive_file(url)
            if content:
                frames.append(pd.read_csv(io.BytesIO(content)))
        except Exception:
            continue
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    if "calc_time" in df:
        df["calc_time"] = pd.to_datetime(df["calc_time"], unit="ms", utc=True, errors="coerce")
    if "last_funding_rate" in df:
        df["last_funding_rate"] = pd.to_numeric(df["last_funding_rate"], errors="coerce")
    return df.dropna(subset=["calc_time"]).drop_duplicates("calc_time").sort_values("calc_time")


def enrich(df):
    d = df.copy()
    d["ema20"] = d["close"].ewm(span=20, adjust=False).mean()
    d["ema50"] = d["close"].ewm(span=50, adjust=False).mean()
    d["ema200"] = d["close"].ewm(span=200, adjust=False).mean()
    delta = d["close"].diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    rs = gain / loss.replace(0, pd.NA)
    d["rsi14"] = 100 - (100 / (1 + rs))
    tr = pd.concat([
        d["high"] - d["low"],
        (d["high"] - d["close"].shift()).abs(),
        (d["low"] - d["close"].shift()).abs(),
    ], axis=1).max(axis=1)
    d["atr14"] = tr.ewm(alpha=1 / 14, adjust=False).mean()
    d["vol_sma20"] = d["volume"].rolling(20).mean()
    d["vol_ratio"] = d["volume"] / d["vol_sma20"]
    d["taker_buy_ratio"] = d["taker_buy_base"] / d["volume"].replace(0, pd.NA)
    return d


def fmt(value, digits=4):
    try:
        if value is None or pd.isna(value):
            return "н/д"
        return f"{float(value):,.{digits}f}"
    except (TypeError, ValueError):
        return "н/д"


with st.sidebar:
    st.header("Настройки")
    watch_text = st.text_area("Список USDT perpetual-пар", ",".join(DEFAULT_WATCHLIST), height=130)
    watchlist = list(dict.fromkeys(x.strip().upper() for x in watch_text.split(",") if x.strip()))
    if len(watchlist) > 20:
        st.warning("Для одного WebSocket-сеанса будут использованы первые 20 пар.")
        watchlist = watchlist[:20]
    if not watchlist:
        watchlist = DEFAULT_WATCHLIST.copy()
    selected = st.selectbox("Актив для подробного анализа", watchlist)
    timeframe = st.selectbox("Таймфрейм", TIMEFRAMES, index=0)
    st.caption("Live-данные обновляются коротким WebSocket-сеансом. История берётся из архива.")
    refresh_live = st.button("🔄 Обновить live-данные")
    refresh_history = st.button("🧹 Обновить кэш исторических данных")

if refresh_live:
    get_live_snapshot.clear()
    st.rerun()
if refresh_history:
    download_archive_file.clear()
    load_archive_candles.clear()
    load_archive_metrics.clear()
    load_archive_funding.clear()
    st.rerun()

with st.spinner("Подключаемся к Binance Futures WebSocket…"):
    snapshot = get_live_snapshot(tuple(watchlist), selected, timeframe)

for error in snapshot["errors"]:
    st.error(error)

ticker_map = snapshot["tickers"]
if ticker_map:
    st.success(
        f"Получены live-котировки для {len(ticker_map)} из {len(watchlist)} пар. "
        f"Обновлено: {snapshot['received_at']} UTC"
    )
    rows = []
    for symbol in watchlist:
        ticker = ticker_map.get(symbol)
        if ticker:
            rows.append({
                "Пара": symbol,
                "Последняя цена": pd.to_numeric(ticker.get("c"), errors="coerce"),
                "Изменение 24ч, %": pd.to_numeric(ticker.get("P"), errors="coerce"),
                "Оборот 24ч, USDT": pd.to_numeric(ticker.get("q"), errors="coerce"),
            })
    screen = pd.DataFrame(rows)
    if not screen.empty:
        st.subheader("Live-скрининг фьючерсов USDⓈ-M")
        st.dataframe(
            screen.sort_values("Оборот 24ч, USDT", ascending=False).style.format({
                "Последняя цена": "{:,.6g}",
                "Изменение 24ч, %": "{:+.2f}",
                "Оборот 24ч, USDT": "{:,.0f}",
            }),
            use_container_width=True, hide_index=True,
        )
        st.download_button(
            "Скачать live-скрининг CSV", screen.to_csv(index=False).encode("utf-8-sig"),
            "market_scanner_live.csv", "text/csv",
        )
else:
    st.warning("Live-котировки не получены. Проверьте соединение и повторите обновление позже.")

st.divider()
st.subheader(f"Live-данные: {selected}")
mark = snapshot.get("mark_price") or {}
live_kline = snapshot.get("kline") or {}
if mark:
    c1, c2, c3 = st.columns(3)
    c1.metric("Mark Price", fmt(mark.get("p"), 2))
    c2.metric("Index Price", fmt(mark.get("i"), 2))
    c3.metric("Funding Rate", fmt(float(mark.get("r", 0)) * 100, 5) + "%")
    if mark.get("T"):
        st.caption("Следующее финансирование: " + datetime.fromtimestamp(mark["T"] / 1000, tz=timezone.utc).isoformat())
if live_kline:
    st.markdown("**Текущая формирующаяся свеча — не использовать как закрытый сигнал**")
    st.json({
        "Интервал": live_kline.get("i"), "Открытие": live_kline.get("o"),
        "Текущая цена": live_kline.get("c"), "Максимум": live_kline.get("h"),
        "Минимум": live_kline.get("l"), "Объём": live_kline.get("v"),
        "Закрыта": live_kline.get("x"),
    })

st.divider()
st.subheader("Исторический анализ и метрики деривативов")
st.caption(
    "История загружается из публичных ZIP-архивов Binance Vision. Архивы могут публиковаться "
    "с задержкой; недоступный файл будет пропущен. Этот блок не обращается к Binance Futures REST API."
)

if st.button("📚 Загрузить историю свечей, OI и Funding"):
    try:
        with st.spinner("Загружаем архивные файлы Binance Vision…"):
            raw_df = load_archive_candles(selected, timeframe)
            metrics = load_archive_metrics(selected)
            funding_df = load_archive_funding(selected)

        if raw_df.empty:
            st.error("Архив свечей пока недоступен для выбранной пары/таймфрейма. Попробуйте позже.")
        else:
            df = enrich(raw_df)
            last = df.iloc[-1]
            prev = df.iloc[-2] if len(df) > 1 else last
            a, b, c, d = st.columns(4)
            a.metric("Последняя закрытая цена", fmt(last.close, 2))
            b.metric("Изменение свечи", f"{(last.close / prev.close - 1) * 100:+.2f}%")
            c.metric("RSI 14", fmt(last.rsi14, 1))
            d.metric("ATR 14", fmt(last.atr14, 4))
            trend = (
                "Бычий EMA-контекст" if last.close > last.ema20 > last.ema50 else
                "Медвежий EMA-контекст" if last.close < last.ema20 < last.ema50 else
                "Смешанная структура"
            )
            st.write(f"- **Структура:** {trend}")
            st.write(f"- **Объём / средний объём:** {fmt(last.vol_ratio, 2)}x")
            st.write(f"- **Доля taker buy:** {fmt(last.taker_buy_ratio * 100, 1)}% — это не полное CVD")
            st.write(f"- **Последняя закрытая свеча:** {last.close_time} UTC")
            st.caption(f"Загружено закрытых свечей: {len(df)}")
            st.line_chart(df.set_index("open_time")[["close", "ema20", "ema50", "ema200"]].tail(250))
            st.dataframe(
                df[["open_time", "open", "high", "low", "close", "volume", "rsi14", "atr14", "vol_ratio"]]
                .tail(30).sort_values("open_time", ascending=False),
                use_container_width=True, hide_index=True,
            )
            csv_buffer = io.StringIO()
            df.to_csv(csv_buffer, index=False)
            st.download_button(
                f"Скачать свечи {selected} {timeframe} CSV",
                csv_buffer.getvalue().encode("utf-8-sig"),
                f"{selected}_{timeframe}_candles.csv", "text/csv",
            )

        if not metrics.empty:
            st.markdown("### Метрики деривативов из архива")
            available = [c for c in [
                "create_time", "sum_open_interest", "sum_open_interest_value",
                "count_toptrader_long_short_ratio", "sum_toptrader_long_short_ratio",
                "count_long_short_ratio", "sum_taker_long_short_vol_ratio",
            ] if c in metrics.columns]
            st.dataframe(metrics[available].tail(30).sort_values("create_time", ascending=False),
                         use_container_width=True, hide_index=True)
            if "sum_open_interest_value" in metrics:
                st.line_chart(metrics.set_index("create_time")["sum_open_interest_value"],
                              y_label="Open Interest value (USDT)")
            if "sum_open_interest" in metrics:
                st.metric("Последний Open Interest (контракты)", fmt(metrics.iloc[-1]["sum_open_interest"], 2))
            m_csv = metrics.to_csv(index=False).encode("utf-8-sig")
            st.download_button("Скачать метрики OI CSV", m_csv, f"{selected}_metrics.csv", "text/csv")
        else:
            st.info("Архив метрик OI пока недоступен или ещё не опубликован для выбранных дней.")

        if not funding_df.empty:
            st.markdown("### История Funding Rate")
            st.dataframe(funding_df.tail(20).sort_values("calc_time", ascending=False),
                         use_container_width=True, hide_index=True)
            if "last_funding_rate" in funding_df:
                st.metric("Последний архивный Funding Rate",
                          fmt(funding_df.iloc[-1]["last_funding_rate"] * 100, 5) + "%")
            st.download_button(
                "Скачать Funding Rate CSV",
                funding_df.to_csv(index=False).encode("utf-8-sig"),
                f"{selected}_funding.csv", "text/csv",
            )
        else:
            st.info("Архив Funding Rate пока недоступен для выбранной пары.")
    except requests.RequestException as exc:
        st.error(f"Ошибка загрузки архива Binance Vision: {exc}")
    except Exception as exc:
        st.error(f"Не удалось обработать архив: {type(exc).__name__}: {exc}")

st.divider()
st.subheader("Передача данных в ChatGPT")
st.write(
    "Скачайте CSV свечей, метрик OI и Funding Rate и приложите их в чат для анализа 4H → 1H → 15M. "
    "Текущая версия не вызывает языковую модель автоматически и не отправляет ордера."
)
st.info(
    "Ограничения: Binance Vision публикует исторические файлы с задержкой. Метрики OI доступны "
    "с ограниченной глубиной архива; полный CVD, footprint, потоковый стакан и тепловая карта "
    "ликвидаций здесь не реализованы. Funding из архива — исторические значения, текущая ставка "
    "показывается отдельно через WebSocket."
)
