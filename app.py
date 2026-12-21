import io
import json
import time
from datetime import datetime, timezone

import pandas as pd
import requests
import streamlit as st
import websocket
from websocket import WebSocketTimeoutException

REST_BASE = "https://fapi.binance.com"
WS_BASE = "wss://fstream.binance.com/market/stream?streams="
TIMEFRAMES = ["15m", "1h", "4h"]
DEFAULT_WATCHLIST = [
    "BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT",
    "XRPUSDT", "DOGEUSDT", "LINKUSDT", "AVAXUSDT",
]

st.set_page_config(page_title="AI Crypto Trading Desk", page_icon="📊", layout="wide")
st.title("📊 AI Crypto Trading Desk")
st.caption("Binance USDⓈ-M Futures · Публичные данные · Без выставления ордеров")
st.warning(
    "Инструмент для исследований и paper trading. Он не отправляет ордера и не является "
    "персональной инвестиционной рекомендацией. Все уровни и индикаторы требуют проверки."
)
st.info(
    "Текущие котировки, mark price, funding rate и выбранная текущая свеча поступают через "
    "официальный Binance Futures WebSocket. Исторические свечи и Open Interest загружаются "
    "отдельно по запросу и могут быть временно недоступны при ограничении REST API."
)


class BinanceRateLimitError(RuntimeError):
    """Raised when Binance asks this client to back off."""


@st.cache_data(ttl=15, show_spinner=False)
def get_live_snapshot(symbols, selected, interval):
    """Read one short-lived combined USD-M Futures market WebSocket session."""
    streams = [f"{symbol.lower()}@ticker" for symbol in symbols]
    streams.extend([
        f"{selected.lower()}@kline_{interval}",
        f"{selected.lower()}@markPrice@1s",
    ])
    url = WS_BASE + "/".join(streams)
    ticker_map = {}
    live_kline = None
    mark_price = None
    errors = []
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
            if event == "24hrTicker":
                symbol = data.get("s")
                if symbol:
                    ticker_map[symbol] = data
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
        "received_at": datetime.now(timezone.utc).isoformat(),
    }


@st.cache_data(ttl=300, show_spinner=False)
def get_json(path, params=None):
    """Make a cached REST request; never retry a 418/429 automatically."""
    response = requests.get(
        REST_BASE + path,
        params=params or {},
        timeout=15,
        headers={"User-Agent": "AI-Crypto-Trading-Desk/2.0"},
    )
    if response.status_code in (418, 429):
        retry_after = response.headers.get("Retry-After", "not provided")
        try:
            payload = response.json()
            message = payload.get("msg", response.text[:250])
            code = payload.get("code", "unknown")
        except Exception:
            message = response.text[:250]
            code = "unknown"
        raise BinanceRateLimitError(
            f"Binance HTTP {response.status_code}, code={code}, "
            f"Retry-After={retry_after}: {message}"
        )
    response.raise_for_status()
    return response.json()


def candles(symbol, interval, limit=300):
    raw = get_json("/fapi/v1/klines", {"symbol": symbol, "interval": interval, "limit": limit})
    cols = [
        "open_time", "open", "high", "low", "close", "volume", "close_time",
        "quote_volume", "trades", "taker_buy_base", "taker_buy_quote", "ignore",
    ]
    df = pd.DataFrame(raw, columns=cols)
    for column in ["open", "high", "low", "close", "volume", "quote_volume", "taker_buy_base", "taker_buy_quote"]:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    df["open_time"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    df["close_time"] = pd.to_datetime(df["close_time"], unit="ms", utc=True)
    # Use only fully closed candles; never calculate indicators from a forming candle.
    df = df[df["close_time"] < pd.Timestamp.now(tz="UTC")].copy()
    return df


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
    true_range = pd.concat([
        d["high"] - d["low"],
        (d["high"] - d["close"].shift()).abs(),
        (d["low"] - d["close"].shift()).abs(),
    ], axis=1).max(axis=1)
    d["atr14"] = true_range.ewm(alpha=1 / 14, adjust=False).mean()
    d["vol_sma20"] = d["volume"].rolling(20).mean()
    d["vol_ratio"] = d["volume"] / d["vol_sma20"]
    d["taker_buy_ratio"] = d["taker_buy_base"] / d["volume"].replace(0, pd.NA)
    return d


def fmt(value, digits=4):
    try:
        if value is None:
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
    st.caption("WebSocket: короткий сеанс при обновлении страницы. REST-история загружается только вручную.")
    refresh_live = st.button("🔄 Обновить live-данные")

if refresh_live:
    get_live_snapshot.clear()
    st.rerun()

with st.spinner("Подключаемся к Binance Futures WebSocket…"):
    snapshot = get_live_snapshot(tuple(watchlist), selected, timeframe)

ticker_map = snapshot["tickers"]
if snapshot["errors"]:
    for error in snapshot["errors"]:
        st.error(error)
if not ticker_map:
    st.warning(
        "Не удалось получить live-котировки через Binance Futures WebSocket. "
        "Это может означать, что WebSocket-маршрут недоступен с текущего облачного сервера. "
        "REST-ошибку 418 не пытаемся обходить повторными запросами."
    )
else:
    st.success(f"Получены live-котировки для {len(ticker_map)} из {len(watchlist)} пар. Обновлено: {snapshot['received_at']} UTC")
    rows = []
    for symbol in watchlist:
        ticker = ticker_map.get(symbol)
        if not ticker:
            continue
        rows.append({
            "Пара": symbol,
            "Последняя цена": pd.to_numeric(ticker.get("c"), errors="coerce"),
            "Изменение 24ч, %": pd.to_numeric(ticker.get("P"), errors="coerce"),
            "Оборот 24ч, USDT": pd.to_numeric(ticker.get("q"), errors="coerce"),
        })
    screen = pd.DataFrame(rows)
    if not screen.empty:
        st.subheader("Live-скрининг USDⓈ-M Futures")
        st.dataframe(
            screen.sort_values("Оборот 24ч, USDT", ascending=False).style.format({
                "Последняя цена": "{:,.6g}",
                "Изменение 24ч, %": "{:+.2f}",
                "Оборот 24ч, USDT": "{:,.0f}",
            }),
            use_container_width=True,
            hide_index=True,
        )
        st.download_button(
            "Скачать live-скрининг CSV",
            screen.to_csv(index=False).encode("utf-8-sig"),
            "market_scanner_live.csv",
            "text/csv",
        )

st.divider()
st.subheader(f"Live-данные: {selected}")
mark = snapshot.get("mark_price") or {}
live_candle = snapshot.get("kline") or {}
if mark:
    col1, col2, col3 = st.columns(3)
    col1.metric("Mark Price", fmt(mark.get("p"), 2))
    col2.metric("Index Price", fmt(mark.get("i"), 2))
    col3.metric("Funding Rate", fmt(float(mark.get("r", 0)) * 100, 5) + "%")
    next_funding = mark.get("T")
    if next_funding:
        st.caption("Следующее время funding: " + datetime.fromtimestamp(next_funding / 1000, tz=timezone.utc).isoformat())
else:
    st.info("Mark Price и Funding Rate пока не получены через WebSocket.")

if live_candle:
    st.markdown("**Текущая формирующаяся свеча — не использовать как закрытый сигнал**")
    live_row = {
        "Интервал": live_candle.get("i"),
        "Открытие": live_candle.get("o"),
        "Текущая цена": live_candle.get("c"),
        "Максимум": live_candle.get("h"),
        "Минимум": live_candle.get("l"),
        "Объём": live_candle.get("v"),
        "Закрыта": live_candle.get("x"),
    }
    st.json(live_row)
else:
    st.info("Текущая свеча пока не получена через WebSocket.")

st.divider()
st.subheader("Исторический анализ и метрики деривативов")
st.warning(
    "Этот блок обращается к REST API Binance. Последний ответ сервера Render был HTTP 418 "
    "с явным IP-ban. Не запускайте повторные попытки, пока Binance не снимет ограничение. "
    "Проверка выполняется только после нажатия кнопки ниже."
)
load_rest = st.button("Загрузить исторические свечи и OI/Funding через REST")
if load_rest:
    try:
        with st.spinner("Загружаем исторические данные Binance REST…"):
            premium = get_json("/fapi/v1/premiumIndex", {"symbol": selected})
            oi = get_json("/fapi/v1/openInterest", {"symbol": selected})
            funding = get_json("/fapi/v1/fundingRate", {"symbol": selected, "limit": 5})
            df = enrich(candles(selected, timeframe))
            try:
                ratio = get_json("/futures/data/globalLongShortAccountRatio", {
                    "symbol": selected, "period": "1h", "limit": 5,
                })
            except Exception:
                ratio = []
            try:
                oi_hist = get_json("/futures/data/openInterestHist", {
                    "symbol": selected, "period": "1h", "limit": 6,
                })
            except Exception:
                oi_hist = []
        st.success("Исторические REST-данные получены.")
        if df.empty:
            st.warning("Недостаточно закрытых свечей для индикаторов.")
        else:
            last = df.iloc[-1]
            previous = df.iloc[-2] if len(df) > 1 else last
            a, b, c, dcol = st.columns(4)
            a.metric("Последняя закрытая цена", fmt(last.close, 2))
            b.metric("Изменение закрытой свечи", f"{(last.close / previous.close - 1) * 100:+.2f}%")
            c.metric("RSI 14", fmt(last.rsi14, 1))
            dcol.metric("ATR 14", fmt(last.atr14, 4))
            trend = "Выше EMA20 и EMA50" if last.close > last.ema20 and last.ema20 > last.ema50 else (
                "Ниже EMA20 и EMA50" if last.close < last.ema20 and last.ema20 < last.ema50 else "Смешанная структура"
            )
            st.write(f"- EMA-контекст: **{trend}**")
            st.write(f"- Объём / средний объём 20 свечей: **{fmt(last.vol_ratio, 2)}x**")
            st.write(f"- Доля taker buy: **{fmt(last.taker_buy_ratio * 100, 1)}%**")
            st.write(f"- Последняя закрытая свеча: **{last.close_time} UTC**")
            d1, d2, d3 = st.columns(3)
            d1.metric("Open Interest (контракты)", fmt(oi.get("openInterest"), 2))
            d2.metric("Последний Funding Rate", fmt(funding[-1]["fundingRate"] if funding else None, 6))
            try:
                basis = (float(premium["markPrice"]) / float(premium["indexPrice"]) - 1) * 100
                d3.metric("Mark / Index basis", fmt(basis, 4) + "%")
            except Exception:
                d3.metric("Mark / Index basis", "н/д")
            if ratio:
                rdf = pd.DataFrame(ratio)
                rdf["timestamp"] = pd.to_datetime(rdf["timestamp"], unit="ms", utc=True)
                rdf["longShortRatio"] = pd.to_numeric(rdf["longShortRatio"])
                st.dataframe(rdf[["timestamp", "longShortRatio", "longAccount", "shortAccount"]], use_container_width=True, hide_index=True)
            if oi_hist:
                odf = pd.DataFrame(oi_hist)
                odf["timestamp"] = pd.to_datetime(odf["timestamp"], unit="ms", utc=True)
                odf["sumOpenInterestValue"] = pd.to_numeric(odf["sumOpenInterestValue"])
                st.line_chart(odf.set_index("timestamp")["sumOpenInterestValue"], y_label="Open Interest value (USDT)")
            st.markdown("**График закрытых свечей и EMA**")
            st.line_chart(df.set_index("open_time")[["close", "ema20", "ema50", "ema200"]].tail(200), use_container_width=True)
            st.markdown("**Последние закрытые свечи**")
            st.dataframe(df[["open_time", "open", "high", "low", "close", "volume", "rsi14", "atr14", "vol_ratio"]].tail(30).sort_values("open_time", ascending=False), use_container_width=True, hide_index=True)
            csv_buffer = io.StringIO()
            df.tail(250).to_csv(csv_buffer, index=False)
            st.download_button(
                f"Скачать свечи {selected} {timeframe} CSV",
                csv_buffer.getvalue().encode("utf-8-sig"),
                f"{selected}_{timeframe}_candles.csv",
                "text/csv",
            )
    except BinanceRateLimitError as exc:
        st.error(str(exc))
        st.warning("REST-запросы остановлены. Не повторяйте их до окончания Retry-After / IP-ban.")
    except requests.RequestException as exc:
        st.error(f"Сетевая ошибка REST: {exc}")
    except Exception as exc:
        st.error(f"Не удалось загрузить исторические данные: {type(exc).__name__}: {exc}")

st.divider()
st.subheader("Передача данных в ChatGPT")
st.write(
    "Когда исторические свечи доступны, скачайте CSV и приложите его в отдельный чат ChatGPT. "
    "Текущая версия автоматически не вызывает языковую модель и не отправляет ордера."
)
st.info(
    "Ограничения этой версии: WebSocket даёт текущие live-потоки, но не заменяет историю закрытых "
    "свечей, историю OI или полную CVD. Эти данные загружаются отдельно через REST и могут быть "
    "недоступны при IP-ограничениях Binance."
)
