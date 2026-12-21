import io, json, time, zipfile
from datetime import datetime, timedelta, timezone
import pandas as pd
import requests
import streamlit as st
import websocket
from websocket import WebSocketTimeoutException

WS = "wss://fstream.binance.com/market/stream?streams="
VISION = "https://data.binance.vision/data/futures/um"
PAIRS = ["BTCUSDT","ETHUSDT","SOLUSDT","BNBUSDT","XRPUSDT","DOGEUSDT","LINKUSDT","AVAXUSDT"]
INTERVALS = ["15m","1h","4h"]
COLS = ["open_time","open","high","low","close","volume","close_time","quote_volume","trades","taker_buy_base","taker_buy_quote","ignore"]

st.set_page_config(page_title="AI Crypto Trading Desk", page_icon="📊", layout="wide")
st.title("📊 AI Crypto Trading Desk")
st.caption("Binance USDⓈ-M Futures · публичные данные · без выставления ордеров")
st.warning("Только исследование и paper trading. Приложение не подключается к торговому аккаунту и не отправляет ордера.")
st.info("Live-данные поступают через Binance Futures WebSocket. Исторические свечи загружаются из публичного архива Binance Vision, отдельно от REST API Binance.")

def shift_month(y, m, n):
    x = y*12 + m-1+n
    return x//12, x%12+1

def read_zip(url, header=None):
    r = requests.get(url, timeout=25, headers={"User-Agent":"AI-Crypto-Trading-Desk/3.0"})
    if r.status_code == 404:
        return None
    r.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(r.content)) as z:
        name = next((v for v in z.namelist() if v.endswith(".csv")), None)
        if not name:
            return None
        with z.open(name) as f:
            return pd.read_csv(f, header=header)

@st.cache_data(ttl=15, show_spinner=False)
def live(symbols, selected, interval):
    streams = [f"{s.lower()}@ticker" for s in symbols] + [f"{selected.lower()}@kline_{interval}", f"{selected.lower()}@markPrice@1s"]
    ws = None
    tickers, candle, mark, errors = {}, None, None, []
    try:
        ws = websocket.create_connection(WS + "/".join(streams), timeout=3)
        end = time.monotonic()+8
        while time.monotonic() < end:
            try:
                raw = ws.recv()
            except WebSocketTimeoutException:
                continue
            if not raw:
                continue
            d = json.loads(raw).get("data", {})
            if d.get("e") == "24hrTicker" and d.get("s"):
                tickers[d["s"]] = d
            elif d.get("e") == "kline":
                candle = d.get("k")
            elif d.get("e") == "markPriceUpdate":
                mark = d
            if len(tickers) == len(symbols) and candle and mark:
                break
    except Exception as e:
        errors.append(f"{type(e).__name__}: {e}")
    finally:
        if ws:
            try: ws.close()
            except Exception: pass
    return tickers, candle, mark, errors

@st.cache_data(ttl=3600, show_spinner=False)
def history(symbol, interval, days=7):
    now = datetime.now(timezone.utc)
    chunks = []
    # Two completed monthly archives give context for EMA200.
    for n in (-2, -1):
        y, m = shift_month(now.year, now.month, n)
        fn = f"{symbol}-{interval}-{y}-{m:02d}.zip"
        try:
            d = read_zip(f"{VISION}/monthly/klines/{symbol}/{interval}/{fn}")
            if d is not None: chunks.append(d)
        except Exception: pass
    # Recent completed UTC days; today's archive is not requested.
    for n in range(days, 0, -1):
        day = (now.date()-timedelta(days=n)).isoformat()
        fn = f"{symbol}-{interval}-{day}.zip"
        try:
            d = read_zip(f"{VISION}/daily/klines/{symbol}/{interval}/{fn}")
            if d is not None: chunks.append(d)
        except Exception: pass
    if not chunks:
        raise RuntimeError("Не удалось получить архивные свечи с data.binance.vision.")
    frames = []
    for d in chunks:
        if d.shape[1] < 12: continue
        d = d.iloc[:, :12].copy()
        d.columns = COLS
        d["open_time"] = pd.to_numeric(d["open_time"], errors="coerce")
        d = d.dropna(subset=["open_time"])
        frames.append(d)
    if not frames: raise RuntimeError("Формат CSV из архива не распознан.")
    df = pd.concat(frames, ignore_index=True).drop_duplicates("open_time")
    for c in ["open","high","low","close","volume","taker_buy_base","close_time"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["open_time"] = pd.to_datetime(df.open_time, unit="ms", utc=True)
    df["close_time"] = pd.to_datetime(df.close_time, unit="ms", utc=True)
    df = df.dropna(subset=["open","high","low","close","volume","close_time"])
    return df[df.close_time < pd.Timestamp.now(tz="UTC")].sort_values("open_time").reset_index(drop=True)

@st.cache_data(ttl=3600, show_spinner=False)
def oi_metrics(symbol, days=7):
    chunks, errors = [], []
    today = datetime.now(timezone.utc).date()
    for n in range(days, 0, -1):
        day = (today-timedelta(days=n)).isoformat()
        fn = f"{symbol}-metrics-{day}.zip"
        try:
            d = read_zip(f"{VISION}/daily/metrics/{symbol}/{fn}", header=0)
            if d is not None: chunks.append(d)
        except Exception as e: errors.append(f"{day}: {type(e).__name__}")
    if not chunks: return pd.DataFrame(), errors
    df = pd.concat(chunks, ignore_index=True)
    if "create_time" in df:
        df["create_time"] = pd.to_datetime(df.create_time, utc=True, errors="coerce")
        df = df.sort_values("create_time")
    return df, errors

def calc(df):
    d = df.copy()
    for n in (20,50,200): d[f"ema{n}"] = d.close.ewm(span=n, adjust=False).mean()
    delta = d.close.diff()
    up = delta.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
    down = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
    rs = up/down.replace(0,pd.NA)
    d["rsi14"] = 100-100/(1+rs)
    tr = pd.concat([d.high-d.low,(d.high-d.close.shift()).abs(),(d.low-d.close.shift()).abs()],axis=1).max(axis=1)
    d["atr14"] = tr.ewm(alpha=1/14, adjust=False).mean()
    d["vol_ratio"] = d.volume/d.volume.rolling(20).mean()
    d["taker_buy_ratio"] = d.taker_buy_base/d.volume.replace(0,pd.NA)
    return d

def fmt(x, n=4):
    try:
        if x is None or pd.isna(x): return "н/д"
        return f"{float(x):,.{n}f}"
    except Exception: return "н/д"

with st.sidebar:
    st.header("Настройки")
    raw = st.text_area("Список USDT perpetual-пар", ",".join(PAIRS), height=130)
    watch = list(dict.fromkeys(x.strip().upper() for x in raw.split(",") if x.strip()))[:20] or PAIRS
    symbol = st.selectbox("Актив", watch)
    interval = st.selectbox("Таймфрейм", INTERVALS)
    refresh = st.button("🔄 Обновить live-данные")
    load = st.button("📚 Загрузить историю свечей и OI")
if refresh:
    live.clear()
    st.rerun()
if load:
    history.clear()
    oi_metrics.clear()

with st.spinner("Подключаемся к Binance Futures WebSocket…"):
    tickers, forming, mark, errors = live(tuple(watch), symbol, interval)
for e in errors: st.warning(e)
if tickers:
    st.success(f"Live-котировки: {len(tickers)} из {len(watch)} · {datetime.now(timezone.utc):%H:%M:%S} UTC")
    rows = [{"Пара":s,"Цена":pd.to_numeric(tickers[s].get("c"),errors="coerce"),
             "Изменение 24ч, %":pd.to_numeric(tickers[s].get("P"),errors="coerce"),
             "Оборот 24ч, USDT":pd.to_numeric(tickers[s].get("q"),errors="coerce")} for s in watch if s in tickers]
    table = pd.DataFrame(rows)
    st.subheader("Live-скрининг USDⓈ-M Futures")
    st.dataframe(table.sort_values("Оборот 24ч, USDT",ascending=False),use_container_width=True,hide_index=True)
    st.download_button("Скачать live-скрининг CSV",table.to_csv(index=False).encode("utf-8-sig"),"market_scanner_live.csv","text/csv")
else: st.error("Live-котировки не получены. Попробуйте обновить позже.")

st.divider()
st.subheader(f"Live-данные: {symbol}")
if mark:
    a,b,c = st.columns(3)
    a.metric("Mark Price",fmt(mark.get("p"),2))
    b.metric("Index Price",fmt(mark.get("i"),2))
    c.metric("Funding Rate",fmt(float(mark.get("r",0))*100,5)+"%")
    if mark.get("T"): st.caption("Следующее funding: "+datetime.fromtimestamp(mark["T"]/1000,tz=timezone.utc).isoformat())
if forming:
    st.markdown("**Формирующаяся свеча — не закрытый сигнал**")
    st.json({"Интервал":forming.get("i"),"Открытие":forming.get("o"),"Цена":forming.get("c"),
             "Максимум":forming.get("h"),"Минимум":forming.get("l"),"Объём":forming.get("v"),"Закрыта":forming.get("x")})

st.divider()
st.subheader("Исторические свечи и индикаторы")
st.caption("История загружается из публичных архивов Binance Vision, а не через Binance REST API. Архивы публикуются с задержкой.")
if load:
    try:
        with st.spinner("Загружаем архивные свечи…"):
            df = calc(history(symbol,interval))
        st.success(f"Свечей: {len(df)} · {df.open_time.min()} — {df.close_time.max()} UTC")
        if len(df)<200: st.warning("Недостаточно данных для надёжного расчёта EMA200.")
        last, prev = df.iloc[-1], df.iloc[-2] if len(df)>1 else df.iloc[-1]
        a,b,c,d = st.columns(4)
        a.metric("Последняя закрытая цена",fmt(last.close,2))
        b.metric("Изменение свечи",f"{(last.close/prev.close-1)*100:+.2f}%")
        c.metric("RSI 14",fmt(last.rsi14,1))
        d.metric("ATR 14",fmt(last.atr14,4))
        context = "Бычий EMA-контекст" if last.close>last.ema20>last.ema50 else ("Медвежий EMA-контекст" if last.close<last.ema20<last.ema50 else "Смешанная структура EMA")
        st.write(f"**Структура:** {context}")
        st.write(f"**Объём / средний объём:** {fmt(last.vol_ratio,2)}x")
        st.write(f"**Доля taker buy:** {fmt(last.taker_buy_ratio*100,1)}% — это не полная CVD")
        st.line_chart(df.set_index("open_time")[["close","ema20","ema50","ema200"]].tail(300),use_container_width=True)
        st.dataframe(df[["open_time","open","high","low","close","volume","rsi14","atr14","vol_ratio"]].tail(50).sort_values("open_time",ascending=False),use_container_width=True,hide_index=True)
        st.download_button(f"Скачать свечи {symbol} {interval} CSV",df.to_csv(index=False).encode("utf-8-sig"),f"{symbol}_{interval}_candles.csv","text/csv")
    except Exception as e:
        st.error(f"Ошибка загрузки свечей: {type(e).__name__}: {e}")
    with st.spinner("Проверяем архив метрик OI…"):
        metrics, metric_errors = oi_metrics(symbol,7)
    if not metrics.empty:
        st.subheader("Метрики деривативов (если архив доступен)")
        cols = [c for c in ["create_time","sum_open_interest","sum_open_interest_value","count_toptrader_long_short_ratio","sum_toptrader_long_short_ratio","count_long_short_ratio","sum_taker_long_short_vol_ratio"] if c in metrics]
        st.dataframe(metrics[cols].tail(100),use_container_width=True,hide_index=True)
        if "sum_open_interest_value" in metrics and "create_time" in metrics:
            plot = metrics[["create_time","sum_open_interest_value"]].copy()
            plot["sum_open_interest_value"] = pd.to_numeric(plot["sum_open_interest_value"],errors="coerce")
            st.line_chart(plot.dropna().set_index("create_time"),use_container_width=True)
        st.download_button(f"Скачать метрики {symbol} CSV",metrics.to_csv(index=False).encode("utf-8-sig"),f"{symbol}_derivatives_metrics.csv","text/csv")
    else:
        st.info("История OI за эти дни недоступна или ещё не опубликована. Приложение не подставляет вымышленные значения.")
    if metric_errors: st.caption("Некоторые дневные архивы метрик отсутствуют или не загрузились.")

st.divider()
st.subheader("Передача данных в ChatGPT")
st.write("Скачайте CSV свечей и, если доступен, CSV метрик OI. Прикрепите их в ChatGPT для анализа 4H → 1H → 15M. Автоматического вызова ИИ внутри приложения пока нет.")
st.info("Ограничения: WebSocket получает короткий снимок, а не непрерывную запись тиков. История публикуется с задержкой. Funding history, полная CVD, footprint и liquidation heatmap пока не реализованы. API-ключей и выставления ордеров нет.")
