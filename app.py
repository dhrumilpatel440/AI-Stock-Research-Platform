import streamlit as st
import requests
import os
from datetime import datetime
import pandas as pd
import numpy as np
import plotly.graph_objects as go

import yfinance as yf
from dotenv import load_dotenv
from supabase import create_client, Client

try:
    from fpdf import FPDF
    FPDF_AVAILABLE = True
except ImportError:
    FPDF_AVAILABLE = False

load_dotenv()

# ---------------- CONFIG ----------------

def get_secret(key, default=""):
    try:
        return st.secrets[key]
    except Exception:
        return os.getenv(key, default)


ALPHA_VANTAGE_API_KEY = get_secret("ALPHA_VANTAGE_API_KEY", "")
GEMINI_API_KEY = get_secret("GEMINI_API_KEY", "")
GEMINI_MODEL = "gemini-3.5-flash-lite"
GEMINI_URL = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent"
SUPABASE_URL = get_secret("SUPABASE_URL", "")
SUPABASE_KEY = get_secret("SUPABASE_KEY", "")

st.set_page_config(
    page_title="AI Stock Research Platform",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------- SESSION STATE ----------------

defaults = {
    "user": None,
    "sb_access_token": None,
    "sb_refresh_token": None,
    "stock_analysis_context": None,
    "ai_analysis": None,
    "ai_prediction": None,
    "reliance_news": None,
    "news_sentiment": None,
    "loaded_df": None,
    "loaded_symbol": "RELIANCE.BSE",
    "loaded_company": "Reliance Industries Limited",
    "sr_levels": None,
    "risk_metrics": None,
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ---------------- PROFESSIONAL UI CSS ----------------

st.markdown("""
<style>
:root {
    --app-bg: #0b1020;
    --panel: #121a2b;
    --panel-soft: #182338;
    --line: #293750;
    --text-main: #eef3ff;
    --text-muted: #9eacc4;
    --accent: #56a8ff;
    --accent-2: #7c6cff;
}
.stApp {
    background: radial-gradient(ellipse at 12% 0%, #172541 0%, #0b1020 42%, #090e18 100%);
    color: var(--text-main);
}
.block-container {
    max-width: 1440px;
    padding-top: 2.1rem;
    padding-bottom: 3rem;
}
[data-testid="stHeader"] { background: rgba(9, 14, 24, .78); }
h1, h2, h3, h4 { color: #f5f8ff; font-weight: 700; letter-spacing: -0.025em; }
h1 { margin-bottom: .25rem; }
[data-testid="stCaptionContainer"] p { color: var(--text-muted); }
hr { border-color: var(--line); opacity: .8; }
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #111a2c 0%, #0c1423 100%);
    border-right: 1px solid var(--line);
}
section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h2 {
    color: #f4f7ff; font-size: 1.25rem;
}
section[data-testid="stSidebar"] [data-testid="stRadio"] label {
    border-radius: 10px; padding: 7px 9px; transition: background .2s ease;
}
section[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
    background: #1c2a42;
}
div[data-testid="stMetric"] {
    background: linear-gradient(145deg, #17243a, #121c2e);
    padding: 18px 20px; border-radius: 15px;
    border: 1px solid #2d4262;
    box-shadow: 0 8px 24px rgba(0,0,0,.20);
}
div[data-testid="stMetricLabel"] { color: #aebbd1; }
div[data-testid="stMetricValue"] { color: #f5f8ff; font-weight: 700; }
.stButton > button, .stFormSubmitButton > button {
    border-radius: 10px; min-height: 2.65rem; font-weight: 650;
    border: 1px solid #3b5b86;
    background: linear-gradient(110deg, #2463a8, #4a55a8);
    color: white; transition: all .18s ease;
}
.stButton > button:hover, .stFormSubmitButton > button:hover {
    border-color: #8cc5ff; color: white;
    box-shadow: 0 5px 18px rgba(56,132,220,.22);
    transform: translateY(-1px);
}
[data-testid="stTextInput"] input, [data-testid="stNumberInput"] input,
[data-testid="stTextArea"] textarea, [data-testid="stSelectbox"] div[data-baseweb="select"] {
    background-color: #111b2c; border-radius: 9px;
}
[data-testid="stTabs"] [role="tab"] { font-weight: 650; }
[data-testid="stTabs"] [role="tab"][aria-selected="true"] {
    color: #83c2ff;
}
[data-testid="stExpander"] {
    border: 1px solid var(--line); border-radius: 12px;
    background: rgba(18, 26, 43, .55);
}
[data-testid="stDataFrame"], [data-testid="stTable"] {
    border: 1px solid var(--line); border-radius: 10px; overflow: hidden;
}
[data-testid="stAlert"] { border-radius: 11px; }
.alert-triggered {
    background-color: #351d2b; border-left: 4px solid #ff647c;
    padding: 13px 16px; border-radius: 9px; margin-bottom: 10px;
}
.alert-ok {
    background-color: #142d2a; border-left: 4px solid #38d6a4;
    padding: 13px 16px; border-radius: 9px; margin-bottom: 10px;
}
.app-topbar {
    display: flex; justify-content: space-between; align-items: center;
    gap: 12px; flex-wrap: wrap; margin: 0 0 1.2rem 0;
    padding: 12px 16px; border: 1px solid #293750; border-radius: 13px;
    background: linear-gradient(100deg, rgba(25,42,68,.92), rgba(20,28,48,.86));
}
.app-topbar .brand { color: #f3f7ff; font-weight: 750; letter-spacing: .01em; }
.app-topbar .tag { color: #9fcfff; font-size: .78rem; font-weight: 700; letter-spacing: .09em; }
@media (max-width: 700px) {
    .block-container { padding-left: 1rem; padding-right: 1rem; }
    .app-topbar { align-items: flex-start; flex-direction: column; }
}
</style>
""", unsafe_allow_html=True)


# ---------------- SUPABASE CLIENT & AUTH ----------------

def get_supabase() -> Client:
    if not SUPABASE_URL or not SUPABASE_KEY:
        st.error("SUPABASE_URL and SUPABASE_KEY are missing in Secrets / .env file.")
        st.stop()
    client = create_client(SUPABASE_URL, SUPABASE_KEY)
    if st.session_state.sb_access_token and st.session_state.sb_refresh_token:
        try:
            client.auth.set_session(
                st.session_state.sb_access_token,
                st.session_state.sb_refresh_token
            )
        except Exception:
            pass
    return client


def signup_user(username, email, password):
    sb = get_supabase()
    try:
        res = sb.auth.sign_up({
            "email": email.strip().lower(),
            "password": password,
            "options": {"data": {"username": username.strip()}}
        })
        if res.user:
            if res.session:
                return True, "Account created successfully! You can log in now."
            return True, "Account created! Please check your email to verify, then log in."
        return False, "Could not create account. Please try again."
    except Exception as e:
        return False, f"Signup failed: {e}"


def login_user(email, password):
    sb = get_supabase()
    try:
        res = sb.auth.sign_in_with_password({
            "email": email.strip().lower(),
            "password": password
        })
        if res.user and res.session:
            meta = res.user.user_metadata or {}
            username = meta.get("username") or res.user.email.split("@")[0]
            st.session_state.sb_access_token = res.session.access_token
            st.session_state.sb_refresh_token = res.session.refresh_token
            return {
                "id": res.user.id,
                "username": username,
                "email": res.user.email
            }, None
        return None, "Invalid email or password."
    except Exception as e:
        return None, str(e)


def logout_user():
    try:
        sb = get_supabase()
        sb.auth.sign_out()
    except Exception:
        pass
    st.session_state.user = None
    st.session_state.sb_access_token = None
    st.session_state.sb_refresh_token = None


# ---------------- LIVE PRICE HELPER ----------------

@st.cache_data(ttl=120, show_spinner=False)
def get_live_quote(symbol):
    try:
        ticker = yf.Ticker(symbol.strip().upper())
        hist = ticker.history(period="5d")
        if hist is None or hist.empty:
            return None
        current = float(hist["Close"].iloc[-1])
        prev = float(hist["Close"].iloc[-2]) if len(hist) >= 2 else current
        change = current - prev
        change_pct = (change / prev * 100) if prev else 0.0
        return {"price": current, "change": change, "change_pct": change_pct}
    except Exception:
        return None


# ---------------- EXISTING STOCK SEARCH API ----------------

def search_stock(symbol):
    url = "https://www.alphavantage.co/query"
    params = {
        "function": "SYMBOL_SEARCH",
        "keywords": symbol,
        "apikey": ALPHA_VANTAGE_API_KEY
    }
    response = requests.get(url, params=params, timeout=20)
    response.raise_for_status()
    return response.json()


# ---------------- EXISTING DAILY STOCK DATA API ----------------

def get_daily_stock_data(symbol):
    url = "https://www.alphavantage.co/query"
    params = {
        "function": "TIME_SERIES_DAILY",
        "symbol": symbol,
        "outputsize": "compact",
        "apikey": ALPHA_VANTAGE_API_KEY
    }
    response = requests.get(url, params=params, timeout=30)
    response.raise_for_status()
    data = response.json()

    if "Time Series (Daily)" not in data:
        message = (
            data.get("Error Message")
            or data.get("Note")
            or data.get("Information")
            or "Stock data could not be fetched."
        )
        raise ValueError(message)

    df = pd.DataFrame.from_dict(data["Time Series (Daily)"], orient="index")
    df.index = pd.to_datetime(df.index)
    df = df.sort_index()
    df = df.rename(columns={
        "1. open": "Open",
        "2. high": "High",
        "3. low": "Low",
        "4. close": "Close",
        "5. volume": "Volume"
    })
    for column in ["Open", "High", "Low", "Close", "Volume"]:
        df[column] = pd.to_numeric(df[column])
    return df


# ---------------- EXISTING NIFTY AND SENSEX API ----------------

@st.cache_data(ttl=300, show_spinner=False)
def get_market_index_data(symbol):
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
    params = {"range": "5d", "interval": "1d"}
    headers = {"User-Agent": "Mozilla/5.0"}
    response = requests.get(url, params=params, headers=headers, timeout=15)
    response.raise_for_status()

    payload = response.json()
    chart = payload.get("chart", {})
    results = chart.get("result")
    if not results:
        error = chart.get("error") or {}
        raise ValueError(error.get("description", "Index data is unavailable."))

    result = results[0]
    meta = result.get("meta", {})
    current_price = meta.get("regularMarketPrice")
    previous_close = meta.get("chartPreviousClose") or meta.get("previousClose")

    if current_price is None:
        quote = result.get("indicators", {}).get("quote", [{}])[0]
        closes = [v for v in quote.get("close", []) if v is not None]
        if not closes:
            raise ValueError("No index price data was returned.")
        current_price = closes[-1]

    if previous_close is None:
        raise ValueError("Previous closing value is unavailable.")

    current_price = float(current_price)
    previous_close = float(previous_close)
    change = current_price - previous_close
    change_percent = (change / previous_close) * 100 if previous_close else 0

    timestamp = meta.get("regularMarketTime")
    market_time = None
    if timestamp:
        market_time = pd.to_datetime(timestamp, unit="s", utc=True).tz_convert("Asia/Kolkata")

    return {
        "price": current_price,
        "change": change,
        "change_percent": change_percent,
        "market_time": market_time
    }


# ---------------- EXISTING FREE COMPANY NEWS API ----------------

@st.cache_data(ttl=1800, show_spinner=False)
def get_company_news(company_name):
    url = "https://api.gdeltproject.org/api/v2/doc/doc"

    params = {
        "query": f'"{company_name}"',
        "mode": "ArtList",
        "format": "json",
        "timespan": "7d",
        "sort": "DateDesc",
        "maxrecords": 10
    }

    headers = {
        "User-Agent": "AI-Stock-Research-Platform/1.0"
    }

    response = requests.get(
        url,
        params=params,
        headers=headers,
        timeout=25
    )

    if response.status_code == 429:
        raise ValueError(
            "News API is temporarily busy. Please wait 15-30 minutes and try again."
        )

    response.raise_for_status()

    try:
        data = response.json()
    except ValueError:
        raise ValueError(
            "News provider returned an unexpected response. Please try later."
        )

    return data.get("articles", [])


# ---------------- EXISTING FUNDAMENTAL DATA + FINANCIAL STATEMENTS ----------------

@st.cache_data(ttl=900, show_spinner=False)
def get_fundamental_and_statement_data(symbol):
    ticker = yf.Ticker(symbol.strip())
    info = {}
    try:
        info = ticker.get_info() or {}
    except Exception:
        info = {}

    statements = {}
    statement_errors = []
    for key, attribute in [
        ("Income Statement", "income_stmt"),
        ("Balance Sheet", "balance_sheet"),
        ("Cash Flow", "cashflow"),
    ]:
        try:
            frame = getattr(ticker, attribute)
            if frame is None:
                frame = pd.DataFrame()
            statements[key] = frame
        except Exception as exc:
            statements[key] = pd.DataFrame()
            statement_errors.append(f"{key}: {exc}")

    return info, statements, statement_errors


def display_fundamental_value(info, label, keys, prefix="", suffix=""):
    value = None
    for key in keys:
        candidate = info.get(key)
        if candidate is not None and candidate != "":
            value = candidate
            break
    if value is None:
        return "N/A"
    try:
        number = float(value)
        if prefix == "₹" or suffix == "%":
            if suffix == "%":
                return f"{number * 100:.2f}%"
            return f"{prefix}{number:,.2f}"
        if abs(number) >= 1_000_000_000_000:
            return f"{number / 1_000_000_000_000:.2f}T"
        if abs(number) >= 1_000_000_000:
            return f"{number / 1_000_000_000:.2f}B"
        if abs(number) >= 1_000_000:
            return f"{number / 1_000_000:.2f}M"
        return f"{number:,.2f}{suffix}"
    except (TypeError, ValueError):
        return str(value)


def show_financial_statement(title, frame):
    st.markdown(f"#### {title}")
    if frame is None or frame.empty:
        st.info(f"{title} data is not available for this company.")
        return
    display_frame = frame.iloc[:, :4].T
    display_frame.index = [
        pd.to_datetime(value).strftime("%d %b %Y")
        if not isinstance(value, str) or len(value) >= 7
        else str(value)
        for value in display_frame.index
    ]
    display_frame = display_frame.reset_index().rename(columns={"index": "Period"})
    st.dataframe(display_frame, use_container_width=True)


# ---------------- EXISTING QUARTERLY RESULTS + GROWTH ----------------

def get_quarterly_growth_data(symbol):
    ticker = yf.Ticker(symbol.strip())
    try:
        frame = ticker.quarterly_income_stmt
    except Exception as exc:
        raise ValueError(f"Quarterly income statement unavailable: {exc}")

    if frame is None or frame.empty:
        return pd.DataFrame()

    frame = frame.copy()
    frame.columns = pd.to_datetime(frame.columns, errors="coerce")
    frame = frame.loc[:, ~frame.columns.isna()]
    frame = frame.sort_index(axis=1, ascending=False)

    def find_row(candidates):
        normalized = {str(index).strip().lower(): index for index in frame.index}
        for candidate in candidates:
            key = candidate.lower()
            if key in normalized:
                return normalized[key]
        for index in frame.index:
            label = str(index).strip().lower()
            if any(candidate.lower() in label for candidate in candidates):
                return index
        return None

    revenue_row = find_row(["Total Revenue", "Operating Revenue", "Revenue"])
    profit_row = find_row([
        "Net Income", "Net Income Common Stockholders",
        "Net Income From Continuing Operation Net Minority Interest"
    ])
    if revenue_row is None and profit_row is None:
        return pd.DataFrame()

    result = pd.DataFrame(index=frame.columns)
    result.index.name = "Period"
    if revenue_row is not None:
        result["Revenue"] = pd.to_numeric(frame.loc[revenue_row], errors="coerce").values
    if profit_row is not None:
        result["Net Profit"] = pd.to_numeric(frame.loc[profit_row], errors="coerce").values

    result = result.sort_index(ascending=False)

    def growth(current, previous):
        if pd.isna(current) or pd.isna(previous) or previous == 0:
            return float("nan")
        return ((current - previous) / abs(previous)) * 100

    for metric in ["Revenue", "Net Profit"]:
        if metric in result.columns:
            result[f"{metric} QoQ Growth"] = [
                growth(result[metric].iloc[i], result[metric].iloc[i + 1])
                if i + 1 < len(result) else float("nan")
                for i in range(len(result))
            ]
            result[f"{metric} YoY Growth"] = [
                growth(result[metric].iloc[i], result[metric].iloc[i + 4])
                if i + 4 < len(result) else float("nan")
                for i in range(len(result))
            ]

    result = result.reset_index()
    result["Period"] = result["Period"].dt.strftime("%b %Y")
    return result


# ---------------- EXISTING TECHNICAL INDICATORS ----------------

def calculate_indicators(df):
    df = df.copy()
    df["SMA20"] = df["Close"].rolling(window=20).mean()
    df["SMA50"] = df["Close"].rolling(window=50).mean()

    delta = df["Close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1/14, min_periods=14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1/14, min_periods=14, adjust=False).mean()
    rs = avg_gain / avg_loss
    df["RSI"] = 100 - (100 / (1 + rs))

    ema12 = df["Close"].ewm(span=12, adjust=False).mean()
    ema26 = df["Close"].ewm(span=26, adjust=False).mean()
    df["MACD"] = ema12 - ema26
    df["Signal"] = df["MACD"].ewm(span=9, adjust=False).mean()
    df["Histogram"] = df["MACD"] - df["Signal"]
    return df


# ---------------- SUPPORT & RESISTANCE DETECTOR ----------------

def detect_support_resistance(df):
    recent = df.tail(30)
    high = float(recent["High"].max())
    low = float(recent["Low"].min())
    close = float(recent["Close"].iloc[-1])

    pivot = (high + low + close) / 3
    r1 = (2 * pivot) - low
    s1 = (2 * pivot) - high
    r2 = pivot + (high - low)
    s2 = pivot - (high - low)

    return {
        "Pivot": pivot,
        "Resistance 1 (R1)": r1,
        "Resistance 2 (R2)": r2,
        "Support 1 (S1)": s1,
        "Support 2 (S2)": s2,
        "30D High": high,
        "30D Low": low,
    }


# ---------------- RISK METRICS CALCULATOR ----------------

def calculate_risk_metrics(df):
    returns = df["Close"].pct_change().dropna()
    if returns.empty:
        return {"volatility": 0.0, "max_drawdown": 0.0, "risk_level": "Unknown"}

    ann_vol = float(returns.std() * np.sqrt(252) * 100)
    cum_max = df["Close"].cummax()
    drawdown = (df["Close"] - cum_max) / cum_max
    max_dd = float(drawdown.min() * 100)

    if ann_vol < 20:
        risk_level = "Low"
    elif ann_vol < 35:
        risk_level = "Moderate"
    else:
        risk_level = "High"

    return {
        "volatility": ann_vol,
        "max_drawdown": max_dd,
        "risk_level": risk_level
    }


# ---------------- STOCK CONTEXT FOR AI ----------------

def create_stock_context(df, company, symbol, sr_levels=None, risk_metrics=None):
    latest = df.iloc[-1]
    close = latest["Close"]
    sma20 = latest["SMA20"]
    sma50 = latest["SMA50"]
    rsi = latest["RSI"]
    macd = latest["MACD"]
    signal = latest["Signal"]
    histogram = latest["Histogram"]

    if pd.isna(sma20) or pd.isna(sma50):
        sma_trend = "Not enough data"
    elif sma20 > sma50:
        sma_trend = "SMA20 is above SMA50: positive trend indication"
    else:
        sma_trend = "SMA20 is below SMA50: negative trend indication"

    if pd.isna(rsi):
        rsi_status = "Not available"
    elif rsi >= 70:
        rsi_status = "Overbought zone"
    elif rsi <= 30:
        rsi_status = "Oversold zone"
    else:
        rsi_status = "Neutral range"

    if pd.isna(macd) or pd.isna(signal):
        macd_status = "Not available"
    elif macd > signal:
        macd_status = "MACD is above Signal: positive momentum indication"
    else:
        macd_status = "MACD is below Signal: negative momentum indication"

    extra = ""
    if sr_levels:
        extra += f"""
SUPPORT & RESISTANCE
Pivot: {sr_levels['Pivot']:.2f}
R1: {sr_levels['Resistance 1 (R1)']:.2f} | R2: {sr_levels['Resistance 2 (R2)']:.2f}
S1: {sr_levels['Support 1 (S1)']:.2f} | S2: {sr_levels['Support 2 (S2)']:.2f}
"""
    if risk_metrics:
        extra += f"""
RISK METRICS
Annualized Volatility: {risk_metrics['volatility']:.2f}%
Max Drawdown: {risk_metrics['max_drawdown']:.2f}%
Risk Level: {risk_metrics['risk_level']}
"""

    return f"""
STOCK INFORMATION
Company: {company}
Symbol: {symbol}
Latest available trading date: {df.index[-1].strftime('%Y-%m-%d')}

LATEST STOCK DATA
Open: {latest['Open']:.2f}
High: {latest['High']:.2f}
Low: {latest['Low']:.2f}
Close: {close:.2f}
Volume: {latest['Volume']:.0f}

TECHNICAL INDICATORS
SMA 20: {sma20:.2f}
SMA 50: {sma50:.2f}
SMA Trend: {sma_trend}
RSI 14: {rsi:.2f}
RSI Status: {rsi_status}
MACD: {macd:.4f}
Signal Line: {signal:.4f}
MACD Histogram: {histogram:.4f}
MACD Status: {macd_status}
{extra}
IMPORTANT:
This is historical daily stock data, not guaranteed real-time data.
Technical indicators are signals, not guaranteed predictions.
"""


# ---------------- GEMINI AI FUNCTION ----------------

def ask_gemini(question, stock_context=None, custom_system_prompt=None):
    if not GEMINI_API_KEY:
        raise ValueError("GEMINI_API_KEY is missing in Streamlit Secrets.")

    system_prompt = custom_system_prompt or """
You are a professional AI Stock Market Research Assistant.
Give clear, structured, useful answers.
If stock data is provided:
1. Analyze only the supplied stock data.
2. Explain SMA 20 and SMA 50 trend, RSI status, MACD and Signal Line.
3. Mention positive signals, negative signals, and important risks.
4. Never invent stock prices or news.
5. Never guarantee future predictions or give guaranteed buy/sell instructions.
Use simple professional English. This is educational research only.
"""

    user_message = question
    if stock_context:
        user_message = f"""
Analyze the following stock data carefully.

{stock_context}

QUESTION:
{question}

Keep the report structured and easy to understand.
Use only the supplied stock data.
"""

    payload = {
        "systemInstruction": {
            "parts": [{"text": system_prompt}]
        },
        "contents": [
            {
                "role": "user",
                "parts": [{"text": user_message}]
            }
        ],
        "generationConfig": {
            "temperature": 0.2,
            "maxOutputTokens": 1200
        }
    }

    response = requests.post(
        GEMINI_URL,
        json=payload,
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": GEMINI_API_KEY
        },
        timeout=(15, 120)
    )

    if response.status_code != 200:
        try:
            error_detail = response.json().get("error", {}).get("message", response.text)
        except ValueError:
            error_detail = response.text
        raise ValueError(f"Gemini API Error {response.status_code}: {error_detail}")

    result = response.json()
    candidates = result.get("candidates", [])
    if not candidates:
        prompt_feedback = result.get("promptFeedback", {})
        block_reason = prompt_feedback.get("blockReason", "No candidate returned")
        raise ValueError(f"Gemini did not return a response: {block_reason}")

    parts = candidates[0].get("content", {}).get("parts", [])
    content = "\n".join(
        part.get("text", "") for part in parts if part.get("text")
    ).strip()

    if not content:
        finish_reason = candidates[0].get("finishReason", "Unknown")
        raise ValueError(f"Gemini returned an empty response. Finish reason: {finish_reason}")

    return content


# ---------------- PDF REPORT GENERATOR ----------------

def generate_pdf_report(company, symbol, df, sr_levels, risk_metrics, ai_text):
    if not FPDF_AVAILABLE:
        raise ImportError("fpdf is not installed. Run: pip install fpdf")

    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    def clean_text(text):
        return str(text).encode("latin-1", "replace").decode("latin-1")

    pdf.set_font("Arial", "B", 16)
    pdf.cell(0, 10, clean_text(f"AI Stock Research Report: {company} ({symbol})"), ln=True)
    pdf.set_font("Arial", "", 10)
    pdf.cell(0, 6, clean_text(f"Generated on: {datetime.now().strftime('%d %b %Y, %I:%M %p')}"), ln=True)
    pdf.ln(4)

    latest = df.iloc[-1]
    pdf.set_font("Arial", "B", 12)
    pdf.cell(0, 8, "1. Latest Price & Technical Indicators", ln=True)
    pdf.set_font("Arial", "", 10)
    lines = [
        f"Latest Date: {df.index[-1].strftime('%d %b %Y')}",
        f"Open: Rs. {latest['Open']:.2f} | High: Rs. {latest['High']:.2f} | Low: Rs. {latest['Low']:.2f} | Close: Rs. {latest['Close']:.2f}",
        f"Volume: {latest['Volume']:,.0f}",
        f"SMA 20: {latest['SMA20']:.2f} | SMA 50: {latest['SMA50']:.2f} | RSI (14): {latest['RSI']:.2f}",
        f"MACD: {latest['MACD']:.4f} | Signal: {latest['Signal']:.4f}",
    ]
    for line in lines:
        pdf.cell(0, 6, clean_text(line), ln=True)
    pdf.ln(3)

    if sr_levels:
        pdf.set_font("Arial", "B", 12)
        pdf.cell(0, 8, "2. Support & Resistance Levels", ln=True)
        pdf.set_font("Arial", "", 10)
        pdf.cell(0, 6, clean_text(
            f"Pivot: Rs. {sr_levels['Pivot']:.2f} | R1: Rs. {sr_levels['Resistance 1 (R1)']:.2f} | R2: Rs. {sr_levels['Resistance 2 (R2)']:.2f}"
        ), ln=True)
        pdf.cell(0, 6, clean_text(
            f"S1: Rs. {sr_levels['Support 1 (S1)']:.2f} | S2: Rs. {sr_levels['Support 2 (S2)']:.2f}"
        ), ln=True)
        pdf.ln(3)

    if risk_metrics:
        pdf.set_font("Arial", "B", 12)
        pdf.cell(0, 8, "3. Risk Analysis", ln=True)
        pdf.set_font("Arial", "", 10)
        pdf.cell(0, 6, clean_text(
            f"Annualized Volatility: {risk_metrics['volatility']:.2f}% | Max Drawdown: {risk_metrics['max_drawdown']:.2f}% | Risk Level: {risk_metrics['risk_level']}"
        ), ln=True)
        pdf.ln(3)

    if ai_text:
        pdf.set_font("Arial", "B", 12)
        pdf.cell(0, 8, "4. AI Analysis Summary", ln=True)
        pdf.set_font("Arial", "", 10)
        pdf.multi_cell(0, 6, clean_text(ai_text))
        pdf.ln(3)

    pdf.set_font("Arial", "I", 8)
    pdf.multi_cell(
        0, 5,
        "Disclaimer: Educational research only. Not SEBI-registered financial advice. "
        "Historical data and AI outputs do not guarantee future market performance."
    )

    return bytes(pdf.output())


# ---------------- LOGIN / SIGNUP SCREEN (SUPABASE AUTH) ----------------

def render_auth_screen():
    st.title("📈 AI Stock Research Platform")
    st.caption("Sign in with Supabase Cloud to access your Portfolio, Watchlist, Price Alerts, and AI Research Tools.")
    st.divider()

    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        tab_login, tab_signup = st.tabs(["🔐 Login", "📝 Sign Up"])

        with tab_login:
            with st.form("login_form"):
                email = st.text_input("Email Address")
                password = st.text_input("Password", type="password")
                submitted = st.form_submit_button("Login", use_container_width=True)
                if submitted:
                    if not email.strip() or not password:
                        st.warning("Please enter both email and password.")
                    else:
                        user, err = login_user(email, password)
                        if user:
                            st.session_state.user = user
                            st.success(f"Welcome back, {user['username']}!")
                            st.rerun()
                        else:
                            st.error(err or "Invalid email or password.")

        with tab_signup:
            with st.form("signup_form"):
                new_user = st.text_input("Choose Username")
                new_email = st.text_input("Email Address")
                new_pass = st.text_input("Password", type="password")
                confirm_pass = st.text_input("Confirm Password", type="password")
                reg_submit = st.form_submit_button("Create Account", use_container_width=True)
                if reg_submit:
                    if not new_user.strip() or not new_email.strip() or len(new_pass) < 6:
                        st.warning("Fill all fields. Password must be at least 6 characters.")
                    elif new_pass != confirm_pass:
                        st.error("Passwords do not match.")
                    else:
                        ok, msg = signup_user(new_user, new_email, new_pass)
                        if ok:
                            st.success(msg)
                        else:
                            st.error(msg)


if not st.session_state.user:
    render_auth_screen()
    st.stop()


# ---------------- SIDEBAR NAVIGATION ----------------

user = st.session_state.user

with st.sidebar:
    st.markdown("## 📈 AI Stock Platform")
    st.caption(f"Logged in as **{user['username']}**")
    st.divider()

    page = st.radio(
        "Navigation",
        [
            "🌐 Market & News",
            "📊 Stock Analysis & AI",
            "🏢 Fundamentals & Financials",
            "⚖️ Stock Comparison",
            "💼 Portfolio & Watchlist",
            "🔔 Price Alerts",
        ],
        label_visibility="collapsed"
    )

    st.divider()
    if st.button("🚪 Logout", use_container_width=True):
        logout_user()
        st.rerun()

st.markdown(
    "<div class='app-topbar'><span class='brand'>📈 AI STOCK RESEARCH</span>"
    "<span class='tag'>INDIAN MARKETS&nbsp; • &nbsp;RESEARCH&nbsp; • &nbsp;INSIGHTS</span></div>",
    unsafe_allow_html=True
)

# =====================================================================
# PAGE 1: MARKET OVERVIEW, NEWS SENTIMENT ANALYZER & STOCK SEARCH
# =====================================================================

if page == "🌐 Market & News":
    st.title("🌐 Market Overview & News Sentiment")
    st.caption("Live Indian market indices, GDELT company news, AI Sentiment Analyzer, and Stock Search.")
    st.divider()

    st.subheader("Indian Market Indices")
    nifty_col, sensex_col = st.columns(2)
    try:
        with st.spinner("Fetching NIFTY 50 and SENSEX data..."):
            nifty_data = get_market_index_data("^NSEI")
            sensex_data = get_market_index_data("^BSESN")

        with nifty_col:
            st.metric(
                "NIFTY 50",
                f"{nifty_data['price']:,.2f}",
                f"{nifty_data['change']:+,.2f} ({nifty_data['change_percent']:+.2f}%)"
            )
        with sensex_col:
            st.metric(
                "SENSEX",
                f"{sensex_data['price']:,.2f}",
                f"{sensex_data['change']:+,.2f} ({sensex_data['change_percent']:+.2f}%)"
            )

        nifty_time = nifty_data.get("market_time")
        sensex_time = sensex_data.get("market_time")
        if nifty_time or sensex_time:
            time_labels = []
            if nifty_time:
                time_labels.append(f"NIFTY: {nifty_time.strftime('%d %b %Y, %I:%M %p IST')}")
            if sensex_time:
                time_labels.append(f"SENSEX: {sensex_time.strftime('%d %b %Y, %I:%M %p IST')}")
            st.caption("Latest available data — " + " | ".join(time_labels))
    except Exception as e:
        with nifty_col:
            st.metric("NIFTY 50", "Unavailable", "Could not fetch data")
        with sensex_col:
            st.metric("SENSEX", "Unavailable", "Could not fetch data")
        st.warning(f"Market index data could not be loaded: {e}")

    if st.button("🔄 Refresh Market Data"):
        get_market_index_data.clear()
        st.rerun()

    st.divider()

    st.subheader("📰 Company News & AI Sentiment Analyzer")
    news_company = st.text_input("Company name for news", value="Reliance Industries")

    ncol1, ncol2 = st.columns([1, 1])
    with ncol1:
        fetch_news_btn = st.button("Fetch Latest News", use_container_width=True)
    with ncol2:
        analyze_sent_btn = st.button("🤖 Analyze News Sentiment with AI", use_container_width=True)

    if fetch_news_btn:
        try:
            with st.spinner("Fetching latest company news..."):
                news_articles = get_company_news(news_company.strip() or "Reliance Industries")
            st.session_state.reliance_news = news_articles
            st.session_state.news_sentiment = None
            if news_articles:
                st.success(f"Loaded {len(news_articles)} news headlines.")
            else:
                st.info("No matching news articles were found in the last 7 days.")
        except Exception as e:
            st.error(f"News API error: {e}")

    if analyze_sent_btn:
        if not st.session_state.reliance_news:
            st.warning("First fetch news headlines before running AI Sentiment Analysis.")
        else:
            headlines = "\n".join(
                f"- {a.get('title', 'Untitled')}" for a in st.session_state.reliance_news[:10]
            )
            try:
                with st.spinner("Gemini is analyzing news sentiment..."):
                    sentiment_prompt = (
                        f"Analyze the sentiment of these recent news headlines for {news_company}:\n\n"
                        f"{headlines}\n\n"
                        "Provide:\n"
                        "1. Overall Sentiment (Bullish / Bearish / Neutral)\n"
                        "2. Sentiment Score (0 to 100)\n"
                        "3. Key Positive Drivers\n"
                        "4. Key Negative/Risk Drivers\n"
                        "5. Short Summary"
                    )
                    st.session_state.news_sentiment = ask_gemini(sentiment_prompt)
            except Exception as e:
                st.error(f"AI Sentiment error: {e}")

    if st.session_state.news_sentiment:
        st.info("### 🧠 AI News Sentiment Report\n" + st.session_state.news_sentiment)

    if st.session_state.reliance_news:
        for article in st.session_state.reliance_news:
            headline = article.get("title", "Untitled news article")
            article_url = article.get("url", "")
            source = article.get("domain", "Unknown source")
            published = article.get("seendate", "")
            if published:
                try:
                    published = pd.to_datetime(
                        published, format="%Y%m%dT%H%M%SZ", utc=True
                    ).strftime("%d %b %Y, %I:%M %p UTC")
                except (ValueError, TypeError):
                    pass
            st.markdown(f"**{headline}**")
            st.caption(f"Source: {source}" + (f" | Published: {published}" if published else ""))
            if article_url:
                st.markdown(f"[Read original article]({article_url})")
            st.divider()

    st.subheader("🔍 Stock Search (Alpha Vantage)")
    search_symbol = st.text_input("Enter company name or stock symbol", placeholder="Example: Reliance")
    if st.button("Search Stock"):
        if not ALPHA_VANTAGE_API_KEY:
            st.error("Alpha Vantage API key not found in Secrets / .env file.")
        elif search_symbol.strip():
            try:
                with st.spinner("Searching stock..."):
                    results = search_stock(search_symbol.strip())
                matches = results.get("bestMatches", [])
                if matches:
                    for stock in matches[:5]:
                        st.write("**Company:**", stock.get("2. name"), "| **Symbol:**", stock.get("1. symbol"), "| **Region:**", stock.get("4. region"))
                else:
                    st.warning(results.get("Note") or results.get("Information") or "No stock results found.")
            except Exception as e:
                st.error(f"Search error: {e}")


# =====================================================================
# PAGE 2: STOCK ANALYSIS, SUPPORT & RESISTANCE, AI PREDICTION & PDF
# =====================================================================

elif page == "📊 Stock Analysis & AI":
    st.title("📊 Technical Analysis, Support & Resistance & AI")
    st.divider()

    col_in1, col_in2 = st.columns([2, 1])
    with col_in1:
        av_symbol = st.text_input(
            "Alpha Vantage Symbol",
            value=st.session_state.loaded_symbol,
            help="Example: RELIANCE.BSE, TCS.BSE, INFY.BSE, AAPL"
        ).strip().upper()
    with col_in2:
        av_company = st.text_input(
            "Company Name",
            value=st.session_state.loaded_company
        ).strip()

    if st.button("📥 Get Stock Data & Run Indicators", use_container_width=True):
        if not ALPHA_VANTAGE_API_KEY:
            st.error("Alpha Vantage API key not found in Secrets / .env file.")
        else:
            try:
                with st.spinner(f"Fetching daily data for {av_symbol}..."):
                    df = get_daily_stock_data(av_symbol)
                    df = calculate_indicators(df)
                    sr = detect_support_resistance(df)
                    risk = calculate_risk_metrics(df)

                st.session_state.loaded_df = df
                st.session_state.loaded_symbol = av_symbol
                st.session_state.loaded_company = av_company or av_symbol
                st.session_state.sr_levels = sr
                st.session_state.risk_metrics = risk
                st.session_state.stock_analysis_context = create_stock_context(
                    df, st.session_state.loaded_company, av_symbol, sr, risk
                )
                st.session_state.ai_analysis = None
                st.session_state.ai_prediction = None
                st.success(f"Stock data loaded for {av_symbol}!")
            except Exception as e:
                st.error(f"Stock data error: {e}")

    if st.session_state.loaded_df is not None:
        df = st.session_state.loaded_df
        sr = st.session_state.sr_levels
        risk = st.session_state.risk_metrics
        latest = df.iloc[-1]

        st.caption(f"Latest trading date: {df.index[-1].strftime('%d %b %Y')}")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Close Price", f"₹{latest['Close']:,.2f}")
        m2.metric("Open Price", f"₹{latest['Open']:,.2f}")
        m3.metric("Volume", f"{latest['Volume']:,.0f}")
        m4.metric("Risk Level", f"{risk['risk_level']} ({risk['volatility']:.1f}% Vol)")

        st.subheader("🎯 Support & Resistance Detector")
        sr_cols = st.columns(5)
        sr_cols[0].metric("Support 2 (S2)", f"₹{sr['Support 2 (S2)']:,.2f}")
        sr_cols[1].metric("Support 1 (S1)", f"₹{sr['Support 1 (S1)']:,.2f}")
        sr_cols[2].metric("Pivot Point", f"₹{sr['Pivot']:,.2f}")
        sr_cols[3].metric("Resistance 1 (R1)", f"₹{sr['Resistance 1 (R1)']:,.2f}")
        sr_cols[4].metric("Resistance 2 (R2)", f"₹{sr['Resistance 2 (R2)']:,.2f}")

        st.subheader("Candlestick Chart with Support & Resistance")
        fig = go.Figure()
        fig.add_trace(go.Candlestick(
            x=df.index, open=df["Open"], high=df["High"],
            low=df["Low"], close=df["Close"], name=st.session_state.loaded_symbol
        ))
        fig.add_hline(y=sr["Resistance 1 (R1)"], line_dash="dash", line_color="#ff5252", annotation_text="R1")
        fig.add_hline(y=sr["Support 1 (S1)"], line_dash="dash", line_color="#00e676", annotation_text="S1")
        fig.add_hline(y=sr["Pivot"], line_dash="dot", line_color="#ffd740", annotation_text="Pivot")
        fig.update_layout(
            template="plotly_dark", xaxis_title="Date", yaxis_title="Price (₹)",
            height=500, xaxis_rangeslider_visible=False
        )
        st.plotly_chart(fig, use_container_width=True)

        t1, t2, t3, t4, t5 = st.tabs(["SMA", "RSI", "MACD", "Volume", "Recent History"])
        with t1:
            sma_fig = go.Figure()
            sma_fig.add_trace(go.Scatter(x=df.index, y=df["Close"], name="Close"))
            sma_fig.add_trace(go.Scatter(x=df.index, y=df["SMA20"], name="SMA 20"))
            sma_fig.add_trace(go.Scatter(x=df.index, y=df["SMA50"], name="SMA 50"))
            sma_fig.update_layout(template="plotly_dark", height=380)
            st.plotly_chart(sma_fig, use_container_width=True)
        with t2:
            rsi_fig = go.Figure()
            rsi_fig.add_trace(go.Scatter(x=df.index, y=df["RSI"], name="RSI 14"))
            rsi_fig.add_hline(y=70, line_dash="dash", annotation_text="Overbought 70")
            rsi_fig.add_hline(y=30, line_dash="dash", annotation_text="Oversold 30")
            rsi_fig.update_layout(template="plotly_dark", height=350, yaxis_range=[0, 100])
            st.plotly_chart(rsi_fig, use_container_width=True)
        with t3:
            macd_fig = go.Figure()
            macd_fig.add_trace(go.Scatter(x=df.index, y=df["MACD"], name="MACD"))
            macd_fig.add_trace(go.Scatter(x=df.index, y=df["Signal"], name="Signal"))
            macd_fig.add_trace(go.Bar(x=df.index, y=df["Histogram"], name="Histogram"))
            macd_fig.update_layout(template="plotly_dark", height=380)
            st.plotly_chart(macd_fig, use_container_width=True)
        with t4:
            vol_fig = go.Figure()
            vol_fig.add_trace(go.Bar(x=df.index, y=df["Volume"], name="Volume"))
            vol_fig.update_layout(template="plotly_dark", height=350)
            st.plotly_chart(vol_fig, use_container_width=True)
        with t5:
            st.dataframe(df.tail(10).sort_index(ascending=False), use_container_width=True)

        st.divider()

        st.subheader("🤖 AI Analysis, Prediction & PDF Export")
        acol1, acol2, acol3 = st.columns(3)

        with acol1:
            if st.button("📋 Run AI Technical Analysis", use_container_width=True):
                try:
                    with st.spinner("Gemini is analyzing technical indicators..."):
                        st.session_state.ai_analysis = ask_gemini(
                            "Give a complete technical analysis: Overall Trend, SMA, RSI, MACD, Support/Resistance, Positive Signals, Negative Signals, and Conclusion.",
                            st.session_state.stock_analysis_context
                        )
                except Exception as e:
                    st.error(f"AI error: {e}")

        with acol2:
            if st.button("🔮 AI Prediction & Risk Analysis", use_container_width=True):
                try:
                    with st.spinner("Gemini is generating scenario outlook & risk analysis..."):
                        st.session_state.ai_prediction = ask_gemini(
                            "Based strictly on the indicators, volatility, max drawdown, and support/resistance levels, provide: "
                            "1. Short-Term Bias (Bullish / Neutral / Bearish), "
                            "2. Key Upside & Downside Watch Levels, "
                            "3. Detailed Risk Assessment (Volatility & Drawdown), "
                            "4. Educational Caution. Do not guarantee future prices.",
                            st.session_state.stock_analysis_context
                        )
                except Exception as e:
                    st.error(f"AI Prediction error: {e}")

        with acol3:
            if FPDF_AVAILABLE:
                combined_ai = (st.session_state.ai_analysis or "") + "\n\n" + (st.session_state.ai_prediction or "")
                pdf_bytes = generate_pdf_report(
                    st.session_state.loaded_company,
                    st.session_state.loaded_symbol,
                    df, sr, risk, combined_ai.strip()
                )
                st.download_button(
                    "📄 Download PDF Report",
                    data=pdf_bytes,
                    file_name=f"{st.session_state.loaded_symbol}_report.pdf",
                    mime="application/pdf",
                    use_container_width=True
                )
            else:
                st.warning("Install `fpdf` (`pip install fpdf`) to enable PDF export.")

        if st.session_state.ai_analysis:
            st.markdown("### 📋 AI Technical Analysis Report")
            st.markdown(st.session_state.ai_analysis)

        if st.session_state.ai_prediction:
            st.markdown("### 🔮 AI Prediction & Risk Analysis")
            st.caption("Disclaimer: Educational purpose only, not SEBI-registered financial advice.")
            st.markdown(st.session_state.ai_prediction)

    st.divider()

    st.subheader("💬 Gemini AI Stock Assistant")
    question = st.text_input("Ask a question about the stock market", placeholder="Example: Explain RSI and MACD for this stock")
    if st.button("Ask AI"):
        if question.strip():
            try:
                with st.spinner("Gemini is thinking..."):
                    answer = ask_gemini(question, st.session_state.stock_analysis_context)
                st.markdown("### AI Response")
                st.write(answer)
            except Exception as e:
                st.error(f"Gemini error: {e}")
        else:
            st.warning("Please enter a question.")


# =====================================================================
# PAGE 3: FUNDAMENTALS & FINANCIAL STATEMENTS
# =====================================================================

elif page == "🏢 Fundamentals & Financials":
    st.title("🏢 Fundamental Analysis & Financial Statements")
    st.caption("Company fundamentals, yearly financial statements, and quarterly growth from Yahoo Finance.")
    st.divider()

    financial_symbol = st.text_input(
        "Enter Yahoo Finance stock symbol",
        value="RELIANCE.NS",
        key="financial_symbol",
        help="Examples: RELIANCE.NS, TCS.NS, INFY.NS, AAPL"
    ).strip().upper()

    if st.button("Fetch Fundamentals & Financial Statements"):
        if not financial_symbol:
            st.warning("Please enter a valid stock symbol.")
        else:
            try:
                with st.spinner("Fetching company fundamentals and financial statements..."):
                    info, statements, statement_errors = get_fundamental_and_statement_data(financial_symbol)
                    quarterly_results = get_quarterly_growth_data(financial_symbol)

                st.session_state["financial_info"] = info
                st.session_state["financial_statements"] = statements
                st.session_state["quarterly_results"] = quarterly_results
                st.session_state["financial_symbol_loaded"] = financial_symbol
                st.session_state["financial_errors"] = statement_errors
                st.success(f"Financial data loaded for {financial_symbol}.")
            except Exception as exc:
                st.error(f"Financial data error: {exc}")

    if st.session_state.get("financial_symbol_loaded"):
        loaded_symbol = st.session_state["financial_symbol_loaded"]
        info = st.session_state.get("financial_info", {})
        statements = st.session_state.get("financial_statements", {})

        st.markdown(f"### {info.get('longName') or info.get('shortName') or loaded_symbol}")
        metric_rows = [
            ("Market Cap", display_fundamental_value(info, "Market Cap", ["marketCap"])),
            ("P/E Ratio", display_fundamental_value(info, "P/E Ratio", ["trailingPE", "forwardPE"])),
            ("EPS", display_fundamental_value(info, "EPS", ["trailingEps", "forwardEps"], prefix="₹")),
            ("Dividend Yield", display_fundamental_value(info, "Dividend Yield", ["dividendYield"], suffix="%")),
            ("52-Week High", display_fundamental_value(info, "52-Week High", ["fiftyTwoWeekHigh"], prefix="₹")),
            ("52-Week Low", display_fundamental_value(info, "52-Week Low", ["fiftyTwoWeekLow"], prefix="₹")),
            ("Book Value", display_fundamental_value(info, "Book Value", ["bookValue"], prefix="₹")),
            ("Return on Equity", display_fundamental_value(info, "Return on Equity", ["returnOnEquity"], suffix="%")),
            ("Debt to Equity", display_fundamental_value(info, "Debt to Equity", ["debtToEquity"])),
        ]
        metric_cols = st.columns(3)
        for index, (label, value) in enumerate(metric_rows):
            metric_cols[index % 3].metric(label, value)

        st.divider()
        show_financial_statement("Income Statement", statements.get("Income Statement", pd.DataFrame()))
        show_financial_statement("Balance Sheet", statements.get("Balance Sheet", pd.DataFrame()))
        show_financial_statement("Cash Flow Statement", statements.get("Cash Flow", pd.DataFrame()))

        st.divider()
        st.markdown("### 📈 Quarterly Results & Growth Analysis")
        quarterly = st.session_state.get("quarterly_results", pd.DataFrame())
        if quarterly is None or quarterly.empty:
            st.info("Quarterly revenue/profit data is not available for this ticker right now.")
        else:
            display_quarterly = quarterly.copy()
            for col in [c for c in display_quarterly.columns if "Growth" in c]:
                display_quarterly[col] = display_quarterly[col].map(lambda v: f"{v:.2f}%" if pd.notna(v) else "N/A")
            for col in [c for c in ["Revenue", "Net Profit"] if c in display_quarterly.columns]:
                display_quarterly[col] = display_quarterly[col].map(lambda v: f"₹{v:,.0f}" if pd.notna(v) else "N/A")
            st.dataframe(display_quarterly, use_container_width=True)

            chart_data = quarterly.iloc[::-1].copy()
            qfig = go.Figure()
            if "Revenue" in chart_data.columns:
                qfig.add_trace(go.Bar(x=chart_data["Period"], y=chart_data["Revenue"], name="Revenue", yaxis="y"))
            if "Net Profit" in chart_data.columns:
                qfig.add_trace(go.Scatter(x=chart_data["Period"], y=chart_data["Net Profit"], name="Net Profit", mode="lines+markers", yaxis="y2"))
            qfig.update_layout(
                template="plotly_dark", title="Quarterly Revenue vs Net Profit",
                yaxis=dict(title="Revenue"),
                yaxis2=dict(title="Net Profit", overlaying="y", side="right", showgrid=False),
                height=420, legend=dict(orientation="h")
            )
            st.plotly_chart(qfig, use_container_width=True)


# =====================================================================
# PAGE 4: STOCK COMPARISON DASHBOARD
# =====================================================================

elif page == "⚖️ Stock Comparison":
    st.title("⚖️ Stock Comparison Dashboard")
    st.caption("Compare normalized returns and key fundamentals side-by-side.")
    st.divider()

    comp_input = st.text_input(
        "Enter comma-separated Yahoo Finance symbols",
        value="RELIANCE.NS, TCS.NS, INFY.NS"
    )
    period = st.selectbox("Comparison Period", ["1mo", "3mo", "6mo", "1y", "2y"], index=2)

    if st.button("Compare Stocks"):
        symbols = [s.strip().upper() for s in comp_input.split(",") if s.strip()]
        if len(symbols) < 2:
            st.warning("Enter at least 2 symbols to compare.")
        else:
            fig = go.Figure()
            rows = []
            with st.spinner("Fetching comparison data..."):
                for sym in symbols:
                    try:
                        t = yf.Ticker(sym)
                        hist = t.history(period=period)
                        info = t.get_info() or {}
                        if not hist.empty:
                            norm = (hist["Close"] / hist["Close"].iloc[0] - 1) * 100
                            fig.add_trace(go.Scatter(x=hist.index, y=norm, mode="lines", name=sym))
                            rows.append({
                                "Symbol": sym,
                                "Current Price": f"₹{hist['Close'].iloc[-1]:,.2f}",
                                f"{period} Return": f"{norm.iloc[-1]:+.2f}%",
                                "Market Cap": display_fundamental_value(info, "Market Cap", ["marketCap"]),
                                "P/E Ratio": display_fundamental_value(info, "P/E", ["trailingPE", "forwardPE"]),
                                "ROE": display_fundamental_value(info, "ROE", ["returnOnEquity"], suffix="%"),
                            })
                    except Exception as e:
                        st.warning(f"Could not load {sym}: {e}")

            if rows:
                fig.update_layout(
                    template="plotly_dark",
                    title=f"Normalized Performance Comparison ({period})",
                    yaxis_title="Return (%)",
                    height=450
                )
                st.plotly_chart(fig, use_container_width=True)
                st.dataframe(pd.DataFrame(rows), use_container_width=True)


# =====================================================================
# PAGE 5: PORTFOLIO TRACKER & STOCK WATCHLIST (SUPABASE CLOUD)
# =====================================================================

elif page == "💼 Portfolio & Watchlist":
    st.title("💼 Portfolio Tracker & Watchlist")
    st.caption("All holdings and watchlist items are saved permanently in Supabase Cloud.")
    st.divider()

    sb = get_supabase()
    tab_port, tab_watch = st.tabs(["📊 My Portfolio", "⭐ My Watchlist"])

    # --- PORTFOLIO TAB ---
    with tab_port:
        with st.form("add_holding_form"):
            p1, p2, p3 = st.columns(3)
            p_sym = p1.text_input("Stock Symbol (Yahoo)", placeholder="RELIANCE.NS").strip().upper()
            p_qty = p2.number_input("Quantity", min_value=0.01, value=10.0, step=1.0)
            p_price = p3.number_input("Buy Price (₹)", min_value=0.01, value=1000.0, step=10.0)
            if st.form_submit_button("➕ Add to Portfolio"):
                if p_sym:
                    try:
                        sb.table("portfolio").insert({
                            "user_id": user["id"],
                            "symbol": p_sym,
                            "quantity": float(p_qty),
                            "buy_price": float(p_price),
                        }).execute()
                        st.success(f"Added {p_qty} shares of {p_sym}.")
                        st.rerun()
                    except Exception as e:
                        st.error(f"Could not add holding: {e}")

        try:
            holdings = (
                sb.table("portfolio")
                .select("*")
                .eq("user_id", user["id"])
                .order("id", desc=True)
                .execute()
                .data
            )
        except Exception as e:
            st.error(f"Error loading portfolio: {e}")
            holdings = []

        if holdings:
            port_rows = []
            total_inv = 0.0
            total_cur = 0.0
            for h in holdings:
                quote = get_live_quote(h["symbol"])
                live_p = quote["price"] if quote else h["buy_price"]
                inv = h["quantity"] * h["buy_price"]
                cur_val = h["quantity"] * live_p
                pnl = cur_val - inv
                pnl_pct = (pnl / inv * 100) if inv else 0.0
                total_inv += inv
                total_cur += cur_val
                port_rows.append({
                    "ID": h["id"],
                    "Symbol": h["symbol"],
                    "Qty": h["quantity"],
                    "Buy Price": f"₹{h['buy_price']:,.2f}",
                    "Live Price": f"₹{live_p:,.2f}",
                    "Invested": f"₹{inv:,.2f}",
                    "Current Value": f"₹{cur_val:,.2f}",
                    "P&L": f"₹{pnl:+,.2f} ({pnl_pct:+.2f}%)"
                })

            total_pnl = total_cur - total_inv
            total_pnl_pct = (total_pnl / total_inv * 100) if total_inv else 0.0
            mc1, mc2, mc3 = st.columns(3)
            mc1.metric("Total Invested", f"₹{total_inv:,.2f}")
            mc2.metric("Current Value", f"₹{total_cur:,.2f}")
            mc3.metric("Total P&L", f"₹{total_pnl:+,.2f}", f"{total_pnl_pct:+.2f}%")

            st.dataframe(pd.DataFrame(port_rows), use_container_width=True)

            del_id = st.selectbox("Select Holding ID to remove", [h["id"] for h in holdings])
            if st.button("🗑️ Remove Selected Holding"):
                try:
                    sb.table("portfolio").delete().eq("id", del_id).eq("user_id", user["id"]).execute()
                    st.rerun()
                except Exception as e:
                    st.error(f"Error removing holding: {e}")
        else:
            st.info("Your portfolio is empty. Add your first stock above.")

    # --- WATCHLIST TAB ---
    with tab_watch:
        w1, w2 = st.columns([3, 1])
        w_sym = w1.text_input("Add Symbol to Watchlist", placeholder="TCS.NS").strip().upper()
        if w2.button("➕ Add", use_container_width=True) and w_sym:
            try:
                sb.table("watchlist").insert({
                    "user_id": user["id"],
                    "symbol": w_sym,
                }).execute()
                st.success(f"{w_sym} added to watchlist.")
                st.rerun()
            except Exception as e:
                if "duplicate" in str(e).lower() or "23505" in str(e):
                    st.warning(f"{w_sym} is already in your watchlist.")
                else:
                    st.error(f"Error adding to watchlist: {e}")

        try:
            w_items = (
                sb.table("watchlist")
                .select("*")
                .eq("user_id", user["id"])
                .order("id", desc=True)
                .execute()
                .data
            )
        except Exception as e:
            st.error(f"Error loading watchlist: {e}")
            w_items = []

        if w_items:
            for item in w_items:
                quote = get_live_quote(item["symbol"])
                c1, c2, c3, c4 = st.columns([2, 2, 2, 1])
                c1.markdown(f"**{item['symbol']}**")
                if quote:
                    c2.write(f"₹{quote['price']:,.2f}")
                    c3.write(f"{quote['change']:+,.2f} ({quote['change_pct']:+.2f}%)")
                else:
                    c2.write("N/A")
                    c3.write("N/A")
                if c4.button("❌", key=f"del_w_{item['id']}"):
                    try:
                        sb.table("watchlist").delete().eq("id", item["id"]).eq("user_id", user["id"]).execute()
                        st.rerun()
                    except Exception as e:
                        st.error(f"Error removing item: {e}")
        else:
            st.info("No stocks in your watchlist yet.")


# =====================================================================
# PAGE 6: PRICE ALERTS & NOTIFICATIONS (SUPABASE CLOUD)
# =====================================================================

elif page == "🔔 Price Alerts":
    st.title("🔔 Price Alerts & Notifications")
    st.caption("Set target prices and check live triggers against Yahoo Finance data.")
    st.divider()

    sb = get_supabase()

    with st.form("alert_form"):
        a1, a2, a3 = st.columns(3)
        a_sym = a1.text_input("Stock Symbol", placeholder="RELIANCE.NS").strip().upper()
        a_cond = a2.selectbox("Condition", ["Above", "Below"])
        a_target = a3.number_input("Target Price (₹)", min_value=0.01, value=1500.0, step=10.0)
        if st.form_submit_button("🔔 Create Price Alert"):
            if a_sym:
                try:
                    sb.table("alerts").insert({
                        "user_id": user["id"],
                        "symbol": a_sym,
                        "target_price": float(a_target),
                        "condition": a_cond,
                        "status": "Active",
                    }).execute()
                    st.success(f"Alert set for {a_sym} {a_cond} ₹{a_target:,.2f}")
                    st.rerun()
                except Exception as e:
                    st.error(f"Could not create alert: {e}")

    if st.button("🔄 Check Alerts Now"):
        get_live_quote.clear()
        st.rerun()

    try:
        alerts = (
            sb.table("alerts")
            .select("*")
            .eq("user_id", user["id"])
            .order("id", desc=True)
            .execute()
            .data
        )
    except Exception as e:
        st.error(f"Error loading alerts: {e}")
        alerts = []

    if alerts:
        for al in alerts:
            quote = get_live_quote(al["symbol"])
            live_p = quote["price"] if quote else None
            triggered = False
            if live_p is not None:
                if al["condition"] == "Above" and live_p >= al["target_price"]:
                    triggered = True
                elif al["condition"] == "Below" and live_p <= al["target_price"]:
                    triggered = True

            col_msg, col_del = st.columns([6, 1])
            with col_msg:
                if triggered:
                    st.markdown(
                        f"<div class='alert-triggered'>🚨 <b>TRIGGERED:</b> {al['symbol']} is at "
                        f"<b>₹{live_p:,.2f}</b> (Target: {al['condition']} ₹{al['target_price']:,.2f})</div>",
                        unsafe_allow_html=True
                    )
                else:
                    price_str = f"₹{live_p:,.2f}" if live_p else "N/A"
                    st.markdown(
                        f"<div class='alert-ok'>✅ <b>ACTIVE:</b> {al['symbol']} | Current: {price_str} | "
                        f"Target: {al['condition']} ₹{al['target_price']:,.2f}</div>",
                        unsafe_allow_html=True
                    )
            with col_del:
                if st.button("🗑️", key=f"del_al_{al['id']}"):
                    try:
                        sb.table("alerts").delete().eq("id", al["id"]).eq("user_id", user["id"]).execute()
                        st.rerun()
                    except Exception as e:
                        st.error(f"Error deleting alert: {e}")
    else:
        st.info("No price alerts set yet.")


# ---------------- FOOTER ----------------

st.divider()
st.caption(
    "Educational research platform. Historical stock data, AI outputs, and "
    "technical indicators do not guarantee future market performance."
)
