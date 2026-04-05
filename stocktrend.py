import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from datetime import date, timedelta
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

st.set_page_config(page_title="Smart Stock Analyzer", layout="wide")
st.title("📈 Smart Stock Analyzer & UTbot Indicator")
st.write("Search any NSE stock or NIFTY, see candlestick chart with SMA & UTbot-style indicator and trend prediction.")

# ----------------------
# Built-in NSE stock dictionary (name -> symbol)
nse_stocks_dict = {
    "TCS":"TCS.NS","RELIANCE":"RELIANCE.NS","INFY":"INFY.NS","HDFCBANK":"HDFCBANK.NS",
    "ICICIBANK":"ICICIBANK.NS","JSWSTEEL":"JSWSTEEL.NS","BAJAJFINANCE":"BAJFINANCE.NS",
    "LT":"LT.NS","NIFTY":"^NSEI","HCLTECH":"HCLTECH.NS","AXISBANK":"AXISBANK.NS",
    "SBIN":"SBIN.NS","MARUTI":"MARUTI.NS","WIPRO":"WIPRO.NS","KOTAKBANK":"KOTAKBANK.NS",
    "TITAN":"TITAN.NS","ULTRACEMCO":"ULTRACEMCO.NS","POWERGRID":"POWERGRID.NS","NTPC":"NTPC.NS",
    "ONGC":"ONGC.NS","ADANIPORTS":"ADANIPORTS.NS","BHARTIARTL":"BHARTIARTL.NS","GRASIM":"GRASIM.NS",
    "HINDUNILVR":"HINDUNILVR.NS","CIPLA":"CIPLA.NS","TECHM":"TECHM.NS","INDUSINDBK":"INDUSINDBK.NS",
    "HEROMOTOCO":"HEROMOTOCO.NS","TATASTEEL":"TATASTEEL.NS","BRITANNIA":"BRITANNIA.NS",
    "DIVISLAB":"DIVISLAB.NS","EICHERMOT":"EICHERMOT.NS","BPCL":"BPCL.NS","SHREECEM":"SHREECEM.NS",
    "COALINDIA":"COALINDIA.NS","SUNPHARMA":"SUNPHARMA.NS","IOC":"IOC.NS","JSWENERGY":"JSWENERGY.NS",
    "SBILIFE":"SBILIFE.NS","HINDALCO":"HINDALCO.NS","APOLLOHOSP":"APOLLOHOSP.NS","DRREDDY":"DRREDDY.NS",
    "BAJAJFINSV":"BAJAJFINSV.NS","M&M":"M&M.NS","PIDILITIND":"PIDILITIND.NS","ADANIGREEN":"ADANIGREEN.NS",
    "TATAMOTORS":"TATAMOTORS.NS","BPCL":"BPCL.NS","VEDL":"VEDL.NS"
}

# ----------------------
# 1. User input
stock_input = st.text_input("Enter stock name (e.g., TCS, JSWSTEEL, RELIANCE, NIFTY):", "TCS").upper()

# ----------------------
# 2. Match stock
symbol = nse_stocks_dict.get(stock_input)
if symbol is None:
    st.error("Stock not found. Please type a valid NSE stock name or NIFTY.")
    st.stop()

# ----------------------
# 3. Fetch last 1 year data
@st.cache_data(ttl=300)
def fetch_data(symbol):
    end_date = date.today()
    start_date = end_date - timedelta(days=365)
    try:
        df = yf.download(symbol, start=start_date, end=end_date, auto_adjust=True)
        return df
    except:
        return pd.DataFrame()

with st.spinner(f"Fetching data for {symbol}..."):
    df = fetch_data(symbol)

# ----------------------
# 4. Error-proof check
if df.empty or len(df) < 50:
    st.error("Not enough data to analyze this stock. Try another one.")
    st.stop()

# ----------------------
# 5. SMA
df['SMA20'] = df['Close'].rolling(20).mean()
df['SMA50'] = df['Close'].rolling(50).mean()

# Buy/Sell signals
df['Signal'] = 0
df.loc[(df['SMA20'] > df['SMA50']), 'Signal'] = 1
df.loc[(df['SMA20'] < df['SMA50']), 'Signal'] = -1

# ----------------------
# 6. UTbot indicator
k = 0.1
ut_line = [df['Close'].iloc[0]]
ut_color = ['green']
for i in range(1, len(df)):
    prev = ut_line[-1]
    price = df['Close'].iloc[i]
    val = prev + k * (price - prev)
    ut_line.append(val)
    ut_color.append('green' if price > val else 'red')
df['UTLine'] = ut_line
df['UTColor'] = ut_color

# ----------------------
# 7. Plot chart
fig = go.Figure()
fig.add_trace(go.Candlestick(x=df.index, open=df['Open'], high=df['High'], low=df['Low'], close=df['Close'], name="Price"))
fig.add_trace(go.Scatter(x=df.index, y=df['SMA20'], line=dict(color='orange', width=1.5), name='SMA20'))
fig.add_trace(go.Scatter(x=df.index, y=df['SMA50'], line=dict(color='green', width=1.5), name='SMA50'))

for i in range(1, len(df)):
    fig.add_trace(go.Scatter(
        x=[df.index[i-1], df.index[i]],
        y=[df['UTLine'].iloc[i-1], df['UTLine'].iloc[i]],
        mode='lines',
        line=dict(color=df['UTColor'].iloc[i], width=3),
        showlegend=False
    ))

buys = df[df['Signal'] == 1]
sells = df[df['Signal'] == -1]

fig.add_trace(go.Scatter(x=buys.index, y=buys['Close'], mode='markers', marker_symbol='triangle-up', marker_color='green', marker_size=10, name="Buy Signal"))
fig.add_trace(go.Scatter(x=sells.index, y=sells['Close'], mode='markers', marker_symbol='triangle-down', marker_color='red', marker_size=10, name="Sell Signal"))

fig.update_layout(title=f"{stock_input} Price Chart with SMA & UTbot", xaxis_title="Date", yaxis_title="Price", template="plotly_dark")
st.plotly_chart(fig, use_container_width=True)

# ----------------------
# 8. Latest advice
latest_signal = df['Signal'].iloc[-1]
advice = "HOLD"
if latest_signal == 1:
    advice = "BUY"
elif latest_signal == -1:
    advice = "SELL"
st.subheader(f"📌 Latest Advice for {stock_input}: **{advice}**")

# ----------------------
# 9. Next day prediction
df['Price Diff'] = df['Close'].diff()
df['Target'] = (df['Price Diff'].shift(-1) > 0).astype(int)
df.dropna(inplace=True)

X = df[['Close', 'SMA20', 'SMA50']]
y = df['Target']

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, shuffle=False)
model = LogisticRegression()
model.fit(X_train, y_train)

last_feat = X_scaled[-1].reshape(1, -1)
pred = model.predict(last_feat)[0]
conf = model.predict_proba(last_feat)[0][pred]
trend = "UP ⬆️" if pred == 1 else "DOWN ⬇️"

st.subheader(f"📅 Predicted Next Day Movement: **{trend}** (Confidence: {conf*100:.1f}%)")

# ----------------------
# 10. Beginner explanation
st.markdown("""
**How to interpret this chart:**  
- 📊 Candlestick = Daily OHLC price  
- 🟧 SMA20 = Short-term trend  
- 🟩 SMA50 = Long-term trend  
- UTbot line = Trend-following indicator: **green = buy**, **red = sell**  
- ▲ Green triangle = Buy signal (SMA crossover)  
- ▼ Red triangle = Sell signal (SMA crossover)  
- Latest advice = Action based on SMA crossover  
- Next day prediction = ML trend forecast
""")
