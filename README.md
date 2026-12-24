# ICT: market structure on NIFTY 50 charts

Turns NIFTY 50 tick data into 15-minute candles and marks Smart Money Concepts (ICT) market structure on the chart:

- **Swing highs and lows:** a candle whose high (or low) is beyond the two candles on each side.
- **Bullish BOS (green, break of structure):** price closes above the last swing high.
- **Bearish CHOCH (red, change of character):** price closes below the last swing low while the trend is up.

A swing is only certain two candles after it forms, so the marks describe past charts. They are not signals you could have traded at that moment.

The full rules are in `ICT_Logic_Sheet_Candle_Structure (1).pdf`.

![15-minute NIFTY 50 candles with BOS and CHOCH marked](nifty_candlestick_15m_2024_BOS_CHOCH.png)

## Run it

```bash
pip install -r requirements.txt
python visualize_nifty_data.py
```

The tick data is in `extracted_data/`, one Parquet file per trading day: 49 days between April 2024 and June 2025.

This is a study of chart structure, not a trading strategy or investment advice. The rules have not been backtested.
