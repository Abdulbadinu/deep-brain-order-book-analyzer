
# Deep Brain Order Book Analyzer

An independent cryptocurrency market analysis application developed for the Astarter community.

## Overview

Deep Brain Order Book Analyzer retrieves cryptocurrency order-book snapshots from supported exchange APIs and analyzes market liquidity, order walls, market conditions and historical observations.

The application is designed to provide structured market information through an interactive dashboard.

## Features

- Multi-pair cryptocurrency market analysis
- Multi-market order-book comparison
- Bid and ask liquidity analysis
- Spread and mid-price calculations
- Liquidity imbalance analysis
- Order wall detection
- Market intelligence indicators
- Historical market observations
- Order wall persistence analysis
- Downloadable market reports
- Interactive visualizations

## Supported Trading Pairs

- BTC/USDT
- ETH/USDT
- BNB/USDT
- SOL/USDT
- XRP/USDT
- BTC/USD
- ETH/USD
- SOL/USD

Availability depends on the configured data providers.

## Technologies

- Python
- Streamlit
- Pandas
- NumPy
- Requests
- Plotly

## Project Structure

```text
deep-brain-order-book-analyzer/
│
├── app_multi_pair.py
├── market_engine.py
├── requirements.txt
├── README.md
└── .gitignore
