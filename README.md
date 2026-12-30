# AI Hedge Fund Simulator (Paper Only)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MeNitinsethi/ai-hedge-fund-simulator/blob/main/notebook.ipynb)

Three rule-based analyst agents vote on synthetic prices; a backtest reports risk metrics. Simulated money only.

> **PAPER / SIMULATED ONLY. Synthetic prices, simulated money, no real orders, no investment advice, and no promise or expectation of returns. A backtest on synthetic data validates code, not a strategy.**

## The story, in plain words

A hedge fund, stripped to its skeleton, is a committee: a value analyst who likes cheap assets, a momentum analyst who follows trends, and a sentiment analyst who watches the crowd. This project simulates that committee with simple transparent rules, lets them vote on made-up (synthetic) prices, and grades the result with proper risk metrics — drawdown, volatility, Sharpe ratio. No real market, no real orders, no real money.

## Why this is used

Multi-agent voting is how many real investment and AI systems are structured: specialised agents, an ensemble decision, and risk measurement afterwards. Simulating it safely teaches ensemble design and backtesting discipline without touching a broker.

## Where else this pattern is usable

Teaching ensemble methods and backtesting, prototyping agent-voting architectures, risk-metric literacy, and interview discussion of how you would validate a strategy before trusting it.

## How Nitin can explain he worked on it

> "I built three deterministic analyst agents (value, momentum, sentiment) over seeded synthetic prices, combined their votes into a position, and backtested with equity curve, Sharpe, max drawdown and win rate. It is paper-only by design: I can explain exactly why a backtest on synthetic data proves the plumbing works, not that a strategy makes money."

## Architecture

Seeded synthetic price series (numpy random walk) -> value/momentum/sentiment signals in {-1,0,+1} -> majority vote -> position (+1/0/-1) -> daily returns -> equity curve + risk metrics. Disclaimer printed in code, demo and README.

```text
src/hedge_fund.py   core logic (original code, stdlib + numpy only)
src/demo.py            runnable demo, offline, no paid APIs
tests/                 unittest suite (run it below)
notebook.ipynb         guided walkthrough with numbers and charts
```

## Run it

```bash
pip install -r requirements.txt
python src/demo.py
python -m unittest discover -s tests -v
```

Everything runs offline. There are no API keys, no network calls and no
paid services. Open `notebook.ipynb` for the explained walkthrough.

## Inspiration credit

Inspired by the project list in the Instagram series **'30 AI Projects'**
by **@jaggs.hq**, credited here as a reference for the idea only. All code,
text and data in this repository are original and written from scratch;
no third-party code was copied.
