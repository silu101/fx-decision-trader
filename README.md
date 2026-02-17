# FX Decision-Theoretic Trading System

An end-to-end FX trading system that integrates machine learning, probabilistic decision-making, and realistic backtesting.

## 🚀 Overview

This project builds a production-style trading pipeline for USD/JPY using:

- Data ingestion via Interactive Brokers API
- Feature engineering on 4-hour bars
- XGBoost-based probabilistic prediction
- Probability calibration (isotonic)
- Decision-theoretic execution (edge-based policy)
- Walk-forward backtesting with realistic execution (no lookahead)

## ⚙️ Key Features

- **End-to-end pipeline**: ingestion → features → model → decision → backtest
- **Cost-aware trading**: includes spread + slippage
- **Realistic execution**: 1-bar delay to eliminate lookahead bias
- **Walk-forward validation**: rolling retrain + test
- **Modular architecture**: production-ready structure

## 📁 Project Structure

src/fxdt/ # core modules (data, models, backtest)
scripts/ # pipeline scripts
configs/ # YAML configs


## ▶️ How to Run

```bash
# install dependencies
pip install -r requirements.txt

# run pipeline
python scripts/ingest_ibkr.py
python scripts/build_features.py
python scripts/train_model.py
python scripts/walkforward_backtest.py
