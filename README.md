# Regime-Aware Market Prediction System

![Python](https://img.shields.io/badge/Python-3.9-blue) ![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-red) ![Docker](https://img.shields.io/badge/Docker-Containerized-2496ED) ![PostgreSQL](https://img.shields.io/badge/PostgreSQL-Data%20Warehouse-336791)

> **A quantitative pipeline that detects latent market regimes (Bull/Bear) using Hidden Markov Models (HMM) and uses them to condition a Deep Learning (LSTM) forecaster.**

## 📌 Project Overview
Traditional price forecasting models often fail during market crashes because they assume a single distribution of returns. This project builds a **regime-switching** system that first classifies the market state (e.g., Low Volatility vs. High Volatility) and uses that context to improve downstream price predictions.

**Key Features:**
* **Infrastructure-First:** Fully containerized with Docker and powered by a PostgreSQL data warehouse.
* **Math-Heavy:** Implements Gaussian HMMs for unsupervised regime detection.
* **Deep Learning:** PyTorch LSTM network that consumes regime-aware features.
* **Automated:** CI/CD pipeline via GitHub Actions to run daily ETL and training.

---

## 🏗️ Architecture

The system follows a modular ETL (Extract, Transform, Load) & ML architecture:

```mermaid
graph LR
    A["Yahoo Finance / FRED"] -->|"Ingest Script"| B("PostgreSQL Warehouse")
    B -->|"Fetch Returns & Volatility"| C["HMM Regime Detector"]
    C -->|"Tag Regimes (0/1)"| B
    B -->|"Regime + Price Features"| D["LSTM Prediction Model"]
    D -->|"Forecast"| E["Output Logs / Dashboard"]