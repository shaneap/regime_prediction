import pandas as pd
import numpy as np
from sqlalchemy import text
from hmmlearn.hmm import GaussianHMM
from db import get_db_engine

def get_training_data(ticker="SPY"):
    """Fetch price data and engineer features."""
    engine = get_db_engine()
    
    query = text("""
        SELECT 
            p.date_key, 
            p.daily_return 
        FROM fact_prices p
        JOIN dim_asset a ON p.asset_id = a.asset_id
        WHERE a.ticker = :ticker
        ORDER BY p.date_key ASC
    """)
    
    df = pd.read_sql(query, engine, params={"ticker": ticker})
    
    # Feature Engineering: Rolling Volatility (Standard Deviation)
    # We use a 21-day window (approx 1 trading month)
    df['rolling_vol'] = df['daily_return'].rolling(window=21).std()
    
    # Drop NaN values created by the rolling window
    df = df.dropna()
    
    return df

def init_results_table(engine):
    """Create the results table if it doesn't exist."""
    create_table_sql = text("""
        CREATE TABLE IF NOT EXISTS fact_regime_labels (
            regime_id SERIAL PRIMARY KEY,
            date_key DATE,
            ticker VARCHAR(10),
            regime_state INT,
            regime_prob NUMERIC(5, 4),
            UNIQUE(ticker, date_key)
        );
    """)
    with engine.connect() as conn:
        conn.execute(create_table_sql)
        conn.commit()

def train_hmm(ticker="SPY", n_components=2):
    print(f"Training HMM for {ticker}...")
    
    # 1. Get Data
    df = get_training_data(ticker)
    
    if df.empty:
        print("No data found. Did you run ingest.py?")
        return

    # 2. Prepare Features for HMM
    # We use Returns and Volatility to distinguish regimes
    X = df[['daily_return', 'rolling_vol']].values
    
    # 3. Fit Model
    # GaussianHMM assumes features are normally distributed
    model = GaussianHMM(n_components=n_components, covariance_type="full", n_iter=100, random_state=42)
    model.fit(X)
    
    # 4. Predict States
    hidden_states = model.predict(X)
    
    # 5. Analyze Regimes (Which one is the "Crash" regime?)
    df['regime'] = hidden_states
    
    print("\n--- Regime Statistics ---")
    stats = df.groupby('regime')[['daily_return', 'rolling_vol']].agg(['mean', 'std'])
    print(stats)
    print("-------------------------")
    
    # Logic to identify the 'Volatile/Bear' regime
    # Usually, the regime with higher volatility (std of returns) is the Bear market
    # We want to ensure State 1 is always 'High Vol' for consistency if you prefer
    
    # 6. Save to Database
    engine = get_db_engine()
    init_results_table(engine)
    
    print("Saving results to SQL...")
    
    # Prepare DataFrame for upload
    df_upload = pd.DataFrame({
        'date_key': df['date_key'],
        'ticker': ticker,
        'regime_state': df['regime'],
        'regime_prob': 0.0 # Placeholder, hmmlearn requires separate call for probs if needed
    })
    
    with engine.connect() as conn:
        # Clear old results for this ticker to avoid duplicates
        conn.execute(text("DELETE FROM fact_regime_labels WHERE ticker = :ticker"), {"ticker": ticker})
        conn.commit()
        
        df_upload.to_sql('fact_regime_labels', engine, if_exists='append', index=False, method='multi', chunksize=1000)
    
    print("Success! Regimes stored.")

if __name__ == "__main__":
    train_hmm()