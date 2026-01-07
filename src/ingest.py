import yfinance as yf
import pandas as pd
from sqlalchemy import text
from db import get_db_engine

def ingest_market_data(ticker="SPY"):
    print(f"Fetching data for {ticker}...")
    
    # 1. Fetch from Yahoo Finance
    data = yf.download(ticker, start="2000-01-01", progress=False, auto_adjust=True)
    
    if data.empty:
        print("No data found. Check your internet or ticker symbol.")
        return

    # 2. Clean Data - CRITICAL FIX FOR 2D ARRAYS
    
    # Flatten column names if they are MultiIndex (common in new yfinance)
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    # Reset index so 'Date' becomes a column
    data = data.reset_index()
    
    # Rename columns to ensure consistency
    # yfinance usually returns 'Date', 'Close', 'High', 'Low', 'Open', 'Volume'
    # If auto_adjust=True, 'Close' is already adjusted.
    
    # Safely handle column renaming
    rename_map = {'Adj Close': 'Close'}
    data.rename(columns=rename_map, inplace=True)
    
    # Ensure we strictly have the columns we need
    if 'Close' not in data.columns:
        print(f"Error: 'Close' column missing. Columns found: {data.columns}")
        return

    # Calculate returns
    # .squeeze() ensures that if 'Close' is (N, 1), it becomes (N,)
    close_series = data['Close'].squeeze()
    data['Return'] = close_series.pct_change()
    
    # Drop NaNs created by pct_change
    data = data.dropna()
    
    # 3. Connect to DB
    engine = get_db_engine()
    
    try:
        with engine.connect() as conn:
            # 4. Insert Ticker into dim_asset
            query = text("INSERT INTO dim_asset (ticker, asset_name) VALUES (:ticker, :name) ON CONFLICT (ticker) DO NOTHING")
            conn.execute(query, {"ticker": ticker, "name": f"{ticker} ETF"})
            conn.commit() 

            # Get the asset_id
            query_id = text("SELECT asset_id FROM dim_asset WHERE ticker = :ticker")
            result = conn.execute(query_id, {"ticker": ticker})
            asset_id = result.scalar()
            
            print(f"Asset ID for {ticker} is {asset_id}")
            
            # Clear existing data for this asset
            delete_query = text("DELETE FROM fact_prices WHERE asset_id = :asset_id")
            conn.execute(delete_query, {"asset_id": asset_id})
            conn.commit()

    except Exception as e:
        print(f"Error handling database operations: {e}")
        return

    # 5. Format for fact_prices
    # THE FIX: converting to numpy and flattening ensures 1D shape
    df_upload = pd.DataFrame({
        'asset_id': asset_id,
        'date_key': data['Date'],
        'close_price': data['Close'].to_numpy().flatten(),  # <--- Forces 1D array
        'daily_return': data['Return'].to_numpy().flatten() # <--- Forces 1D array
    })
    
    print(f"Uploading {len(df_upload)} rows to database...")
    
    # 6. Upload to Postgres
    try:
        df_upload.to_sql('fact_prices', engine, if_exists='append', index=False, method='multi', chunksize=1000)
        print("Success! Data ingested.")
    except Exception as e:
        print(f"Error uploading data: {e}")

if __name__ == "__main__":
    ingest_market_data()