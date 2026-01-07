-- 1. Dimension Tables
CREATE TABLE IF NOT EXISTS dim_asset (
    asset_id SERIAL PRIMARY KEY,
    ticker VARCHAR(10) UNIQUE NOT NULL,
    asset_name VARCHAR(100)
);

-- 2. Fact Table: Daily Prices
CREATE TABLE IF NOT EXISTS fact_prices (
    price_id SERIAL PRIMARY KEY,
    asset_id INT REFERENCES dim_asset(asset_id),
    date_key DATE NOT NULL,
    close_price NUMERIC(12, 4),
    daily_return NUMERIC(10, 6),
    UNIQUE(asset_id, date_key)
);