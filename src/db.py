import os
import pandas as pd
from sqlalchemy import create_engine

def get_db_engine():
    """Creates a SQLAlchemy engine using env variables."""
    user = os.getenv("POSTGRES_USER", "admin")
    password = os.getenv("POSTGRES_PASSWORD", "admin")
    host = os.getenv("POSTGRES_HOST", "db")
    port = os.getenv("POSTGRES_PORT", "5432")
    dbname = os.getenv("POSTGRES_DB", "market_db")
    
    url = f"postgresql://{user}:{password}@{host}:{port}/{dbname}"
    return create_engine(url)

def run_query(query):
    """Run a read-only query and return a DataFrame."""
    engine = get_db_engine()
    return pd.read_sql(query, engine)