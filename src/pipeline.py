import ingest
import hmm_model
import lstm_model
import time

def run_pipeline():
    print("--- STARTING PIPELINE ---")
    
    print("\n[Step 1] Ingesting Data...")
    ingest.ingest_market_data("SPY")
    
    print("\n[Step 2] Training Regime Model (HMM)...")
    hmm_model.train_hmm("SPY")
    
    print("\n[Step 3] Training Prediction Model (LSTM)...")
    lstm_model.train_lstm("SPY")
    
    print("\n--- PIPELINE FINISHED ---")

if __name__ == "__main__":
    run_pipeline()