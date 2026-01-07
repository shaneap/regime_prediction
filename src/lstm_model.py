import torch
import torch.nn as nn
import pandas as pd
import numpy as np
from sqlalchemy import text
from sklearn.preprocessing import MinMaxScaler
from db import get_db_engine

# --- 1. THE MODEL ARCHITECTURE ---
class RegimeLSTM(nn.Module):
    def __init__(self, input_size=2, hidden_size=50, num_layers=1, output_size=1):
        super(RegimeLSTM, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        # The LSTM Layer
        # batch_first=True means input shape is (batch, seq, features)
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        
        # The Output Layer
        self.fc = nn.Linear(hidden_size, output_size)
        
    def forward(self, x):
        # Initialize hidden state and cell state with zeros
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        
        # Forward propagate LSTM
        out, _ = self.lstm(x, (h0, c0))
        
        # Decode the hidden state of the last time step
        out = self.fc(out[:, -1, :])
        return out

# --- 2. DATA PREPARATION ---
def get_lstm_data(ticker="SPY"):
    engine = get_db_engine()
    
    # SQL Join: Combines Price Data (Returns) with Regime Labels
    query = text("""
        SELECT 
            p.date_key, 
            p.daily_return,
            r.regime_state
        FROM fact_prices p
        JOIN fact_regime_labels r 
            ON p.date_key = r.date_key 
            AND r.ticker = :ticker
        JOIN dim_asset a 
            ON p.asset_id = a.asset_id 
            AND a.ticker = :ticker
        ORDER BY p.date_key ASC
    """)
    
    df = pd.read_sql(query, engine, params={"ticker": ticker})
    return df.dropna()

def create_sequences(data, seq_length):
    """Creates sequences for LSTM (e.g., use past 10 days to predict next day)"""
    xs, ys = [], []
    for i in range(len(data) - seq_length):
        x = data[i:(i+seq_length)]
        y = data[i+seq_length, 0] # Predict the next 'daily_return' (column 0)
        xs.append(x)
        ys.append(y)
    return np.array(xs), np.array(ys)

# --- 3. TRAINING LOOP ---
def train_lstm(ticker="SPY"):
    print(f"Preparing Deep Learning Data for {ticker}...")
    
    # 1. Fetch Data
    df = get_lstm_data(ticker)
    if df.empty:
        print("No data found. Ensure ingest.py and hmm_model.py ran successfully.")
        return

    # 2. Preprocessing
    # We use Returns and Regime State as inputs
    data_values = df[['daily_return', 'regime_state']].values.astype(float)
    
    # Normalize data (LSTMs are sensitive to scale)
    scaler = MinMaxScaler(feature_range=(-1, 1))
    data_scaled = scaler.fit_transform(data_values)
    
    # Create Sequences (Lookback window of 30 days)
    SEQ_LENGTH = 30
    X, y = create_sequences(data_scaled, SEQ_LENGTH)
    
    # Convert to PyTorch Tensors
    X_train = torch.from_numpy(X).float()
    y_train = torch.from_numpy(y).float().view(-1, 1) # Reshape for compatibility
    
    # 3. Initialize Model
    model = RegimeLSTM(input_size=2) # 2 Inputs: Return + Regime
    criterion = nn.MSELoss()    # Mean Squared Error Loss
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    
    print("\nStarting Training...")
    
    # 4. Train
    epochs = 50
    for epoch in range(epochs):
        model.train()
        outputs = model(X_train)
        loss = criterion(outputs, y_train)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        if (epoch+1) % 10 == 0:
            print(f'Epoch [{epoch+1}/{epochs}], Loss: {loss.item():.6f}')
            
    print("\nTraining Complete.")
    
    # 5. Quick Test (Predict the very last data point)
    model.eval()
    test_input = X_train[-1].unsqueeze(0) # Get last sequence
    prediction_scaled = model(test_input).item()
    
    # We only care about unscaling the 'Return' (Column 0)
    # This is a bit of a hack to invert the transform for just one number
    dummy_array = np.zeros((1, 2))
    dummy_array[0, 0] = prediction_scaled
    prediction_real = scaler.inverse_transform(dummy_array)[0, 0]
    
    print(f"Model Prediction for Next Day Return: {prediction_real:.4%}")

if __name__ == "__main__":
    train_lstm()