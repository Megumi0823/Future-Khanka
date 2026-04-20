import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV

# ==========================================
# 1. Data Loading and Preprocessing
# ==========================================
file_path = ''  
df = pd.read_excel(file_path)

df.rename(columns={'Unnamed: 0': 'Date'}, inplace=True)
df['Date'] = pd.to_datetime(df['Date'])
df.set_index('Date', inplace=True)

# ==========================================
# 2. Feature Engineering
# ==========================================
print("Building feature engineering...")

# Hydrological cumulative features
df['Net_Flux'] = df['Precipitation'] + df['Runoff'] - df['Evaporation']
df['Net_Flux_Sum_3M'] = df['Net_Flux'].rolling(window=3).sum()
df['Net_Flux_Sum_6M'] = df['Net_Flux'].rolling(window=6).sum()
df['Net_Flux_Sum_12M'] = df['Net_Flux'].rolling(window=12).sum()

# utflow proxy & Historical water level
df['Lake_Level_Lag1'] = df['Lake Level'].shift(1)
df['Outflow_Potential'] = df['Lake_Level_Lag1'] ** 2 
df['Lake_Level_Lag2'] = df['Lake Level'].shift(2)
df['Lake_Level_Lag12'] = df['Lake Level'].shift(12)
df['Lake_Level_Roll3_Mean'] = df['Lake Level'].shift(1).rolling(window=3).mean()

# Meteorological lag
df['Precipitation_Lag1'] = df['Precipitation'].shift(1)
df['Runoff_Lag1'] = df['Runoff'].shift(1)

# Target variable 
df['Lake_Level_Delta'] = df['Lake Level'] - df['Lake Level'].shift(1)

df_model = df.dropna()

features = [
    'Lake_Level_Lag1', 'Lake_Level_Lag2', 'Lake_Level_Lag12', 'Lake_Level_Roll3_Mean',
    'Net_Flux', 'Net_Flux_Sum_3M', 'Net_Flux_Sum_6M', 'Net_Flux_Sum_12M',
    'Outflow_Potential',
    'Precipitation', 'Precipitation_Lag1', 'Runoff', 'Runoff_Lag1',
    'Evaporation', 'Temperature', 'Wind_Speed', 'Radiation'
]
target = 'Lake_Level_Delta'

X = df_model[features]
y = df_model[target]

# ==========================================
# 3. Train/Test Split
# ==========================================
split_idx = int(len(X) * 0.8)
X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

# ==========================================
# 4. Model Training
# ==========================================
print("Searching for optimal parameters...")
param_grid = {
    'n_estimators': [500, 1000, 2000],
    'max_depth': [3, 5, 7], 
    'learning_rate': [0.01, 0.05],
    'subsample': [0.7, 0.8],
    'colsample_bytree': [0.7, 0.8],
    'min_child_weight': [1, 3]
}

xgb_reg = xgb.XGBRegressor(objective='reg:squarederror', random_state=42, n_jobs=-1)
tscv = TimeSeriesSplit(n_splits=3)

grid_search = GridSearchCV(
    estimator=xgb_reg, 
    param_grid=param_grid, 
    cv=tscv, 
    scoring='neg_root_mean_squared_error',
    verbose=1
)

grid_search.fit(X_train, y_train)
best_params = grid_search.best_params_
print(f"✅ Best parameters: {best_params}")

best_model = xgb.XGBRegressor(
    **best_params, 
    objective='reg:squarederror', 
    random_state=42,
    early_stopping_rounds=50 
)
best_model.fit(
    X_train, y_train,
    eval_set=[(X_test, y_test)],
    verbose=False
)

# ==========================================
# 5. Prediction and Reconstruction
# ==========================================
y_pred_delta_all = best_model.predict(X)
y_pred_level_all = X['Lake_Level_Lag1'] + y_pred_delta_all
y_actual_all = df.loc[X.index, 'Lake Level']
y_pred_test = y_pred_level_all.iloc[split_idx:]
y_test_level = y_actual_all.iloc[split_idx:]
final_r2 = r2_score(y_test_level, y_pred_test)
final_rmse = np.sqrt(mean_squared_error(y_test_level, y_pred_test))

print("="*40)
print(f"Final Performance (Test Set): R2={final_r2:.4f}, RMSE={final_rmse:.4f}")
print("="*40)