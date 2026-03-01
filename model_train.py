import pandas as pd
from sklearn.ensemble import RandomForestRegressor
import joblib

# 1. Load data
df = pd.read_csv('archive-3_cleaned.csv')
df['Order Date'] = pd.to_datetime(df['Order Date'])

# 2. Aggregate to daily sales
daily_sales = df.groupby('Order Date')['Order Total'].sum().reset_index()

# 3. Feature Engineering
daily_sales['Year'] = daily_sales['Order Date'].dt.year
daily_sales['Month'] = daily_sales['Order Date'].dt.month
daily_sales['Day'] = daily_sales['Order Date'].dt.day
daily_sales['DayOfWeek'] = daily_sales['Order Date'].dt.dayofweek

# 4. Train Model
X = daily_sales[['Year', 'Month', 'Day', 'DayOfWeek']]
y = daily_sales['Order Total']

model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X, y)

# 5. Save model and data for the app
joblib.dump(model, 'sales_model.pkl')
daily_sales.to_csv('processed_sales.csv', index=False)
print("Model trained and saved!")
