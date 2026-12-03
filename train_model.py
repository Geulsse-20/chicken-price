from pathlib import Path
import joblib
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

DATA_PATH = Path("data") / "chicken_data.csv"
MODEL_PATH = Path("model.joblib")

data = pd.read_csv(DATA_PATH)

FEATURE_COLUMNS = [
    "chicken_meat_index",
    "flour_index",
    "oil_index",
    "agri_index",
    "dining_cpi",
]

TARGET_COLUMN = "chicken_cpi"

print("데이터 행 수:", len(data))
print("결측값:")
print(data[FEATURE_COLUMNS + [TARGET_COLUMN]].isna().sum())

X = data[FEATURE_COLUMNS]
y = data[TARGET_COLUMN]

# 시계열이므로 마지막 12개월을 테스트 데이터로 사용
train_count = len(data) - 12
X_train = X.iloc[:train_count]
X_test = X.iloc[train_count:]
y_train = y.iloc[:train_count]
y_test = y.iloc[train_count:]

model = LinearRegression()
model.fit(X_train, y_train)

predictions = model.predict(X_test)
r2 = r2_score(y_test, predictions)
mae = mean_absolute_error(y_test, predictions)

print("R2:", round(r2, 4))
print("MAE:", round(mae, 4))
print("회귀 계수:")
for name, coefficient in zip(FEATURE_COLUMNS, model.coef_):
    print(f"  {name}: {round(coefficient, 4)}")
print("절편:", round(model.intercept_, 4))

joblib.dump(
    {
        "model": model,
        "feature_columns": FEATURE_COLUMNS,
    },
    MODEL_PATH,
)

print("모델 저장 위치:", MODEL_PATH.resolve())