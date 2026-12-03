from pathlib import Path

import pandas as pd

data_dir = Path(__file__).parent / "data"

source_path = data_dir / "품목별_소비자물가지수_품목성질별_2020100__20261203022731.csv"
processed_path = data_dir / "chicken_data.csv"

source = pd.read_csv(source_path, encoding="cp949")
processed = pd.read_csv(processed_path)

mapping = {
    "chicken_cpi": "치킨",
    "chicken_meat_index": "닭고기",
    "flour_index": "밀가루",
    "oil_index": "식용유",
    "agri_index": "농축수산물",
    "dining_cpi": "외식",
}

source_months = (
    source["시점"].astype(str).str.strip().str.replace(".", "-", regex=False)
)
processed_months = processed["ym"].astype(str).str.strip()

print("원본 행 수:", len(source))
print("전처리 행 수:", len(processed))
print("월 순서와 값 일치:", source_months.equals(processed_months))
print("원본 지역:", source["시도별"].unique().tolist())
print("전처리 파일의 중복 월 수:", processed_months.duplicated().sum())

expected = pd.period_range(source_months.min(), source_months.max(), freq="M")
actual = pd.PeriodIndex(processed_months, freq="M")
print("누락된 월:", list(expected.difference(actual)))

print("원본과 전처리 데이터의 열별 최대 차이:")
for processed_column, source_column in mapping.items():
    original = pd.to_numeric(source[source_column], errors="coerce")
    converted = pd.to_numeric(processed[processed_column], errors="coerce")
    max_difference = (original - converted).abs().max()
    print(f"  {processed_column} ↔ {source_column}: {max_difference}")

print("검증 스크립트 실행 완료")