from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="치킨 가격 지수 살펴보기", page_icon="🍗")

st.title("🍗 치킨 가격 지수 살펴보기")
st.caption("2020년 기준 물가지수 자료의 탐색용 화면입니다.")

data_path = Path(__file__).parent / "data" / "chicken_data.csv"

if not data_path.exists():
    st.error(f"데이터 파일을 찾을 수 없습니다: {data_path}")
    st.info("CSV 파일을 data/chicken_data.csv 위치에 넣어 주세요.")
    st.stop()

try:
    df = pd.read_csv(data_path)
except Exception as error:
    st.error(f"CSV 파일을 읽지 못했습니다: {error}")
    st.stop()

required_columns = [
    "ym",
    "chicken_cpi",
    "chicken_meat_index",
    "flour_index",
    "oil_index",
    "agri_index",
    "min_wage",
    "dining_cpi",
]

missing_columns = [column for column in required_columns if column not in df.columns]
if missing_columns:
    st.error(f"CSV에 필요한 열이 없습니다: {', '.join(missing_columns)}")
    st.write("현재 CSV 열:", df.columns.tolist())
    st.stop()

df["date"] = pd.to_datetime(df["ym"], format="%Y-%m", errors="coerce")

numeric_columns = [column for column in required_columns if column != "ym"]
for column in numeric_columns:
    df[column] = pd.to_numeric(df[column], errors="coerce")

df = df.dropna(subset=["date"]).sort_values("date")

st.subheader("데이터 확인")
st.write(f"자료 기간: {df['ym'].min()} ~ {df['ym'].max()}")
st.write(f"행 수: {len(df)}")
st.dataframe(df, use_container_width=True)

index_columns = [
    "chicken_cpi",
    "chicken_meat_index",
    "flour_index",
    "oil_index",
    "agri_index",
    "dining_cpi",
]

st.subheader("물가지수 추이")
chart_data = df.set_index("date")[index_columns]
st.line_chart(chart_data)

st.subheader("데이터 점검")
st.write("결측값 수:")
st.dataframe(df[required_columns].isna().sum().rename("결측값 수"))

duplicate_count = df["date"].duplicated().sum()
st.write(f"중복 월 수: {duplicate_count}")

expected_months = pd.date_range(df["date"].min(), df["date"].max(), freq="MS")
actual_months = df["date"].dt.to_period("M")
missing_months = expected_months.to_period("M").difference(actual_months)

st.write(
    "누락된 월:",
    ", ".join(map(str, missing_months)) if len(missing_months) else "없음",
)

st.subheader("치킨 물가지수 예측")

model_path = Path(__file__).parent / "model.joblib"

if not model_path.exists():
    st.warning(f"모델 파일을 찾을 수 없습니다: {model_path}")
else:
    try:
        saved = joblib.load(model_path)
        model = saved["model"]
        feature_columns = saved["feature_columns"]

        if df.empty:
            st.warning("예측에 사용할 데이터가 없습니다.")
        else:
            latest = df.iloc[-1]
            labels = {
                "chicken_meat_index": "닭고기 지수",
                "flour_index": "밀가루 지수",
                "oil_index": "식용유 지수",
                "agri_index": "농축수산물 지수",
                "dining_cpi": "외식 지수",
            }

            values = {}
            for column in feature_columns:
                values[column] = st.number_input(
                    labels.get(column, column),
                    value=float(latest[column]),
                    key=f"input_{column}",
                )

            if st.button("치킨 지수 예측"):
                input_df = pd.DataFrame(
                    [[values[column] for column in feature_columns]],
                    columns=feature_columns,
                )
                prediction = model.predict(input_df)[0]
                st.metric("예측 치킨 물가지수", f"{prediction:.2f}")

    except Exception as error:
        st.error(f"모델을 불러오거나 예측하지 못했습니다: {error}")