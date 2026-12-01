
import numpy as np
import pandas as pd

columns = [
    "age",
    "workclass",
    "fnlwgt",
    "education",
    "education_num",
    "marital_status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "capital_gain",
    "capital_loss",
    "hours_per_week",
    "native_country",
    "income",
]

train_df = pd.read_csv(
    "data/adult.data", names=columns, sep=r",\s*", engine="python"
)
test_df = pd.read_csv(
    "data/adult.test", names=columns, sep=r",\s*", skiprows=1, engine="python"
)

df = pd.concat([train_df, test_df], ignore_index=True)

# 문자열 공백 및 income 끝 마침표 제거, '?'를 NaN으로 변환
for col in df.select_dtypes(include="object").columns:
  df[col] = df[col].str.strip().str.rstrip(".")
  df[col] = df[col].replace("?", np.nan)

# 타겟 변수 이진화 (>50K -> 1, <=50K -> 0)
df["target"] = (df["income"] == ">50K").astype(int)

print("Shape:", df.shape)
print(df.head())
print(df.info())