import pandas as pd

df = pd.read_csv("/root/project/data/dog.csv")

# 컬럼에 어떤 값이 들어있는지 확인
print("📌 고유값 목록:")
print(df["s_pic01"].unique())
