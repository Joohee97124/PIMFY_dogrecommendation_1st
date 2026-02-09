import os
import pandas as pd
import numpy as np
import torch
from sklearn.preprocessing import MinMaxScaler

# 1. 사용할 컬럼 정의
columns = [
    'gender', 'age', 'house_type', 'away_time', 'has_pet_experience', 'personality_preference',
    'walk_twice_daily', 'cleanliness', 'emotional_type',
    'physical_strength', 'family_size', 'num_kids',
    'has_young_kids', 'has_allergy'
]

# 2. 허용 범위 정의
valid_ranges = {
    'gender': [0, 1],
    'age': [0, 1, 2, 3, 4],
    'house_type': [0, 1, 2, 3],
    'away_time': [0, 1, 2],
    'has_pet_experience': [0, 1],
    'personality_preference': [0, 1],
    'walk_twice_daily': [0, 1],
    'cleanliness': [0, 1, 2],
    'emotional_type': [0, 1],
    'physical_strength': [0, 1, 2],
    'family_size': list(range(1, 6)),
    'num_kids': list(range(0, 4)),
    'has_young_kids': [0, 1],
    'has_allergy': [0, 1]
}

# 3. 정규화할 컬럼
scale_cols = ['family_size', 'num_kids']
scaler = MinMaxScaler()

# 4. 개별 사용자 행 → 벡터로 변환
def encode_user_row(row):
    return np.array([row[col] for col in columns], dtype=np.float32)

# 5. 전체 사용자 벡터 생성 함수
def generate_user_vectors(csv_path="/home/ex2-user/project/data/users_sample.csv", save_path="output/user_vector.npy"):
    # 데이터 불러오기
    df = pd.read_csv(csv_path)

    # 결측치 처리
    df[columns] = df[columns].fillna(-1)

    # 예외값 경고
    for col in columns:
        invalid_values = df[~df[col].isin(valid_ranges[col])]
        if not invalid_values.empty:
            print(f"[경고] '{col}'에 잘못된 값이 있습니다:")
            print(invalid_values[[col]])

    # 정규화
    df[scale_cols] = scaler.fit_transform(df[scale_cols])

    # 벡터화
    user_vectors = np.stack([encode_user_row(row) for _, row in df.iterrows()])
    user_tensor = torch.tensor(user_vectors)

    # 출력
    print("✅ User vector shape:", user_tensor.shape)
    print("📌 첫 번째 사용자 벡터:", user_tensor[0])

    # 저장
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    np.save(save_path, user_vectors.astype(np.float32))
    print(f"💾 저장 완료: {save_path}")

    return user_vectors

def encode_user_features(user_input_dict):
    # 값 채우기 + 범위 검증
    filled = {}
    for col in columns:
        v = user_input_dict.get(col, -1)
        if v not in valid_ranges[col]:
            # 허용 범위 밖이면 -1 (미입력) 처리
            v = -1
        filled[col] = v
    vec = np.array([filled[c] for c in columns], dtype=np.float32)
    return vec
