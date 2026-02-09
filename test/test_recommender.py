# scripts/test_recommend.py

import json
import torch
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from model.user_tower import UserTower
from utils.recommender import recommend_dogs

# 1. 샘플 user_input_dict
user_input = {
    'gender': 0,
    'age': 2,
    'house_type': 0,
    'away_time': 1,
    'has_pet_experience': 1,
    'personality_preference': 1,
    'walk_twice_daily': 1,
    'cleanliness': 2,
    'emotional_type': 1,
    'physical_strength': 3,
    'family_size': 2,
    'num_kids': 0,
    'has_young_kids': 0,
    'has_allergy': 0
}

# 2. UserTower 모델 로드 (input_dim은 실제 벡터 차원에 맞게 수정!)
user_model = UserTower(input_dim=14, output_dim=128)
user_model.load_state_dict(torch.load("/home/ec2-user/project/scripts/output/user_model.pt", weights_only=True))
user_model.eval()

# 3. dog metadata 로드
with open("/home/ec2-user/project/scripts/output/dog_metadata.json", "r", encoding="utf-8") as f:
    dog_metadata = json.load(f)

# 4. 추천 실행
results = recommend_dogs(
    user_input_dict=user_input,
    user_model=user_model,
    faiss_index_path="/root/project/scripts/output/faiss_dog.index",
    dog_metadata=dog_metadata,
    k=3,
    user_id="U123"
)

# 5. 결과 출력
print("\n✅ 추천 결과 (JSON 포맷):")
print(json.dumps(results, indent=2, ensure_ascii=False))
