# main.py
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from utils.recommender import recommend_dogs
import torch, json
from model.user_tower import UserTower

# 1. FastAPI 인스턴스 생성
app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # 나중에 실제 도메인으로 제한 가능
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 2. 모델 및 메타데이터 로드 (서버 시작 시 1회만)
user_model = UserTower(input_dim=14, output_dim=128)
user_model.load_state_dict(torch.load("scripts/output/user_model.pt", weights_only=True))
user_model.eval()

with open("scripts/output/dog_metadata.json", "r", encoding="utf-8") as f:
    dog_metadata = json.load(f)

# 3. 유저 입력을 받을 Pydantic 모델 정의
class UserInput(BaseModel):
    has_pet_already: int
    has_young_kids: int
    away_time: int
    personality_preference: int
    cleanliness: int
    has_pet_experience: int
    training_intent: int
    preference_type: int
    emotional_type: int
    k: int = 3
    user_id: str = "U123"

# 4. 추천 API 만들기
@app.post("/recommend")
def recommend(user_input: UserInput):
    input_dict = user_input.dict()
    k = input_dict.pop("k")
    user_id = input_dict.pop("user_id")
    
    result = recommend_dogs(
        user_input_dict=input_dict,
        user_model=user_model,
        faiss_index_path="scripts/output/faiss_dog.index",
        dog_metadata=dog_metadata,
        k=k,
        user_id=user_id
    )
    return result
