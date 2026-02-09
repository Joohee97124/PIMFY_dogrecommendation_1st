# scripts/user_embedding.py

import numpy as np
import torch
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from model.user_tower import UserTower

def main():
    # 🔹 1. user 벡터 불러오기
    user_vectors = np.load('/root/project/test/output/user_vector.npy')
    user_tensor = torch.tensor(user_vectors, dtype=torch.float32)

    # 🔹 2. 모델 정의
    model = UserTower(input_dim=user_tensor.shape[1], output_dim=128)
    model.eval()  # 평가 모드

    # 🔹 3. 임베딩 생성
    with torch.no_grad():
        user_embeddings = model(user_tensor)

    # 🔹 4. 저장
    torch.save(user_embeddings, 'output/user_embedding.pt')
    print("✅ User 임베딩 저장 완료: output/user_embedding.pt")
    torch.save(model.state_dict(), 'output/user_model.pt')
    print("✅ User 모델가중치 저장 완료: output/user_model.pt")

if __name__ == "__main__":
    main()
