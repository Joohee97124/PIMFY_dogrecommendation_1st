# scripts/dog_embedding.py

import os
import sys
import numpy as np
import torch

# 상위 디렉토리 경로 추가 (import 에러 방지용)
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from model.dog_tower import DogTower

def main():
    # 1. dog 벡터 로딩
    dog_vectors = np.load('/home/ec2-user/project/test/output/dog_total_vector.npy')  # 반드시 이 경로에 있어야 함
    dog_tensor = torch.tensor(dog_vectors, dtype=torch.float32)

    # 2. 모델 정의 및 로드
    model = DogTower(input_dim=dog_tensor.shape[1], output_dim=128)
    model.eval()

    # 3. 임베딩 생성
    with torch.no_grad():
        dog_embeddings = model(dog_tensor)

    # 4. 저장
    os.makedirs('output', exist_ok=True)
    torch.save(dog_embeddings, 'output/dog_embedding.pt')
    print("✅ Dog 임베딩 저장 완료: output/dog_embedding.pt")

if __name__ == "__main__":
    main()
