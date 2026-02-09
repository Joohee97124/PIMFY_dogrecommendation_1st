# scripts/build_faiss_index.py

import os
import sys
import torch
import faiss
import numpy as np

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

def main():
    # 1. 강아지 임베딩 로딩
    dog_emb = torch.load('output/dog_embedding.pt').numpy()
    faiss.normalize_L2(dog_emb)

    # 2. CPU 인덱스 생성 (내적 기반)
    dim = dog_emb.shape[1]
    cpu_index = faiss.IndexFlatIP(dim)

    # ✅ 3. GPU 인덱스로 변환
    #res = faiss.StandardGpuResources()
    #gpu_index = faiss.index_cpu_to_gpu(res, 0, cpu_index)

    # 4. 벡터 등록
    #gpu_index.add(dog_emb)
    cpu_index.add(dog_emb)

    # ❗ 5. 저장은 GPU 인덱스가 아니라 CPU 인덱스로만 가능
    #cpu_index_from_gpu = faiss.index_gpu_to_cpu(gpu_index)
    os.makedirs('output', exist_ok=True)
    #faiss.write_index(cpu_index_from_gpu, 'output/faiss_dog.index')
    faiss.write_index(cpu_index, 'output/faiss_dog.index')

    print("✅ FAISS GPU 인덱스 구축 및 저장 완료")

if __name__ == "__main__":
    main()
