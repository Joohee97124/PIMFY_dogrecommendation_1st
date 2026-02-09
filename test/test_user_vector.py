import sys
import os
import pandas as pd
import numpy as np
import torch
import clip
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from utils.user_processing import generate_user_vectors

user_vec = generate_user_vectors()
print("🙌 불러온 사용자 벡터 shape:", user_vec.shape)
