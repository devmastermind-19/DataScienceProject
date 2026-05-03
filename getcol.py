import pandas as pd


import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
file_path = os.path.join(BASE_DIR, "data", "electricity.txt")

df = pd.read_csv(file_path)


print(df.shape)
print(df.head())