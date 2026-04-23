import joblib
from pathlib import Path

for file_name in ["model_category.pkl", "model_priority.pkl"]:
    print(f"Проверяю: {file_name}")
    print("Существует:", Path(file_name).exists())
    model = joblib.load(file_name)
    print("Загружено успешно:", type(model))
    print("-" * 40)