import json
import pandas as pd
from pathlib import Path

FILES = [
    "account.json",
    "billing.json",
    "delivery.json",
    "tech.json",
    "other.json",
]

REQUIRED_FIELDS = {"text", "category", "priority"}

def load_json_file(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise ValueError(f"{path.name}: файл должен содержать JSON-массив")

    cleaned = []
    for i, item in enumerate(data, start=1):
        if not isinstance(item, dict):
            print(f"[WARN] {path.name}, запись #{i}: пропущена, потому что это не объект")
            continue

        missing = REQUIRED_FIELDS - set(item.keys())
        if missing:
            print(f"[WARN] {path.name}, запись #{i}: пропущена, не хватает полей {missing}")
            continue

        text = str(item["text"]).strip()
        category = str(item["category"]).strip().lower()
        priority = str(item["priority"]).strip().lower()

        if not text:
            print(f"[WARN] {path.name}, запись #{i}: пустой text, пропущена")
            continue

        if priority not in {"high", "medium", "low"}:
            print(f"[WARN] {path.name}, запись #{i}: неверный priority='{priority}', пропущена")
            continue

        cleaned.append({
            "text": text,
            "category": category,
            "priority": priority
        })

    return cleaned


def main():
    all_rows = []

    for file_name in FILES:
        path = Path(file_name)
        if not path.exists():
            print(f"[WARN] Файл не найден: {file_name}")
            continue

        rows = load_json_file(path)
        print(f"[OK] {file_name}: загружено {len(rows)} корректных записей")
        all_rows.extend(rows)

    if not all_rows:
        print("[ERROR] Нет данных для сохранения в CSV")
        return

    df = pd.DataFrame(all_rows)

    before = len(df)
    df = df.drop_duplicates(subset=["text", "category", "priority"]).reset_index(drop=True)
    removed = before - len(df)

    df.to_csv("training_data.csv", index=False, encoding="utf-8-sig")

    print("\nГотово: training_data.csv создан")
    print(f"Всего записей: {len(df)}")
    print(f"Удалено дублей: {removed}")

    print("\nРаспределение по категориям:")
    print(df["category"].value_counts())

    print("\nРаспределение по приоритетам:")
    print(df["priority"].value_counts())


if __name__ == "__main__":
    main()