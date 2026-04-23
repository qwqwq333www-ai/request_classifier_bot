import pandas as pd

def main():
    df = pd.read_csv("training_data.csv", encoding="utf-8-sig")

    print("Первые 5 строк:")
    print(df.head(), "\n")

    print("Размер датасета:")
    print(df.shape, "\n")

    print("Колонки:")
    print(df.columns.tolist(), "\n")

    print("Пропуски:")
    print(df.isna().sum(), "\n")

    print("Распределение по категориям:")
    print(df["category"].value_counts(), "\n")

    print("Распределение по приоритетам:")
    print(df["priority"].value_counts(), "\n")

    print("Полные дубли:")
    print(df.duplicated().sum(), "\n")

    print("Дубли по text-category-priority:")
    print(df.duplicated(subset=["text", "category", "priority"]).sum(), "\n")

    print("Уникальные категории:")
    print(sorted(df["category"].dropna().unique()), "\n")

    print("Уникальные приоритеты:")
    print(sorted(df["priority"].dropna().unique()), "\n")

if __name__ == "__main__":
    main()

import pandas as pd

def main():
    df = pd.read_csv("training_data.csv", encoding="utf-8-sig")

    df["text_len_chars"] = df["text"].astype(str).apply(len)
    df["text_len_words"] = df["text"].astype(str).apply(lambda x: len(x.split()))

    print("=== Общая информация ===")
    print(f"Количество строк: {len(df)}")
    print(f"Средняя длина текста (символы): {df['text_len_chars'].mean():.2f}")
    print(f"Средняя длина текста (слова): {df['text_len_words'].mean():.2f}")
    print()

    print("=== Категории ===")
    print(df["category"].value_counts())
    print()

    print("=== Приоритеты ===")
    print(df["priority"].value_counts())
    print()

    print("=== Длина текстов по категориям ===")
    print(df.groupby("category")[["text_len_chars", "text_len_words"]].mean().round(2))
    print()

    print("=== Самые короткие тексты ===")
    print(df.nsmallest(10, "text_len_words")[["text", "category", "priority", "text_len_words"]])
    print()

    print("=== Самые длинные тексты ===")
    print(df.nlargest(10, "text_len_words")[["text", "category", "priority", "text_len_words"]])

if __name__ == "__main__":
    main()