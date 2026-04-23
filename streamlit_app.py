import streamlit as st
import requests

API_URL = "http://127.0.0.1:8000/predict"

st.set_page_config(page_title="Классификатор обращений", page_icon="📩")

st.title("📩 Классификатор обращений")
st.write("Введите текст обращения, и модель определит категорию и приоритет.")

text = st.text_area("Текст обращения", height=180, placeholder="Например: У меня дважды списались деньги")

if st.button("Классифицировать"):
    user_text = text.strip()

    if not user_text:
        st.warning("Введите текст обращения.")
    else:
        try:
            response = requests.post(API_URL, json={"text": user_text}, timeout=10)

            if response.status_code == 200:
                data = response.json()
                st.success("Классификация выполнена")
                st.write(f"**Категория:** {data['category']}")
                st.write(f"**Приоритет:** {data['priority']}")
            else:
                st.error(f"Ошибка API: {response.status_code}")
                st.json(response.json())

        except requests.exceptions.ConnectionError:
            st.error("Не удалось подключиться к API. Убедитесь, что FastAPI запущен.")
        except Exception as e:
            st.error(f"Непредвиденная ошибка: {e}")