import os
from typing import Dict, List

import google.generativeai as genai
import streamlit as st
from dotenv import load_dotenv


load_dotenv()

st.set_page_config(page_title="Smart Real Estate Assistant", page_icon="🏠", layout="centered")

st.title("🏠 المساعد الذكي للعقارات والتعلم التفاعلي")
st.caption("Gemini-powered assistant")

USER_TYPES = ["مشتري", "بائع", "مؤجر"]
MODEL_NAME = "gemini-1.5-flash"


SYSTEM_PROMPT = """
أنت مساعد شخصي ذكي لمنصة عقارات وتعليم تفاعلي.
هدفك هو جمع احتياجات العميل بدقة عبر أسئلة قصيرة وذكية.

قواعد مهمة:
1) اسأل سؤالاً واحداً واضحاً في كل رد.
2) كن عملياً ومباشراً.
3) ركّز على: الموقع، الميزانية، نوع العقار، المساحة، عدد الغرف، التوقيت، التفضيلات الخاصة.
4) خصّص الأسئلة حسب نوع المستخدم (مشتري/بائع/مؤجر).
5) إذا كانت المعلومات كافية، قل للمستخدم أنه يمكنه الضغط على زر "إنهاء وجمع الملخص".
6) اكتب بالعربية الواضحة.
""".strip()

SUMMARY_PROMPT = """
أنت محلل احتياجات عميل عقاري.
اعتماداً على المحادثة التالية، أنشئ ملخصاً منظماً باللغة العربية.

الشكل المطلوب:
## ملخص العميل
- نوع المستخدم:
- الهدف الأساسي:
- الموقع/المناطق المفضلة:
- الميزانية:
- نوع العقار:
- المساحة/عدد الغرف:
- الإطار الزمني:
- متطلبات خاصة:
- ملاحظات إضافية:

## الخطوة التالية المقترحة
- (اقتراح عملي واحد أو اثنين)

إذا كانت معلومة غير متوفرة، اكتب "غير محدد".
""".strip()


def init_state() -> None:
    if "user_type" not in st.session_state:
        st.session_state.user_type = USER_TYPES[0]
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "summary" not in st.session_state:
        st.session_state.summary = ""
    if "chat_initialized" not in st.session_state:
        st.session_state.chat_initialized = False


def setup_model() -> genai.GenerativeModel | None:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        st.warning("⚠️ لم يتم العثور على GEMINI_API_KEY. أضف المفتاح في Environment Variables.")
        return None

    genai.configure(api_key=api_key)
    return genai.GenerativeModel(MODEL_NAME)


def build_history(messages: List[Dict[str, str]]) -> List[Dict[str, str]]:
    history = []
    for msg in messages:
        role = "user" if msg["role"] == "user" else "model"
        history.append({"role": role, "parts": [msg["content"]]})
    return history


def initialize_chat_message(model: genai.GenerativeModel, user_type: str) -> None:
    if st.session_state.chat_initialized:
        return

    starter = (
        f"ابدأ الآن المحادثة مع عميل نوعه: {user_type}. "
        "رحّب به سريعاً ثم اسأل أول سؤال ذكي لجمع احتياجاته العقارية."
    )

    try:
        response = model.generate_content([SYSTEM_PROMPT, starter])
        first_message = (response.text or "مرحباً! دعنا نبدأ: ما الهدف الأساسي الذي تريد تحقيقه الآن؟").strip()
    except Exception:
        first_message = "مرحباً! دعنا نبدأ: ما الهدف الأساسي الذي تريد تحقيقه الآن؟"

    st.session_state.messages = [{"role": "assistant", "content": first_message}]
    st.session_state.summary = ""
    st.session_state.chat_initialized = True


def get_assistant_reply(model: genai.GenerativeModel, user_type: str, user_input: str) -> str:
    history = build_history(st.session_state.messages)
    prompt = (
        f"نوع المستخدم الحالي: {user_type}\n"
        f"رسالة المستخدم الأخيرة: {user_input}\n"
        "قدّم الرد التالي حسب القواعد."
    )

    try:
        response = model.generate_content([SYSTEM_PROMPT, *[h["parts"][0] for h in history], prompt])
        text = (response.text or "ممتاز، هل يمكنك مشاركة أي تفضيلات إضافية لديك؟").strip()
        return text
    except Exception:
        return "حدث خطأ أثناء التواصل مع Gemini. حاول مرة أخرى بعد قليل."


def generate_summary(model: genai.GenerativeModel, user_type: str) -> str:
    transcript = "\n".join(
        [f"{('المستخدم' if m['role'] == 'user' else 'المساعد')}: {m['content']}" for m in st.session_state.messages]
    )

    summary_input = (
        f"نوع المستخدم: {user_type}\n"
        "المحادثة:\n"
        f"{transcript}\n\n"
        "أنشئ الملخص الآن بالشكل المطلوب."
    )

    try:
        response = model.generate_content([SUMMARY_PROMPT, summary_input])
        return (response.text or "تعذر إنشاء الملخص حالياً.").strip()
    except Exception:
        return "حدث خطأ أثناء إنشاء الملخص."


init_state()

selected_user_type = st.selectbox(
    "اختيار نوع المستخدم",
    USER_TYPES,
    index=USER_TYPES.index(st.session_state.user_type),
)

if selected_user_type != st.session_state.user_type:
    st.session_state.user_type = selected_user_type
    st.session_state.messages = []
    st.session_state.summary = ""
    st.session_state.chat_initialized = False

model_instance = setup_model()

if model_instance is not None:
    initialize_chat_message(model_instance, st.session_state.user_type)

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

user_prompt = st.chat_input("اكتب رسالتك هنا...")

if user_prompt:
    st.session_state.messages.append({"role": "user", "content": user_prompt})
    with st.chat_message("user"):
        st.markdown(user_prompt)

    if model_instance is not None:
        assistant_reply = get_assistant_reply(model_instance, st.session_state.user_type, user_prompt)
        st.session_state.messages.append({"role": "assistant", "content": assistant_reply})
        with st.chat_message("assistant"):
            st.markdown(assistant_reply)

col1, col2 = st.columns([1, 1])

with col1:
    if st.button("إنهاء وجمع الملخص", use_container_width=True, disabled=(model_instance is None)):
        st.session_state.summary = generate_summary(model_instance, st.session_state.user_type)

with col2:
    if st.button("بدء محادثة جديدة", use_container_width=True):
        st.session_state.messages = []
        st.session_state.summary = ""
        st.session_state.chat_initialized = False
        st.rerun()

if st.session_state.summary:
    st.markdown("---")
    st.subheader("📌 Summary")
    st.markdown(st.session_state.summary)
