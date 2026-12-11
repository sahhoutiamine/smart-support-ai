import json
import time
import uuid
from pathlib import Path
from threading import Thread, Lock

import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, TextIteratorStreamer

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / 'models' / 'final'
HISTORY = Path(__file__).resolve().parent / 'chat_history.json'
SYSTEM = 'You are a helpful e-commerce customer support assistant. Give clear, professional answers. Do not invent order details, refund approvals or delivery dates.'

st.set_page_config(page_title='Support AI', page_icon=':material/headset_mic:', layout='wide')

st.markdown('''<style>
@import url('');
.stApp {background: #0c1220; color: #e2e8f0;}
[data-testid="stHeader"] {background: #0c1220;}
[data-testid="stSidebar"] {background: #111a2a; border-right: 1px solid #263349;}
[data-testid="stSidebar"] * {color: #e2e8f0;}
.block-container {max-width: 960px; padding-top: 2.2rem; padding-bottom: 5rem;}
.stApp h1,.stApp h2,.stApp h3 {color:#f8fafc; letter-spacing:-.035em;}
.stApp p {color:#cbd5e1;}
[data-testid="stCaptionContainer"] p {color:#94a3b8;}
.stButton button {background:#141e30; color:#e2e8f0; border:1px solid #334155; border-radius:12px; min-height:44px; transition:background .18s,border-color .18s;}
.stButton button:hover {background:#202b46; border-color:#818cf8; color:#fff;}
.stButton button[kind="primary"] {background:#6366f1; color:white; border:1px solid #818cf8;}
[data-testid="stChatMessage"] {background:#141e30; border:1px solid #263349; border-radius:16px; padding:16px; margin-bottom:12px;}
[data-testid="stChatInput"] {background:#141e30; border:1px solid #334155; border-radius:16px;}
[data-testid="stChatInput"] textarea {color:#f8fafc;}
[data-testid="stBottomBlockContainer"] {background:#0c1220;}
[data-testid="stVerticalBlockBorderWrapper"] {border-color:#263349;}
.hero {text-align:center; padding:38px 10px 24px;}
.hero h1 {font-size:clamp(26px,4vw,42px); margin:14px 0 8px;}
.hero p {color:#94a3b8; font-size:15px; margin:0;}
.hero-icon {display:inline-flex; align-items:center; justify-content:center; width:64px; height:64px; border-radius:20px; background:#20254c; color:#a5b4fc;}
.brand {font-weight:700; font-size:22px; letter-spacing:-.04em; color:#f8fafc;}
.status {font-size:12px; color:#a7f3d0; background:#123128; border:1px solid #245343; border-radius:20px; padding:5px 12px; display:inline-block;}
</style>'''.replace("@import url('');", ''), unsafe_allow_html=True)

@st.cache_resource
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, torch_dtype=torch.float32, local_files_only=True)
    model.eval()
    return tokenizer, model, Lock()


def read_history():
    if HISTORY.exists():
        try:
            return json.loads(HISTORY.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            st.warning('Could not read saved conversations. Existing history will not be overwritten.')
            st.stop()
    return {}


def save_history():
    temp = HISTORY.with_suffix('.tmp')
    temp.write_text(json.dumps(st.session_state.chats, ensure_ascii=False, indent=2), encoding='utf-8')
    temp.replace(HISTORY)


def new_chat():
    chat_id = uuid.uuid4().hex
    st.session_state.chats[chat_id] = {'title': 'New conversation', 'messages': []}
    st.session_state.active = chat_id


if 'chats' not in st.session_state:
    st.session_state.chats = read_history()
    if st.session_state.chats:
        st.session_state.active = next(reversed(st.session_state.chats))
    else:
        new_chat()

with st.sidebar:
    st.markdown('<div class="brand">Support AI</div>', unsafe_allow_html=True)
    st.caption('CUSTOMER SUPPORT WORKSPACE')
    if st.button('New conversation', icon=':material/add:', type='primary', use_container_width=True):
        new_chat()
        st.rerun()
    st.divider()
    st.caption('CONVERSATIONS')
    for chat_id, chat in reversed(list(st.session_state.chats.items())):
        if st.button(chat['title'], key=chat_id, icon=':material/chat_bubble_outline:', use_container_width=True, type='primary' if chat_id == st.session_state.active else 'secondary'):
            st.session_state.active = chat_id
            st.rerun()
    st.divider()
    if st.button('Delete current chat', icon=':material/delete_outline:', use_container_width=True):
        del st.session_state.chats[st.session_state.active]
        if st.session_state.chats:
            st.session_state.active = next(reversed(st.session_state.chats))
        else:
            new_chat()
        save_history()
        st.rerun()
    st.divider()
    st.caption('MODEL INFORMATION')
    st.markdown('**Qwen 2.5 · 1.5B**')
    st.caption('LoRA fine-tuned · 10 epochs\n\nCPU · Local inference')
    max_tokens = st.slider('Maximum response tokens', 64, 256, 160, step=32)

header, status = st.columns([3,1])
with header:
    st.markdown('### Customer support')
    st.caption('Orders, payments, deliveries and account assistance')
with status:
    st.markdown('<span class="status">Local inference</span>', unsafe_allow_html=True)

try:
    with st.spinner('Loading your fine-tuned model...'):
        tokenizer, model, generation_lock = load_model()
except Exception as exc:
    st.error(f'Model could not be loaded: {exc}')
    st.stop()

chat = st.session_state.chats[st.session_state.active]
messages = chat['messages']
selected = None
if not messages:
    st.markdown('''<div class="hero"><div class="hero-icon"><svg width="34" height="34" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><path d="M3 14v-3a9 9 0 0 1 18 0v3M3 13h2a2 2 0 0 1 2 2v3H5a2 2 0 0 1-2-2zM21 13h-2a2 2 0 0 0-2 2v3h2a2 2 0 0 0 2-2zM17 18c0 3-2 3-5 3"/></svg></div><h1>How can we help you today?</h1><p>Choose a topic below or start a conversation.</p></div>''', unsafe_allow_html=True)
    suggestions = [
        ('Track an order', ':material/local_shipping:', 'How can I track my order?'),
        ('Request a refund', ':material/assignment_return:', 'How can I request a refund?'),
        ('Payment issues', ':material/credit_card:', 'My payment was declined. What should I do?'),
        ('Manage account', ':material/person_outline:', 'How can I reset my password?'),
    ]
    cols = st.columns(2)
    for i, (label, icon, question) in enumerate(suggestions):
        with cols[i % 2]:
            if st.button(label, icon=icon, use_container_width=True):
                selected = question

for message in messages:
    avatar = ':material/person:' if message['role'] == 'user' else ':material/headset_mic:'
    with st.chat_message(message['role'], avatar=avatar):
        st.markdown(message['content'])
        if 'seconds' in message:
            st.caption(f"Generated in {message['seconds']:.1f} seconds · Local model")

prompt = st.chat_input('Describe your issue...') or selected
if prompt:
    if not messages:
        chat['title'] = prompt[:38] + ('…' if len(prompt) > 38 else '')
    messages.append({'role': 'user', 'content': prompt})
    save_history()
    with st.chat_message('user', avatar=':material/person:'):
        st.markdown(prompt)
    # Keep recent turns and bound the context on CPU.
    recent = messages[-7:]
    while recent and recent[0]['role'] != 'user':
        recent = recent[1:]
    text = tokenizer.apply_chat_template([{'role':'system','content':SYSTEM}] + [{'role':m['role'],'content':m['content']} for m in recent], tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors='pt', add_special_tokens=False)
    if inputs['input_ids'].shape[1] > 2048:
        st.warning('This conversation is too long for the local context. Start a new conversation or shorten your message.')
        st.stop()
    streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True, timeout=120)
    errors = []
    def generate():
        try:
            with torch.inference_mode():
                model.generate(**inputs, streamer=streamer, max_new_tokens=max_tokens, do_sample=False, pad_token_id=tokenizer.eos_token_id)
        except Exception as exc:
            errors.append(exc)
            streamer.end()
    with st.chat_message('assistant', avatar=':material/headset_mic:'):
        start = time.perf_counter()
        with generation_lock:
            worker = Thread(target=generate, daemon=True)
            worker.start()
            try:
                response = st.write_stream(streamer)
            except Exception as exc:
                errors.append(exc)
                response = ''
            finally:
                worker.join()
        seconds = time.perf_counter() - start
        if errors:
            st.error(f'Generation failed: {errors[0]}')
        elif response:
            messages.append({'role':'assistant','content':response,'seconds':seconds})
            save_history()
            st.caption(f'Generated in {seconds:.1f} seconds · Local model')
            st.rerun()
