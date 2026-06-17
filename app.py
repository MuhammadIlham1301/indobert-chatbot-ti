import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import json
import os
import time
from datetime import datetime

# ---------------------- KONFIGURASI HALAMAN ----------------------
st.set_page_config(
    page_title="SmartEdu - Chatbot TI",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------------- CUSTOM CSS (MODERN, RESPONSIF, DARK MODE SUPPORT) ----------------------
def load_css(dark_mode=False):
    bg = "#0f172a" if dark_mode else "#f4f8fe"
    bg_secondary = "#1e293b" if dark_mode else "#ffffff"
    text_color = "#e2e8f0" if dark_mode else "#0f172a"
    bubble_bot = "#1e293b" if dark_mode else "#ffffff"
    border_color = "#334155" if dark_mode else "#e2e8f0"
    
    return f"""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:opsz,wght@14..32,400;14..32,500;14..32,600;14..32,700&display=swap');
        html, body, .stApp {{ font-family: 'Inter', sans-serif; }}
        .stApp {{ background: {bg}; }}
        
        /* Sidebar */
        [data-testid="stSidebar"] {{
            background: linear-gradient(180deg, #0a0f1e 0%, #0f172a 100%);
            border-right: 1px solid rgba(255,255,255,0.08);
        }}
        [data-testid="stSidebar"] * {{ color: #e2e8f0 !important; }}
        [data-testid="stSidebar"] .streamlit-expanderHeader {{
            background-color: #1e293b;
            border-radius: 14px;
            font-weight: 600;
            border-left: 4px solid #3b82f6;
            margin: 4px 0;
        }}
        [data-testid="stSidebar"] .streamlit-expanderContent {{
            background-color: #0f172a;
            border-radius: 14px;
            padding: 0.75rem;
            font-size: 0.9rem;
        }}
        
        /* Chat bubbles */
        div[data-testid="stChatMessage"][data-testid*="user"] {{
            background: linear-gradient(135deg, #3b82f6, #1e40af);
            color: white;
            border-radius: 28px 28px 8px 28px;
            padding: 12px 20px;
            max-width: 75%;
            margin-left: auto;
            box-shadow: 0 4px 12px rgba(0,0,0,0.1);
            font-size: 0.95rem;
            animation: fadeIn 0.3s ease-in;
        }}
        div[data-testid="stChatMessage"][data-testid*="assistant"] {{
            background: {bubble_bot};
            color: {text_color};
            border-radius: 28px 28px 28px 8px;
            padding: 12px 20px;
            max-width: 80%;
            border: 1px solid {border_color};
            box-shadow: 0 2px 8px rgba(0,0,0,0.03);
            font-size: 0.95rem;
            animation: fadeIn 0.3s ease-in;
        }}
        
        /* Animasi fade-in */
        @keyframes fadeIn {{
            from {{ opacity: 0; transform: translateY(10px); }}
            to {{ opacity: 1; transform: translateY(0); }}
        }}
        
        /* Input chat */
        .stChatInput input {{
            border-radius: 40px;
            border: 1px solid #cbd5e1;
            padding: 12px 20px;
            background: white;
        }}
        
        /* Header */
        h1 {{
            font-size: 2.6rem;
            font-weight: 800;
            background: linear-gradient(110deg, #1e293b, #3b82f6);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin-bottom: 0.25rem;
        }}
        .subhead {{
            color: #475569;
            margin-bottom: 2rem;
            border-left: 4px solid #3b82f6;
            padding-left: 1rem;
            font-weight: 500;
        }}
        
        /* Tombol contoh pertanyaan */
        .example-card {{
            background: rgba(255,255,255,0.6);
            backdrop-filter: blur(4px);
            border-radius: 24px;
            padding: 0.6rem 1rem;
            margin: 0.4rem 0;
            border: 1px solid rgba(59,130,246,0.2);
            cursor: pointer;
            transition: all 0.2s;
            text-align: center;
        }}
        .example-card:hover {{
            background: white;
            border-color: #3b82f6;
            transform: translateY(-2px);
            box-shadow: 0 4px 12px rgba(59,130,246,0.15);
        }}
        
        /* Footer */
        .footer {{
            text-align: center;
            margin-top: 3rem;
            padding: 1rem;
            font-size: 0.8rem;
            color: #64748b;
            border-top: 1px solid {border_color};
        }}
        
        /* Responsif */
        @media (max-width: 768px) {{
            div[data-testid="stChatMessage"] {{ max-width: 90% !important; }}
            h1 {{ font-size: 1.8rem; }}
        }}
        
        /* Scrollbar kustom */
        ::-webkit-scrollbar {{ width: 6px; }}
        ::-webkit-scrollbar-track {{ background: transparent; }}
        ::-webkit-scrollbar-thumb {{ background: #3b82f6; border-radius: 10px; }}
    </style>
    """

# Inisialisasi dark mode
if "dark_mode" not in st.session_state:
    st.session_state.dark_mode = False

# ---------------------- LOAD MODEL (CACHE) ----------------------
@st.cache_resource
def load_model():
    model_path = "./indobert_chatbot_ti_final"
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(model_path)
    model.eval()
    with open(os.path.join(model_path, "label_mapping.json"), "r") as f:
        label_mapping = json.load(f)
    label_mapping = {int(k): v for k, v in label_mapping.items()}
    return tokenizer, model, label_mapping

tokenizer, model, label_mapping = load_model()

def predict_intent(question):
    inputs = tokenizer(question, return_tensors="pt", truncation=True, padding=True, max_length=64)
    with torch.no_grad():
        outputs = model(**inputs)
        pred_id = torch.argmax(outputs.logits, dim=1).item()
    return pred_id

# ---------------------- MATERI LENGKAP (SEMUA TOPIK + SUB-TOPIK) ----------------------
materi_dict = {
    "Algoritma": {
        "Pengertian": "Algoritma adalah urutan langkah-langkah logis dan sistematis untuk menyelesaikan masalah.",
        "Jenis-jenis": "Rekursif, iteratif, greedy, divide and conquer, dynamic programming.",
        "Sorting (Pengurutan)": "Bubble sort, selection sort, insertion sort, merge sort, quick sort.",
        "Searching (Pencarian)": "Linear search, binary search.",
        "Rekursif": "Fungsi yang memanggil dirinya sendiri. Contoh: faktorial, fibonacci.",
        "Kompleksitas Waktu": "Big O notation: O(1), O(log n), O(n), O(n log n), O(n²)."
    },
    "Struktur Data": {
        "Array": "Kumpulan elemen dengan tipe sama, indeks berurutan. Akses cepat O(1), ukuran tetap.",
        "Linked List": "Elemen (node) terhubung dengan pointer. Insert/delete cepat O(1), akses lambat O(n).",
        "Stack": "LIFO (Last In First Out). Operasi: push, pop, peek. Contoh: tumpukan piring.",
        "Queue": "FIFO (First In First Out). Operasi: enqueue, dequeue, front. Contoh: antrian.",
        "Tree": "Struktur hierarkis dengan node parent-child. Binary tree, BST, AVL, heap.",
        "Graph": "Simpul (vertex) dan sisi (edge). Bisa berarah/tidak. Algoritma: BFS, DFS, shortest path."
    },
    "Basis Data": {
        "Pengertian": "Kumpulan data terstruktur yang disimpan dan dikelola untuk akses efisien.",
        "DBMS": "Sistem manajemen basis data. Contoh: MySQL, PostgreSQL, Oracle, MongoDB.",
        "SQL": "Structured Query Language. Query: SELECT, INSERT, UPDATE, DELETE, JOIN.",
        "Normalisasi": "Proses mengorganisasi data agar tidak redundan. 1NF, 2NF, 3NF, BCNF.",
        "ACID": "Atomicity, Consistency, Isolation, Durability — properti transaksi.",
        "Indexing": "Mempercepat pencarian data dengan struktur seperti B-tree, hash."
    },
    "Jaringan Komputer": {
        "Pengertian": "Koneksi antar perangkat untuk berbagi sumber daya dan komunikasi.",
        "Jenis Jaringan": "LAN (Local Area Network), WAN (Wide Area Network), MAN, Internet.",
        "Topologi": "Star, bus, ring, mesh, tree — cara perangkat terhubung.",
        "Protokol": "TCP/IP, HTTP/HTTPS, FTP, DNS, DHCP, SMTP.",
        "OSI Layer": "7 lapisan: Physical, Data Link, Network, Transport, Session, Presentation, Application.",
        "Keamanan Jaringan": "Firewall, enkripsi (SSL/TLS), VPN, IDS/IPS."
    },
    "Kecerdasan Buatan": {
        "Pengertian": "Simulasi intelegensi manusia oleh mesin. AI = mesin yang 'berpikir'.",
        "Cabang AI": "Machine Learning, Deep Learning, NLP, Computer Vision, Robotics.",
        "Machine Learning": "Supervised (labeled data), Unsupervised (unlabeled), Reinforcement (reward-based).",
        "Deep Learning": "Neural network dengan banyak layer. CNN (gambar), RNN (sequence), Transformer (teks).",
        "NLP": "Natural Language Processing. Tokenisasi, POS tagging, sentiment analysis, chatbot, translation.",
        "Contoh Aplikasi": "Face recognition, self-driving car, ChatGPT, rekomendasi produk (Netflix, Shopee)."
    },
    "Keamanan Siber": {
        "Pengertian": "Praktik melindungi sistem, jaringan, data dari serangan digital.",
        "Ancaman Umum": "Malware (virus, worm, trojan), phishing, ransomware, DDoS, MITM.",
        "CIA Triad": "Confidentiality (kerahasiaan), Integrity (keutuhan), Availability (ketersediaan).",
        "Perlindungan": "Enkripsi, firewall, antivirus, two-factor authentication (2FA), backup.",
        "Etika & Testing": "Penetration testing (white hat), ethical hacking, vulnerability assessment.",
        "Kebijakan": "Security policy, incident response plan, disaster recovery."
    },
    "Rekayasa Perangkat Lunak": {
        "Pengertian": "Pendekatan sistematis untuk pengembangan perangkat lunak yang berkualitas.",
        "SDLC": "Software Development Life Cycle. Tahapan: requirements, design, implementation, testing, deployment, maintenance.",
        "Metodologi": "Waterfall (sekuensial), Agile (iteratif), Scrum, DevOps, Extreme Programming (XP).",
        "Testing": "Unit test, integration test, system test, acceptance test (UAT).",
        "Version Control": "Git, GitHub, GitLab — untuk kolaborasi dan manajemen kode.",
        "Software Quality": "ISO 25010: maintainability, reliability, usability, efficiency, security."
    },
    "Sistem Operasi": {
        "Pengertian": "Perangkat lunak yang mengelola hardware dan menyediakan layanan untuk aplikasi.",
        "Contoh OS": "Windows, Linux (Ubuntu, CentOS), macOS, Android, iOS.",
        "Manajemen Proses": "Proses vs thread, scheduling (FCFS, SJF, Round Robin, Priority).",
        "Manajemen Memori": "Paging, segmentation, virtual memory, swapping.",
        "File System": "Cara menyimpan file: FAT32, NTFS (Windows), ext4 (Linux).",
        "Keamanan OS": "User privilege, access control, authentication, firewall bawaan."
    }
}

# ---------------------- SIDEBAR ----------------------
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/graduation-cap.png", width=80)
    st.title("📚 SmartEdu")
    
    # Dark mode toggle
    dark_mode = st.toggle("🌙 Dark Mode", value=st.session_state.dark_mode)
    if dark_mode != st.session_state.dark_mode:
        st.session_state.dark_mode = dark_mode
        st.rerun()
    
    st.markdown("### **Materi Kuliah TI**")
    st.markdown("Klik pada topik untuk melihat materi detail:")
    
    for topic, subtopics in materi_dict.items():
        with st.expander(f"📘 {topic}", expanded=False):
            for sub, explanation in subtopics.items():
                st.markdown(f"**• {sub}**")
                st.caption(explanation)
                st.markdown("---")
    
    st.markdown("---")
    if st.button("🗑️ Reset Percakapan", use_container_width=True):
        st.session_state.messages = []
        st.session_state.prompt_trigger = None
        st.rerun()
    
    st.caption("Powered by IndoBERT fine-tuning | © 2026")

# Terapkan CSS (dengan dark mode)
st.markdown(load_css(st.session_state.dark_mode), unsafe_allow_html=True)

# ---------------------- MAIN CHAT UI ----------------------
st.title("🤖 SmartEdu Chatbot")
st.markdown('<div class="subhead">Tanyakan apa saja tentang mata kuliah <strong>Teknologi Informasi</strong></div>', unsafe_allow_html=True)

# Welcome message (hanya pertama kali)
if "messages" not in st.session_state:
    st.session_state.messages = []
    # Tambahkan welcome message dari bot
    welcome = "Halo! 👋 Saya **SmartEdu**, siap membantu menjawab pertanyaan seputar mata kuliah Teknologi Informasi. Coba tanyakan tentang **Algoritma, Struktur Data, Basis Data, Jaringan, AI, Keamanan, RPL, atau Sistem Operasi**!"
    st.session_state.messages.append({"role": "assistant", "content": welcome})

if "prompt_trigger" not in st.session_state:
    st.session_state.prompt_trigger = None

# Contoh pertanyaan interaktif
with st.container():
    st.markdown("**💡 Contoh pertanyaan yang bisa dicoba:**")
    cols = st.columns(3)
    examples = [
        "Apa itu array?", "Perbedaan stack dan queue", "Apa itu LAN?",
        "Jelaskan algoritma sorting", "Apa fungsi sistem operasi?", "Apa itu machine learning?"
    ]
    for i, ex in enumerate(examples):
        with cols[i % 3]:
            if st.button(ex, key=f"ex_{i}", use_container_width=True):
                st.session_state.prompt_trigger = ex
                st.rerun()

# Tampilkan semua pesan
for msg in st.session_state.messages:
    with st.chat_message(msg["role"], avatar="🧑‍💻" if msg["role"] == "user" else "🤖"):
        st.markdown(msg["content"])

# Proses trigger dari tombol contoh
if st.session_state.prompt_trigger:
    prompt = st.session_state.prompt_trigger
    st.session_state.prompt_trigger = None
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user", avatar="🧑‍💻"):
        st.markdown(prompt)
    with st.chat_message("assistant", avatar="🤖"):
        with st.spinner("🤔 Sedang berpikir..."):
            time.sleep(0.3)
            intent_id = predict_intent(prompt)
            intent_name = label_mapping[intent_id]["name"]
            answer = label_mapping[intent_id]["answer"]
            response = f"**{intent_name}**\n\n{answer}"
        st.markdown(response)
    st.session_state.messages.append({"role": "assistant", "content": response})
    st.rerun()

# Input chat biasa
if prompt := st.chat_input("Ketik pertanyaan Anda di sini..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user", avatar="🧑‍💻"):
        st.markdown(prompt)
    with st.chat_message("assistant", avatar="🤖"):
        with st.spinner("🤔 Sedang berpikir..."):
            time.sleep(0.3)
            intent_id = predict_intent(prompt)
            intent_name = label_mapping[intent_id]["name"]
            answer = label_mapping[intent_id]["answer"]
            response = f"**{intent_name}**\n\n{answer}"
        st.markdown(response)
    st.session_state.messages.append({"role": "assistant", "content": response})

# Footer
st.markdown('<div class="footer">SmartEdu — Chatbot Akademik berbasis IndoBERT fine-tuning | UAS Riset Teknologi Informasi</div>', unsafe_allow_html=True)

# JavaScript untuk scroll otomatis ke bawah
st.markdown("""
<script>
    const chatContainer = document.querySelector('.stChatMessage');
    if (chatContainer) {
        chatContainer.scrollIntoView({ behavior: 'smooth', block: 'end' });
    }
</script>
""", unsafe_allow_html=True)