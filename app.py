import streamlit as st
import pandas as pd
import cv2
import io
import os
import sys
import altair as alt
import numpy as np

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), 'src')))

from src.processing import apply_clahe, apply_nlm, apply_nlm_clahe
from src.metrics import calculate_metrics

st.set_page_config(
    page_title="Image Enhancement",
    page_icon="logo.png",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Theme state ──────────────────────────────────────────────────────────────
if 'light_mode' not in st.session_state:
    st.session_state['light_mode'] = False

THEME_DARK = {
    "scheme":       "dark",
    "bg":           "#000000",
    "sidebar_bg":   "#0f1011",
    "surface":      "#16181A",
    "surface_hover":"#22252A",
    "text":         "#ffffff",
    "subtext":      "#9A9D8E",
    "border":       "#3A3B31",
    "primary":      "#008cff",
    "primary_text": "#ffffff",
    "axis_domain":  "#3A3B31",
    "axis_label":   "#9A9D8E",
    "axis_title":   "#9A9D8E",
    "chart_title":  "#F2EFE6",
}

THEME_LIGHT = {
    "scheme":       "light",
    "bg":           "#F5F7FA",
    "sidebar_bg":   "#EAEFF5",
    "surface":      "#FFFFFF",
    "surface_hover":"#E2E8F0",
    "text":         "#1A1A2E",
    "subtext":      "#555770",
    "border":       "#CBD5E1",
    "primary":      "#0066CC",
    "primary_text": "#ffffff",
    "axis_domain":  "#B0B5C0",
    "axis_label":   "#555770",
    "axis_title":   "#555770",
    "chart_title":  "#1A1A2E",
}

T = THEME_LIGHT if st.session_state['light_mode'] else THEME_DARK

def _inject_theme(t: dict):
    """Inject CSS variables and component overrides for the current theme."""
    st.markdown(f"""
<style>
:root {{
    color-scheme: {t['scheme']};
}}

/* ── App & Header background ── */
[data-testid="stApp"],
[data-testid="stAppViewContainer"] {{
    background-color: {t['bg']} !important;
    color: {t['text']} !important;
}}
[data-testid="stHeader"] {{
    background-color: {t['bg']} !important;
    color: {t['text']} !important;
}}
[data-testid="stHeader"] button,
[data-testid="stHeader"] span,
[data-testid="stHeader"] svg {{
    color: {t['text']} !important;
    fill: {t['text']} !important;
}}

/* ── Sidebar ── */
[data-testid="stSidebar"],
[data-testid="stSidebar"] > div:first-child {{
    background-color: {t['sidebar_bg']} !important;
    color: {t['text']} !important;
}}
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3,
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] .stCaption {{
    color: {t['text']} !important;
}}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {{
    color: {t['subtext']} !important;
}}

/* ── General text & headings ── */
h1, h2, h3, h4, h5, h6,
.stMarkdown p,
label, .stTextInput label {{
    color: {t['text']} !important;
}}
[data-testid="stCaptionContainer"] p {{
    color: {t['subtext']} !important;
}}

/* ── Buttons: Secondary & Download ── */
[data-testid="stBaseButton-secondary"],
.stButton > button:not([kind="primary"]),
[data-testid="stDownloadButton"] > button {{
    background-color: {t['surface']} !important;
    color: {t['text']} !important;
    border: 1px solid {t['border']} !important;
}}
[data-testid="stBaseButton-secondary"]:hover,
.stButton > button:not([kind="primary"]):hover,
[data-testid="stDownloadButton"] > button:hover {{
    background-color: {t['surface_hover']} !important;
    border-color: {t['primary']} !important;
    color: {t['text']} !important;
}}
[data-testid="stBaseButton-secondary"] p,
[data-testid="stBaseButton-secondary"] span,
[data-testid="stDownloadButton"] button p,
[data-testid="stDownloadButton"] button span {{
    color: {t['text']} !important;
}}

/* ── Buttons: Primary ── */
[data-testid="stBaseButton-primary"],
.stButton > button[kind="primary"] {{
    background-color: {t['primary']} !important;
    border-color: {t['primary']} !important;
    color: {t['primary_text']} !important;
}}
[data-testid="stBaseButton-primary"] p,
[data-testid="stBaseButton-primary"] span,
.stButton > button[kind="primary"] p,
.stButton > button[kind="primary"] span {{
    color: {t['primary_text']} !important;
}}

/* ── File Uploader Dropzone ── */
[data-testid="stFileUploaderDropzone"] {{
    background-color: {t['surface']} !important;
    border: 1px dashed {t['border']} !important;
    color: {t['text']} !important;
}}
[data-testid="stFileUploaderDropzoneInstructions"] div,
[data-testid="stFileUploaderDropzoneInstructions"] span,
[data-testid="stFileUploaderDropzoneInstructions"] small {{
    color: {t['subtext']} !important;
}}
[data-testid="stFileUploaderDropzone"] svg {{
    fill: {t['subtext']} !important;
    color: {t['subtext']} !important;
}}
[data-testid="stFileUploaderDropzone"] button {{
    background-color: {t['sidebar_bg']} !important;
    color: {t['text']} !important;
    border: 1px solid {t['border']} !important;
}}
[data-testid="stFileUploaderDropzone"] button:hover {{
    background-color: {t['surface_hover']} !important;
    border-color: {t['primary']} !important;
}}
[data-testid="stFileUploaderFileName"],
[data-testid="stFileUploaderFile"] small {{
    color: {t['text']} !important;
}}

/* ── Text Input (Search) ── */
[data-testid="stTextInput"] > div,
[data-testid="stTextInput"] > div > div,
[data-testid="stTextInput"] [data-baseweb="input"],
[data-testid="stTextInput"] [data-baseweb="base-input"],
[data-testid="stTextInput"] [data-baseweb="input"] > div,
[data-testid="stTextInput"] [data-baseweb="input"] > span {{
    background-color: {t['surface']} !important;
    color: {t['text']} !important;
}}
[data-testid="stTextInput"] [data-baseweb="input"] {{
    border: 1px solid {t['border']} !important;
    border-radius: 0.4rem !important;
}}
[data-testid="stTextInput"] [data-baseweb="base-input"] {{
    border: none !important;
}}
[data-testid="stTextInput"] svg,
[data-testid="stTextInput"] [data-testid="stIconMaterial"] {{
    color: {t['subtext']} !important;
    fill: {t['subtext']} !important;
    background-color: transparent !important;
}}
[data-testid="stTextInput"] input {{
    background-color: {t['surface']} !important;
    color: {t['text']} !important;
    -webkit-text-fill-color: {t['text']} !important;
}}
[data-testid="stTextInput"] input::placeholder {{
    color: {t['subtext']} !important;
    -webkit-text-fill-color: {t['subtext']} !important;
}}

/* ── Metric cards ── */
[data-testid="stMetricValue"],
[data-testid="stMetricLabel"] {{
    color: {t['text']} !important;
}}
[data-testid="metric-container"],
[data-testid="stMetric"] {{
    background-color: {t['surface']} !important;
    border: 1px solid {t['border']} !important;
    border-radius: 0.4rem !important;
}}

/* ── Expander ── */
[data-testid="stExpander"] details {{
    border: 1px solid {t['border']} !important;
    background-color: {t['surface']} !important;
    border-radius: 0.4rem !important;
}}
[data-testid="stExpander"] summary,
[data-testid="stExpander"] summary p,
[data-testid="stExpander"] summary span,
[data-testid="stExpander"] summary svg {{
    color: {t['text']} !important;
}}
[data-testid="stExpander"] summary {{
    background-color: {t['surface']} !important;
}}
[data-testid="stExpander"] summary:hover {{
    background-color: {t['surface_hover']} !important;
}}

/* ── Progress text & bar ── */
[data-testid="stText"],
[data-testid="stText"] div,
[data-testid="stText"] span {{
    color: {t['text']} !important;
}}
[data-testid="stProgress"] [role="progressbar"] > div {{
    background-color: {t['border']} !important;
}}
[data-testid="stProgress"] [role="progressbar"] > div > div {{
    background-color: {t['primary']} !important;
}}

/* ── Dataframe & Alerts ── */
[data-testid="stDataFrame"] {{
    background-color: {t['surface']} !important;
}}
[data-testid="stAlert"] {{
    background-color: {t['surface']} !important;
    border: 1px solid {t['border']} !important;
    color: {t['text']} !important;
}}
[data-testid="stAlert"] p {{
    color: {t['text']} !important;
}}

/* ── Slider & Checkbox ── */
[data-testid="stSlider"] [data-testid="stThumbValue"] {{
    color: {t['primary']} !important;
}}
[data-testid="stCheckbox"] label p {{
    color: {t['text']} !important;
}}
</style>
""", unsafe_allow_html=True)

_inject_theme(T)

URUTAN_METRIK = ["MSE", "RMSE", "PSNR", "SSIM", "FSIM"]

def _kolom_log_kosong():
    cols = pd.MultiIndex.from_tuples([
        ("CITRA", "Nama File"), ("PARAMETER", "Clip Limit"), ("PARAMETER", "Ukuran Grid"), ("PARAMETER", "Kekuatan NLM (h)"),
        ("CLAHE", "MSE"), ("CLAHE", "RMSE"), ("CLAHE", "PSNR"), ("CLAHE", "SSIM"), ("CLAHE", "FSIM"),
        ("CLAHE-NLM", "MSE"), ("CLAHE-NLM", "RMSE"), ("CLAHE-NLM", "PSNR"), ("CLAHE-NLM", "SSIM"), ("CLAHE-NLM", "FSIM"),
        ("NLM-CLAHE", "MSE"), ("NLM-CLAHE", "RMSE"), ("NLM-CLAHE", "PSNR"), ("NLM-CLAHE", "SSIM"), ("NLM-CLAHE", "FSIM")
    ])
    return pd.DataFrame(columns=cols)

if 'data_log' not in st.session_state:
    st.session_state['data_log'] = _kolom_log_kosong()

if 'image_gallery' not in st.session_state:
    st.session_state['image_gallery'] = []

if 'file_uploader_key' not in st.session_state:
    st.session_state['file_uploader_key'] = 0

def reset_data():
    st.session_state['data_log'] = _kolom_log_kosong()
    st.session_state['image_gallery'] = []
    st.session_state['file_uploader_key'] += 1
    st.session_state['tampilkan_toast_reset'] = True
    st.rerun()

if st.session_state.get('tampilkan_toast_reset', False):
    st.toast("Data berhasil direset.", icon=":material/check_circle:")
    st.session_state['tampilkan_toast_reset'] = False

if st.session_state.get('tampilkan_toast_selesai', False):
    st.toast("Proses selesai.", icon=":material/check_circle:")
    st.session_state['tampilkan_toast_selesai'] = False

@st.cache_data(show_spinner=False)
def generate_excel_buffer(data_log_df):
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine='openpyxl') as writer:
        data_log_df.to_excel(writer, index=True, sheet_name='Log Eksperimen Lengkap')
    return buffer.getvalue()

def plot_histogram_interactive(image, title_label):
    df_hist = pd.DataFrame()
    saluran_warna = ('Merah', 'Hijau', 'Biru')
    warna_saluran = {'Merah': '#E2604F', 'Hijau': '#6FBF8B', 'Biru': '#6E93BE'}
    
    for nama_warna, i in zip(saluran_warna, range(3)):
        hist = cv2.calcHist([image], [i], None, [256], [0, 256])
        hist_data = hist.flatten()
        temp_df = pd.DataFrame({
            'Nilai Piksel': range(256),
            'Frekuensi': hist_data,
            'Saluran': nama_warna
        })
        df_hist = pd.concat([df_hist, temp_df], ignore_index=True)

    chart = alt.Chart(df_hist).mark_line(opacity=0.9, strokeWidth=2.0).encode(
        x=alt.X('Nilai Piksel', title='Nilai Piksel'),
        y=alt.Y('Frekuensi', title='Frekuensi'),
        color=alt.Color('Saluran', scale=alt.Scale(domain=list(saluran_warna), range=[warna_saluran[s] for s in saluran_warna]), legend=alt.Legend(title="Saluran", labelColor=T['axis_label'], titleColor=T['axis_title'])),
        tooltip=['Saluran', 'Nilai Piksel', 'Frekuensi']
    ).properties(
        title=title_label,
        height=260,
        background='transparent'
    ).configure_axis(
        grid=False,
        domainColor=T['axis_domain'],
        tickColor=T['axis_domain'],
        labelColor=T['axis_label'],
        titleColor=T['axis_title'],
        labelFontSize=10
    ).configure_view(
        strokeWidth=0
    ).configure_title(
        color=T['chart_title'],
        fontSize=13,
        anchor='middle',
        dy=-10
    ).interactive()

    return chart

@st.fragment
def render_galeri(gallery_data):
    search_query = st.text_input(
        "Cari file",
        value="",
        placeholder="Cari nama file...",
        icon=":material/search:",
        label_visibility="collapsed",
    )

    first_shown = True
    jumlah_cocok = 0
    
    for idx, item in enumerate(gallery_data, start=1):
        if search_query and search_query.lower() not in item["filename"].lower():
            continue
        jumlah_cocok += 1
        with st.expander(f"Citra #{idx} — {item['filename']}", icon=":material/image:", expanded=first_shown):
            c1, c2, c3, c4 = st.columns(4)
            with c1:
                st.image(item["original"], caption="Citra Asli", use_container_width=True)
            with c2:
                st.image(item["clahe"], caption="CLAHE", use_container_width=True)
            with c3:
                st.image(item["nlm"], caption="CLAHE-NLM", use_container_width=True)
            with c4:
                st.image(item["nlm_clahe"], caption="NLM-CLAHE", use_container_width=True)

            m_clahe = item["metrics_clahe"]
            m_hybrid = item["metrics_hybrid"]
            m_nlm_clahe = item["metrics_nlm_clahe"]

            st.caption("Metrik CLAHE")
            cols_clahe = st.columns(5)
            for mcol, nama_metrik in zip(cols_clahe, URUTAN_METRIK):
                mcol.metric(nama_metrik, f"{m_clahe[nama_metrik]:.4f}", border=True)

            st.caption("Metrik CLAHE-NLM")
            cols_hybrid = st.columns(5)
            for mcol, nama_metrik in zip(cols_hybrid, URUTAN_METRIK):
                mcol.metric(nama_metrik, f"{m_hybrid[nama_metrik]:.4f}", border=True)

            st.caption("Metrik NLM-CLAHE")
            cols_nlm_clahe = st.columns(5)
            for mcol, nama_metrik in zip(cols_nlm_clahe, URUTAN_METRIK):
                mcol.metric(nama_metrik, f"{m_nlm_clahe[nama_metrik]:.4f}", border=True)

            if st.checkbox("Tampilkan Histogram", key=f"hist_{item['filename']}_{idx}"):
                hc1, hc2, hc3, hc4 = st.columns(4)
                with hc1:
                    st.altair_chart(plot_histogram_interactive(item["original"], "Citra Asli"), use_container_width=True)
                with hc2:
                    st.altair_chart(plot_histogram_interactive(item["clahe"], "CLAHE"), use_container_width=True)
                with hc3:
                    st.altair_chart(plot_histogram_interactive(item["nlm"], "CLAHE-NLM"), use_container_width=True)
                with hc4:
                    st.altair_chart(plot_histogram_interactive(item["nlm_clahe"], "NLM-CLAHE"), use_container_width=True)
        first_shown = False

    if search_query and jumlah_cocok == 0:
        st.warning("File tidak ditemukan.", icon=":material/search_off:")

with st.sidebar:
    st.subheader(":material/upload: Sumber Citra")
    uploaded_files = st.file_uploader(
        "Unggah Citra",
        type=['jpg', 'jpeg'],
        accept_multiple_files=True,
        key=str(st.session_state['file_uploader_key'])
    )

    st.subheader(":material/tune: Parameter Algoritma")
    clip_limit = st.slider("Clip Limit (CLAHE)", 2.0, 4.0, 2.0, 0.1)
    st.caption("Ukuran tile grid konstan 8x8.")
    nlm_h = st.slider("Filter NLM (h)", 1, 20, 10, 1)

    run_btn = st.button(
        "Proses",
        type="primary",
        icon=":material/play_arrow:",
        use_container_width=True,
    )

    if st.button("Atur Ulang", icon=":material/restart_alt:", use_container_width=True):
        reset_data()

#logo
col1, col2, col3 = st.columns([1, 12, 2], vertical_alignment="center")

with col1:
    st.image("logo.png", width=60)

with col2:
    st.markdown("# Image Enhancement")
    st.caption("Low-light Image Enhancement Using CLAHE, CLAHE-NLM and NLM-CLAHE")

with col3:
    # ── Light / Dark mode toggle (kanan atas) ────────────────────────────────
    icon_mode = ":material/light_mode:" if not st.session_state['light_mode'] else ":material/dark_mode:"
    label_mode = "Light" if not st.session_state['light_mode'] else "Dark"
    if st.button(
        label_mode,
        icon=icon_mode,
        use_container_width=True,
        help="Ganti tampilan antara mode terang dan gelap",
    ):
        st.session_state['light_mode'] = not st.session_state['light_mode']
        st.rerun()
#logo

if run_btn:
    if uploaded_files:
        progress_bar = st.progress(0)
        status_text = st.empty()
        total_files = len(uploaded_files)

        rows_baru = []

        for i, file in enumerate(uploaded_files):
            status_text.text(f"Memproses {i+1}/{total_files}: {file.name}")
            
            if not st.session_state['data_log'].empty and file.name in st.session_state['data_log'][("CITRA", "Nama File")].values:
                st.warning(f"Citra dengan nama {file.name} sudah pernah diproses sebelumnya. Melewati citra ini.", icon="⚠️")
                continue

            file_bytes = np.asarray(bytearray(file.read()), dtype=np.uint8)
            original_img = cv2.imdecode(file_bytes, cv2.IMREAD_UNCHANGED)

            if original_img is None:
                st.warning(f"File {file.name} korup atau tidak valid. Melewati citra ini.", icon="⚠️")
                continue

            if original_img.ndim != 3 or original_img.shape[2] != 3:
                st.warning(f"Citra {file.name} tidak memiliki tiga saluran warna (RGB) yang valid. Melewati citra ini.", icon="⚠️")
                continue

            original_img = cv2.cvtColor(original_img, cv2.COLOR_BGR2RGB)

            clahe_res = apply_clahe(original_img, clip_limit, (8,8))
            nlm_res = apply_nlm(clahe_res, nlm_h)
            nlm_clahe_res = apply_nlm_clahe(original_img, clip_limit, nlm_h, (8,8))

            metrics_clahe = calculate_metrics(original_img, clahe_res)
            metrics_hybrid = calculate_metrics(original_img, nlm_res)
            metrics_nlm_clahe = calculate_metrics(original_img, nlm_clahe_res)

            new_row = {
                ("CITRA", "Nama File"): file.name,
                ("PARAMETER", "Clip Limit"): clip_limit,
                ("PARAMETER", "Ukuran Grid"): "8x8",
                ("PARAMETER", "Kekuatan NLM (h)"): nlm_h,
                ("CLAHE", "MSE"): metrics_clahe["MSE"],
                ("CLAHE", "RMSE"): metrics_clahe["RMSE"],
                ("CLAHE", "PSNR"): metrics_clahe["PSNR"],
                ("CLAHE", "SSIM"): metrics_clahe["SSIM"],
                ("CLAHE", "FSIM"): metrics_clahe["FSIM"],
                ("CLAHE-NLM", "MSE"): metrics_hybrid["MSE"],
                ("CLAHE-NLM", "RMSE"): metrics_hybrid["RMSE"],
                ("CLAHE-NLM", "PSNR"): metrics_hybrid["PSNR"],
                ("CLAHE-NLM", "SSIM"): metrics_hybrid["SSIM"],
                ("CLAHE-NLM", "FSIM"): metrics_hybrid["FSIM"],
                ("NLM-CLAHE", "MSE"): metrics_nlm_clahe["MSE"],
                ("NLM-CLAHE", "RMSE"): metrics_nlm_clahe["RMSE"],
                ("NLM-CLAHE", "PSNR"): metrics_nlm_clahe["PSNR"],
                ("NLM-CLAHE", "SSIM"): metrics_nlm_clahe["SSIM"],
                ("NLM-CLAHE", "FSIM"): metrics_nlm_clahe["FSIM"]
            }
            rows_baru.append(new_row)

            st.session_state['image_gallery'].append({
                "filename": file.name,
                "original": original_img,
                "clahe": clahe_res,
                "nlm": nlm_res,
                "nlm_clahe": nlm_clahe_res,
                "metrics_clahe": metrics_clahe,
                "metrics_hybrid": metrics_hybrid,
                "metrics_nlm_clahe": metrics_nlm_clahe,
            })

            progress_bar.progress((i + 1) / total_files)

        if rows_baru:
            st.session_state['data_log'] = pd.concat(
                [st.session_state['data_log'], pd.DataFrame(rows_baru)], ignore_index=True
            )
            st.session_state['data_log'].index = range(1, len(st.session_state['data_log']) + 1)

        status_text.empty()
        progress_bar.empty()
        
        st.session_state['file_uploader_key'] += 1
        st.session_state['tampilkan_toast_selesai'] = True
        st.rerun()
    else:
        st.warning("Silahkan unggah minimal satu citra terlebih dahulu sebelum memproses.", icon="⚠️")

if st.session_state['image_gallery']:
    total_citra = len(st.session_state['image_gallery'])
    st.subheader(f"Hasil Proses ({total_citra} Citra)")
    
    render_galeri(st.session_state['image_gallery'])

    st.subheader("Log Data Akumulasi")
    format_dict = {
        ("CLAHE", "MSE"): "{:.4f}", ("CLAHE", "RMSE"): "{:.4f}", ("CLAHE", "PSNR"): "{:.4f}", ("CLAHE", "SSIM"): "{:.4f}", ("CLAHE", "FSIM"): "{:.4f}",
        ("CLAHE-NLM", "MSE"): "{:.4f}", ("CLAHE-NLM", "RMSE"): "{:.4f}", ("CLAHE-NLM", "PSNR"): "{:.4f}", ("CLAHE-NLM", "SSIM"): "{:.4f}", ("CLAHE-NLM", "FSIM"): "{:.4f}",
        ("NLM-CLAHE", "MSE"): "{:.4f}", ("NLM-CLAHE", "RMSE"): "{:.4f}", ("NLM-CLAHE", "PSNR"): "{:.4f}", ("NLM-CLAHE", "SSIM"): "{:.4f}", ("NLM-CLAHE", "FSIM"): "{:.4f}",
    }
    styled_log = st.session_state['data_log'].style.format(format_dict)
    if st.session_state['light_mode']:
        html_table = styled_log.to_html()
        st.markdown(f"""
        <div style="overflow-x: auto; border: 1px solid {T['border']}; border-radius: 0.4rem; background-color: {T['surface']}; margin-bottom: 1rem;">
            <style>
                .log-table-light table {{
                    width: 100%;
                    border-collapse: collapse;
                    font-size: 0.85rem;
                    color: {T['text']};
                    background-color: {T['surface']};
                }}
                .log-table-light th {{
                    background-color: {T['sidebar_bg']};
                    color: {T['text']};
                    font-weight: 600;
                    padding: 0.5rem 0.75rem;
                    border: 1px solid {T['border']};
                    text-align: center;
                    white-space: nowrap;
                }}
                .log-table-light td {{
                    padding: 0.45rem 0.75rem;
                    border: 1px solid {T['border']};
                    color: {T['text']};
                    background-color: {T['surface']};
                    white-space: nowrap;
                }}
                .log-table-light tbody tr:hover td {{
                    background-color: {T['surface_hover']};
                }}
            </style>
            <div class="log-table-light">{html_table}</div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.dataframe(styled_log, use_container_width=True)

    excel_data = generate_excel_buffer(st.session_state['data_log'])
    st.download_button(
        "Unduh Excel",
        data=excel_data,
        file_name="Laporan_Hasil_Proses.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        icon=":material/download:",
    )
elif uploaded_files:
    st.info(f"{len(uploaded_files)} citra siap diproses. Klik 'Proses' di panel kiri untuk memulai.", icon=":material/info:")
else:
    st.info("Silahkan unggah citra.", icon=":material/upload_file:")