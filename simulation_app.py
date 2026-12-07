"""
G2P2C Simulation Console
=========================
A Streamlit web app for running glucose control simulations using trained G2P2C models.
Matches the CAPSML-style dark-themed simulation UI.

Usage:
    streamlit run simulation_app.py

Requirements:
    pip install streamlit plotly
"""

import os
import sys
import uuid
import numpy as np
import pandas as pd
import streamlit as st
from datetime import datetime, timedelta
from io import BytesIO
import socket
import json
import time

# ============================================================
# Path Setup
# ============================================================
MAIN_PATH = os.path.dirname(os.path.abspath(__file__))
if MAIN_PATH not in sys.path:
    sys.path.insert(0, MAIN_PATH)

# Create .env if not exists
env_file = os.path.join(MAIN_PATH, '.env')
if not os.path.exists(env_file):
    with open(env_file, 'w') as f:
        f.write(f'MAIN_PATH={MAIN_PATH}\n')
os.environ['MAIN_PATH'] = MAIN_PATH


def _compute_risk_index(bg_values):
    """Compute Kovatchev LBGI, HBGI, and total Risk Index without heavy imports."""
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        bg_arr = np.array(bg_values, dtype=np.float64)
        bg_arr = np.maximum(bg_arr, 1.0)
        f_bg = 1.509 * (np.log(bg_arr) ** 1.084 - 5.381)
        rl = 10.0 * (f_bg[f_bg < 0] ** 2)
        rh = 10.0 * (f_bg[f_bg > 0] ** 2)
        lbgi = float(np.nan_to_num(np.mean(rl))) if rl.size > 0 else 0.0
        hbgi = float(np.nan_to_num(np.mean(rh))) if rh.size > 0 else 0.0
        ri = lbgi + hbgi
    return lbgi, hbgi, ri

# ============================================================
# Page Config & Custom CSS
# ============================================================
st.set_page_config(
    page_title="G2P2C Simulation Console",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Dark theme CSS matching the reference screenshots
st.markdown("""
<style>
    /* Main background */
    .stApp {
        background-color: #1a2f2a;
        color: #e0e0e0;
    }

    /* Header */
    .sim-header {
        background: linear-gradient(135deg, #2d1b1b, #3d2020);
        padding: 12px 24px;
        border-radius: 8px;
        margin-bottom: 20px;
        display: flex;
        justify-content: space-between;
        align-items: center;
    }
    .sim-header h2 {
        color: #ff6b6b;
        margin: 0;
        font-size: 18px;
        letter-spacing: 2px;
        font-weight: 600;
    }

    /* Card containers */
    .sim-card {
        background-color: #1e3a34;
        border: 1px solid #2d524a;
        border-radius: 8px;
        padding: 16px;
        margin-bottom: 12px;
    }

    /* Metric cards */
    .metric-card {
        background-color: #1e3a34;
        border: 1px solid #2d524a;
        border-radius: 8px;
        padding: 16px 20px;
        text-align: left;
    }
    .metric-card h4 {
        color: #8fbc8f;
        font-size: 13px;
        font-weight: 400;
        margin: 0 0 8px 0;
    }
    .metric-card .metric-value {
        color: #ffffff;
        font-size: 28px;
        font-weight: 600;
        margin: 0;
    }

    /* Run button */
    .run-btn-container .stButton > button {
        background: linear-gradient(135deg, #8b3030, #6b2020);
        color: white;
        width: 100%;
        padding: 14px;
        font-size: 18px;
        font-weight: 600;
        border: none;
        border-radius: 8px;
        cursor: pointer;
        letter-spacing: 1px;
    }
    .run-btn-container .stButton > button:hover {
        background: linear-gradient(135deg, #a04040, #8b3030);
    }

    /* Labels */
    .meal-label {
        color: #c4a882;
        font-weight: 500;
        font-size: 14px;
    }
    .input-label {
        color: #8fbc8f;
        font-size: 12px;
        margin-bottom: 4px;
    }

    /* Section headers */
    .section-header {
        color: #c4a882;
        font-weight: 600;
        font-size: 16px;
        margin-bottom: 12px;
    }

    /* Select boxes and inputs */
    .stSelectbox > div > div {
        background-color: #1e3a34;
        border-color: #2d524a;
        color: #e0e0e0;
    }
    .stNumberInput > div > div > input {
        background-color: #1e3a34;
        border-color: #2d524a;
        color: #e0e0e0;
    }
    .stTimeInput > div > div > input {
        background-color: #1e3a34;
        border-color: #2d524a;
        color: #e0e0e0;
    }

    /* Legend badges */
    .legend-badge {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 16px;
        font-size: 12px;
        margin-right: 8px;
        margin-bottom: 4px;
    }
    .legend-glucose { background-color: #1a3a4a; color: #00d4ff; }
    .legend-insulin { background-color: #2a2a3a; color: #8888cc; }
    .legend-carb { background-color: #3a1a1a; color: #ff6b6b; }
    .legend-tir { background-color: #1a3a1a; color: #4caf50; }
    .legend-tbr { background-color: #3a3a1a; color: #ffeb3b; }
    .legend-tar { background-color: #3a2a1a; color: #ff9800; }

    /* Hide Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}

    /* Fix dark text in widgets */
    .stSelectbox label, .stNumberInput label, .stTimeInput label {
        color: #8fbc8f !important;
    }

    div[data-testid="stMetricValue"] {
        color: #ffffff;
    }

    /* Photo scan styles */
    .scan-result-card {
        background-color: #1e3a34;
        border: 1px solid #2d524a;
        border-radius: 8px;
        padding: 12px 16px;
        margin-bottom: 8px;
    }
    .scan-badge {
        display: inline-block;
        padding: 2px 8px;
        border-radius: 12px;
        font-size: 11px;
        font-weight: 600;
    }
    .badge-local { background-color: #1a3a1a; color: #4caf50; }
    .badge-indb { background-color: #1a2a3a; color: #42a5f5; }
    .badge-ai { background-color: #3a1a1a; color: #ff5252; }
    .scan-summary {
        background: linear-gradient(135deg, #1e3a34, #2d524a);
        border: 1px solid #3d6a5a;
        border-radius: 8px;
        padding: 16px;
        margin: 12px 0;
    }
    .photo-preview {
        border: 2px solid #2d524a;
        border-radius: 8px;
        overflow: hidden;
    }
</style>
""", unsafe_allow_html=True)


# ============================================================
# Helper Functions
# ============================================================

def get_available_patients():
    """Scan trained_weights/ folder and return list of available adult patients."""
    weights_dir = os.path.join(MAIN_PATH, 'trained_weights')
    if not os.path.exists(weights_dir):
        return []

    available = []
    for i in range(1, 11):
        num = str(i).zfill(3)
        actor_path = os.path.join(weights_dir, f'g2p2c_adult_{num}_Actor.pth')
        critic_path = os.path.join(weights_dir, f'g2p2c_adult_{num}_Critic.pth')
        if os.path.exists(actor_path) and os.path.exists(critic_path):
            available.append({
                'id': 19 + i,  # patient_id: 20-29
                'num': num,
                'name': f'adult#{num}',
                'label': f'{i}',
                'actor_path': actor_path,
                'critic_path': critic_path
            })
    return available


# ============================================================
# Food Vision Integration
# ============================================================

@st.cache_resource(show_spinner=False)
def _load_food_vision():
    """Lazily import food_vision module and cache the module reference."""
    try:
        import food_vision
        return food_vision
    except ImportError:
        return None
    except Exception:
        return None


@st.cache_data(show_spinner=False)
def _get_cached_food_list():
    """Return and cache sorted food names from food_database."""
    try:
        from food_database import get_food_list
        return get_food_list()
    except ImportError:
        return []


def _has_groq_key():
    """Check if GROQ_API_KEY is configured."""
    return bool(os.environ.get("GROQ_API_KEY", "").strip())


@st.cache_data(show_spinner=False)
def _load_indb_cached():
    """Load INDB dataset with Streamlit caching."""
    fv = _load_food_vision()
    if fv is None:
        return None, None, None
    try:
        return fv.load_indb_dataset()
    except FileNotFoundError:
        return None, None, None


def _analyze_photo(image_source, food_list, get_food_info_fn):
    """Run food vision analysis on an image. Returns result dict or error string."""
    fv = _load_food_vision()
    if fv is None:
        return "Food vision module not available. Install: pip install rapidfuzz pillow-heif groq"

    if not _has_groq_key():
        return "GROQ_API_KEY not found in .env file. Add: GROQ_API_KEY=gsk_your_key_here"

    try:
        result = fv.analyze_food_image(
            image_source=image_source,
            local_food_list=food_list,
            local_get_food_info=get_food_info_fn,
        )
        return result
    except Exception as e:
        return f"Analysis failed: {type(e).__name__} — {e}"


@st.cache_data(ttl=300, show_spinner=False)
def _get_lan_ip():
    """Retrieve and cache the primary local IP address of this machine."""
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.settimeout(0.5)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        try:
            hostname = socket.gethostname()
            ip = socket.gethostbyname(hostname)
            if not ip.startswith("127."):
                return ip
        except Exception:
            pass
        return "127.0.0.1"


@st.cache_data(show_spinner=False)
def _generate_qr_code(url):
    """Generate and cache PNG bytes of a QR code for the given URL."""
    try:
        import qrcode
        qr = qrcode.QRCode(
            version=1,
            error_correction=qrcode.constants.ERROR_CORRECT_L,
            box_size=5,
            border=2,
        )
        qr.add_data(url)
        qr.make(fit=True)
        img = qr.make_image(fill_color="#1a2f2a", back_color="#ffffff")
        buf = BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()
    except Exception:
        return None


def render_mobile_capture_page(target_meal="Breakfast"):
    """Dedicated lightweight, fast mobile camera capture page for phones."""
    sync_dir = os.path.join(MAIN_PATH, ".mobile_sync")
    os.makedirs(sync_dir, exist_ok=True)

    # Mobile Header
    st.markdown("""
    <div style="background: linear-gradient(135deg, #1e3a34, #142823); border: 1px solid #38a169; border-radius: 12px; padding: 18px; text-align: center; margin-bottom: 20px;">
        <h2 style="color: #68d391; margin: 0; font-size: 22px; letter-spacing: 1px;">📱 Mobile Food Cam</h2>
        <p style="color: #a0aec0; margin: 6px 0 0 0; font-size: 13px;">Snap your food and sync it directly to your laptop simulation</p>
    </div>
    """, unsafe_allow_html=True)

    meals = ["Breakfast", "Lunch", "Dinner"]
    if target_meal not in meals:
        target_meal = "Breakfast"

    st.markdown('<p style="color: #8fbc8f; font-size: 14px; margin-bottom: 4px;">Select Meal:</p>', unsafe_allow_html=True)
    selected_meal = st.radio(
        "Meal Selection",
        meals,
        index=meals.index(target_meal),
        horizontal=True,
        label_visibility="collapsed"
    )

    meal_name = selected_meal or target_meal
    st.markdown(f"<p style='color:#68d391; font-weight:600; font-size:16px; margin: 12px 0 8px 0;'>📸 Snapping for: <u>{meal_name}</u></p>", unsafe_allow_html=True)

    # Helpful tip for mobile browsers
    st.markdown("""
    <div style="background: rgba(56, 161, 105, 0.12); border: 1px solid #38a169; border-radius: 8px; padding: 12px 14px; margin: 10px 0 16px 0;">
        <p style="color: #68d391; font-weight: 600; font-size: 14px; margin: 0 0 4px 0;">📱 How to capture on mobile:</p>
        <p style="color: #cbd5e0; font-size: 13px; margin: 0; line-height: 1.4;">
            Tap <b>"Browse files"</b> below ➔ tap <b>"Camera"</b> on your phone.<br/>
            This opens your phone's native camera app directly (no browser permission block)!
        </p>
    </div>
    """, unsafe_allow_html=True)

    # Primary native camera / gallery uploader (works 100% on HTTP across all mobile OS)
    upload_photo = st.file_uploader(
        "📸 Take Photo with Camera (or choose from Gallery)",
        type=["jpg", "jpeg", "png", "webp", "heic"],
        key="mobile_file_input",
        help="Tap and select 'Camera' to snap a live photo"
    )

    # Optional in-browser live viewfinder (requires HTTPS or Chrome flag)
    with st.expander("📷 Use In-Browser Live Viewfinder (Requires HTTPS / Permission)"):
        st.caption("Note: Mobile browsers block live viewfinders on plain HTTP without HTTPS or Chrome flag.")
        cam_photo = st.camera_input("In-browser camera", key="mobile_cam_input")

    active_photo = upload_photo or cam_photo

    sync_file = os.path.join(sync_dir, f"{meal_name.lower()}.jpg")
    status_file = os.path.join(sync_dir, f"status_{meal_name.lower()}.json")

    if active_photo is not None:
        photo_bytes = active_photo.getvalue()
        with open(sync_file, "wb") as f:
            f.write(photo_bytes)

        time_str = datetime.now().strftime("%I:%M:%S %p")
        meta = {
            "meal": meal_name,
            "timestamp": time.time(),
            "time_str": time_str,
            "size_kb": round(len(photo_bytes) / 1024, 1)
        }
        with open(status_file, "w") as f:
            json.dump(meta, f)

        st.markdown(f"""
        <div style="background:#22543d; border:1px solid #48bb78; border-radius:10px; padding:16px; text-align:center; margin:16px 0;">
            <h3 style="color:#68d391; margin:0 0 8px 0;">✅ Photo Sent to Laptop!</h3>
            <p style="color:#e2e8f0; margin:0; font-size:14px;">Synced for <b>{meal_name}</b> at <b>{time_str}</b> ({meta['size_kb']} KB)</p>
            <p style="color:#cbd5e0; margin:8px 0 0 0; font-size:13px;">Look at your laptop console — click <b>"Analyze Mobile Photo"</b> to estimate carbs.</p>
        </div>
        """, unsafe_allow_html=True)

        try:
            from PIL import Image as PILImage
            preview = PILImage.open(BytesIO(photo_bytes))
            st.image(preview, caption=f"Snapped {meal_name} ({meta['size_kb']} KB)", use_container_width=True)
        except Exception:
            pass
    else:
        if os.path.exists(status_file):
            try:
                with open(status_file, "r") as f:
                    meta = json.load(f)
                st.info(f"ℹ️ A photo was previously synced for {meal_name} at {meta.get('time_str')} ({meta.get('size_kb')} KB). Snapping a new photo above will update it.")
            except Exception:
                pass


def _render_scan_tab(meal_name, food_list, get_food_info_fn, food_options):
    """Render the photo scan tab for a meal. Returns total detected carbs or 0."""
    scan_key = f"scan_{meal_name}"
    result_key = f"scan_result_{meal_name}"
    accepted_key = f"scan_accepted_{meal_name}"

    sync_dir = os.path.join(MAIN_PATH, ".mobile_sync")
    os.makedirs(sync_dir, exist_ok=True)
    sync_file = os.path.join(sync_dir, f"{meal_name.lower()}.jpg")
    status_file = os.path.join(sync_dir, f"status_{meal_name.lower()}.json")

    has_mobile_photo = os.path.exists(sync_file)
    mobile_meta = {}
    if has_mobile_photo and os.path.exists(status_file):
        try:
            with open(status_file, "r") as f:
                mobile_meta = json.load(f)
        except Exception:
            pass

    # --- Mobile Sync Notification & Action Banner ---
    if has_mobile_photo:
        sync_time = mobile_meta.get("time_str", "recently")
        sync_kb = mobile_meta.get("size_kb", "?")
        st.markdown(f"""
        <div style="background: rgba(56, 161, 105, 0.15); border: 1px solid #38a169; border-radius: 8px; padding: 10px 16px; margin-bottom: 12px; display: flex; justify-content: space-between; align-items: center;">
            <span style="color: #68d391; font-weight: 600; font-size: 14px;">
                📱 Mobile Photo Ready ({sync_time} &bull; {sync_kb} KB)
            </span>
            <span style="color: #a0aec0; font-size: 12px;">Synced from Phone</span>
        </div>
        """, unsafe_allow_html=True)

        m_col1, m_col2, m_col3 = st.columns([1.5, 1.2, 2])
        with m_col1:
            if st.button(f"📥 Analyze Mobile Photo", key=f"btn_analyze_mobile_{meal_name}", type="primary"):
                with st.spinner(f"🧠 AI is analyzing {meal_name} photo from phone..."):
                    try:
                        with open(sync_file, "rb") as f:
                            mobile_bytes = BytesIO(f.read())
                        result = _analyze_photo(mobile_bytes, food_list, get_food_info_fn)
                        st.session_state[result_key] = result
                        st.session_state.pop(f"scan_edit_{meal_name}", None)
                        st.session_state[accepted_key] = False
                    except Exception as e:
                        st.error(f"Failed to read mobile photo: {e}")
        with m_col2:
            if st.button("🗑️ Discard Photo", key=f"btn_clear_mobile_{meal_name}"):
                try:
                    if os.path.exists(sync_file):
                        os.remove(sync_file)
                    if os.path.exists(status_file):
                        os.remove(status_file)
                    st.rerun()
                except Exception:
                    pass
        with m_col3:
            try:
                from PIL import Image as PILImage
                preview_m = PILImage.open(sync_file)
                st.image(preview_m, caption=f"Mobile photo ({meal_name})", width=170)
            except Exception:
                pass

    # --- Expandable Phone QR Bridge ---
    has_active_result = bool(st.session_state.get(result_key))
    with st.expander("📱 Snap from Mobile Phone (QR Code Bridge)", expanded=not has_mobile_photo and not has_active_result):
        lan_ip = _get_lan_ip()
        mobile_url = f"http://{lan_ip}:8501/?mobile=1&meal={meal_name}"
        qr_bytes = _generate_qr_code(mobile_url)

        q1, q2 = st.columns([1, 2.2])
        with q1:
            if qr_bytes:
                st.image(qr_bytes, caption="Scan with phone camera", width=160)
            else:
                st.info("QR code generation unavailable")
        with q2:
            st.markdown(f"""
            **How to snap from your phone:**
            1. Ensure phone & laptop are on the same Wi-Fi / hotspot.
            2. Point your phone camera at this QR code.
            3. Tap the link to open the fast capture page and snap your food.
            4. The photo instantly syncs here!

            🔗 **Direct URL:** [`{mobile_url}`]({mobile_url})
            """)
            if st.button("🔄 Check for New Phone Photo", key=f"refresh_check_{meal_name}"):
                st.rerun()

    st.markdown("<hr style='border:none; border-top:1px solid #2d524a; margin: 12px 0;'>", unsafe_allow_html=True)
    st.markdown("<p style='font-size:12px; color:#8fbc8f; margin-bottom:8px;'>Or use laptop webcam / local upload:</p>", unsafe_allow_html=True)

    # --- Camera + Upload side by side ---
    cam_col, upload_col = st.columns(2)
    with cam_col:
        camera_photo = st.camera_input(
            "📷 Laptop Webcam",
            key=f"cam_{meal_name}",
            help="Take photo using your laptop webcam"
        )
    with upload_col:
        uploaded_photo = st.file_uploader(
            "📁 Upload File",
            type=["jpg", "jpeg", "png", "webp", "heic", "bmp"],
            key=f"upload_{meal_name}",
            help="Upload from computer files"
        )

    # Pick whichever photo is available (camera takes priority)
    photo = camera_photo or uploaded_photo

    if photo is not None:
        # Show preview
        try:
            from PIL import Image as PILImage
            preview_img = PILImage.open(photo)
            photo.seek(0)  # Reset after preview read
            st.image(preview_img, caption="Food photo preview", width=300)
        except Exception:
            st.info("Photo loaded (preview not available for this format)")

        # Analyze button
        if st.button(f"🔍 Analyze {meal_name} Photo", key=f"analyze_btn_{meal_name}", type="primary"):
            with st.spinner("🧠 AI is analyzing your food..."):
                photo.seek(0)
                result = _analyze_photo(photo, food_list, get_food_info_fn)
                st.session_state[result_key] = result
                st.session_state.pop(f"scan_edit_{meal_name}", None)
                # Reset accepted state when re-analyzing
                st.session_state[accepted_key] = False

    # --- Show Results ---
    result = st.session_state.get(result_key)

    if result is None:
        st.markdown(
            '<p style="color:#6a8a7a; font-size:13px; text-align:center; padding:20px;">'
            '📸 Take or upload a food photo, then click Analyze</p>',
            unsafe_allow_html=True
        )
        return 0.0

    if isinstance(result, str):
        # Error message
        st.error(result)
        return 0.0

    # --- Detection successful: show editable results ---
    fv = _load_food_vision()
    meal_items = fv.detection_to_meal_items(result)

    if not meal_items:
        st.warning("No food items detected. Try a clearer photo or switch to Manual entry.")
        return 0.0

    # Image compression info
    meta = result.get("image_meta", {})
    tokens = result.get("tokens", {})
    st.caption(
        f"📊 Image: {meta.get('original_kb', '?')} KB → {meta.get('compressed_kb', '?')} KB | "
        f"Tokens: {tokens.get('total', '?')} | "
        f"Cuisine: {result.get('cuisine', 'N/A')}"
    )

    # --- Nutritional Summary Card ---
    total_carbs = result.get("total_carbs", 0)
    total_cal = result.get("total_calories", 0)
    total_protein = sum(
        (it.get("macros", {}).get("protein_g") or 0) for it in meal_items
    )
    total_fat = sum(
        (it.get("macros", {}).get("fat_g") or 0) for it in meal_items
    )

    st.markdown(f"""
    <div class="scan-summary">
        <span style="margin-right:24px;">🍽️ <b>{len(meal_items)} items detected</b></span>
        <span style="margin-right:24px;">🔥 Calories: <b>{total_cal:.0f} kcal</b></span>
        <span style="margin-right:24px;">🌾 Carbs: <b style="color:#68d391;">{total_carbs:.0f}g</b></span>
        <span style="margin-right:24px;">🥩 Protein: <b>{total_protein:.0f}g</b></span>
        <span>🧈 Fat: <b>{total_fat:.0f}g</b></span>
    </div>
    """, unsafe_allow_html=True)

    # --- Editable item table ---
    # Store editable values in session state with stable unique item IDs
    edit_key = f"scan_edit_{meal_name}"
    next_uid_key = f"scan_next_uid_{meal_name}"
    if edit_key not in st.session_state:
        base_uid = st.session_state.get(next_uid_key, 0)
        st.session_state[edit_key] = [
            {
                "uid": base_uid + idx,
                "food_name": it["food_name"],
                "qty": it["quantity"],
                "carbs_per_unit": it["carbs_per_unit"],
                "unit": it["unit"],
                "badge": it["confidence_badge"],
                "detected_as": it["detected_as"],
            }
            for idx, it in enumerate(meal_items)
        ]
        st.session_state[next_uid_key] = base_uid + len(meal_items)

    # Table header
    h1, h2, h3, h4, h5, h6 = st.columns([2.5, 0.8, 1.0, 1.0, 0.8, 0.5])
    with h1:
        st.markdown('<p class="input-label">Detected Food</p>', unsafe_allow_html=True)
    with h2:
        st.markdown('<p class="input-label">Qty</p>', unsafe_allow_html=True)
    with h3:
        st.markdown('<p class="input-label">Carbs/Unit (g)</p>', unsafe_allow_html=True)
    with h4:
        st.markdown('<p class="input-label">Source</p>', unsafe_allow_html=True)
    with h5:
        st.markdown('<p class="input-label">Subtotal</p>', unsafe_allow_html=True)
    with h6:
        st.markdown('<p class="input-label"></p>', unsafe_allow_html=True)

    edited_items = st.session_state[edit_key]
    items_to_remove = []
    recalc_total = 0.0

    for i, ed_item in enumerate(edited_items):
        uid = ed_item.get("uid", i)
        c1, c2, c3, c4, c5, c6 = st.columns([2.5, 0.8, 1.0, 1.0, 0.8, 0.5])

        with c1:
            new_name = st.text_input(
                f"Name {uid}",
                value=ed_item["food_name"],
                key=f"scan_name_{meal_name}_{uid}",
                label_visibility="collapsed",
                help=f"AI detected: {ed_item['detected_as']}"
            )
            ed_item["food_name"] = new_name

        with c2:
            new_qty = st.number_input(
                f"Qty {uid}",
                min_value=0.0, max_value=50.0, step=0.5,
                value=float(ed_item["qty"]),
                key=f"scan_qty_{meal_name}_{uid}",
                label_visibility="collapsed"
            )
            ed_item["qty"] = new_qty

        with c3:
            new_carbs = st.number_input(
                f"Carbs {uid}",
                min_value=0.0, max_value=500.0, step=1.0,
                value=float(ed_item["carbs_per_unit"]),
                key=f"scan_carbs_{meal_name}_{uid}",
                label_visibility="collapsed"
            )
            ed_item["carbs_per_unit"] = new_carbs

        with c4:
            badge = ed_item["badge"]
            if "Local" in badge:
                cls = "badge-local"
            elif "INDB" in badge:
                cls = "badge-indb"
            else:
                cls = "badge-ai"
            st.markdown(
                f'<span class="scan-badge {cls}">{badge}</span>',
                unsafe_allow_html=True
            )

        subtotal = round(new_qty * new_carbs, 1)
        recalc_total += subtotal

        with c5:
            st.markdown(
                f'<div style="padding-top:8px;font-weight:600;color:#68d391;font-size:13px;">'
                f'{subtotal:.0f}g</div>',
                unsafe_allow_html=True
            )

        with c6:
            if st.button("🗑️", key=f"scan_del_{meal_name}_{uid}", help="Remove item"):
                items_to_remove.append((i, uid))

    # Remove items
    if items_to_remove:
        for idx, uid in sorted(items_to_remove, key=lambda x: x[0], reverse=True):
            edited_items.pop(idx)
            for k_prefix in ("scan_name", "scan_qty", "scan_carbs"):
                st.session_state.pop(f"{k_prefix}_{meal_name}_{uid}", None)
        st.session_state[edit_key] = edited_items
        st.rerun()

    if not edited_items:
        st.info("All detected items removed. Click Re-scan or switch to Manual Entry.")

    # --- Accept / Use Items Button ---
    st.markdown(f"""
    <div style="text-align:center; margin:12px 0 4px 0;">
        <span style="color:#68d391; font-size:16px; font-weight:600;">
            Total Detected Carbs: {recalc_total:.0f}g
        </span>
    </div>
    """, unsafe_allow_html=True)

    btn_col1, btn_col2 = st.columns(2)
    with btn_col1:
        if st.button(
            f"✅ Use These Items for {meal_name}",
            key=f"accept_scan_{meal_name}",
            type="primary",
            use_container_width=True
        ):
            st.session_state[accepted_key] = True
            # Store the accepted carbs total
            st.session_state[f"scan_total_carbs_{meal_name}"] = recalc_total
            # Also populate the manual entry items from scan
            _populate_manual_from_scan(meal_name, edited_items, food_list, get_food_info_fn, food_options)
            st.rerun()

    with btn_col2:
        if st.button(
            f"🔄 Re-scan {meal_name}",
            key=f"rescan_{meal_name}",
            use_container_width=True
        ):
            st.session_state.pop(result_key, None)
            st.session_state.pop(edit_key, None)
            st.session_state[accepted_key] = False
            st.rerun()

    if st.session_state.get(accepted_key, False):
        st.success(f"✅ {meal_name} items accepted! Total: {recalc_total:.0f}g carbs")

    return recalc_total


def _populate_manual_from_scan(meal_name, scan_items, food_list, get_food_info_fn, food_options):
    """Populate the manual entry tab's session state from scan results."""
    items_key = f'meal_items_{meal_name}'
    next_id_key = f'meal_next_id_{meal_name}'

    new_ids = []
    next_id = st.session_state.get(next_id_key, 0)

    for scan_item in scan_items:
        item_id = next_id
        new_ids.append(item_id)
        next_id += 1

        # Try to find the food in the local database
        local_name = None
        if food_list:
            from rapidfuzz import process as rfp, fuzz as rfz
            match = rfp.extractOne(
                scan_item["food_name"].lower(),
                [f.lower() for f in food_list],
                scorer=rfz.token_set_ratio,
                score_cutoff=70
            )
            if match:
                local_name = food_list[match[2]]

        qty_val = float(scan_item.get("qty", 1.0))
        carbs_val = float(scan_item.get("carbs_per_unit", 0.0))

        if local_name:
            # Use the local DB entry
            st.session_state[f'{meal_name}_{item_id}_food'] = local_name
            f_info = get_food_info_fn(local_name) if get_food_info_fn else None
            unit_val = f_info['default_unit'] if f_info else scan_item.get("unit", "piece")
            # If carbs was not set, fallback to f_info
            if carbs_val <= 0 and f_info:
                carbs_val = float(f_info['carbs_per_unit'])

            st.session_state[f'{meal_name}_{item_id}_unit'] = unit_val
            st.session_state[f'{meal_name}_{item_id}_qty'] = qty_val
            st.session_state[f'{meal_name}_{item_id}_rate'] = carbs_val
            st.session_state[f'{meal_name}_{item_id}_prev_food'] = local_name
        else:
            # Use custom entry with detected carbs
            st.session_state[f'{meal_name}_{item_id}_food'] = food_options[0]  # "-- Custom --"
            st.session_state[f'{meal_name}_{item_id}_unit'] = scan_item.get("unit", "grams")
            st.session_state[f'{meal_name}_{item_id}_qty'] = qty_val
            st.session_state[f'{meal_name}_{item_id}_rate'] = carbs_val
            st.session_state[f'{meal_name}_{item_id}_prev_food'] = food_options[0]

    st.session_state[items_key] = new_ids
    st.session_state[next_id_key] = next_id
    st.session_state[f'{meal_name}_last_calc_carbs'] = -1


def create_sim_args(patient_id, meal_amounts, meal_times_minutes, duration_hours=30.0, meal_variance_pct=0.0):
    """Create args namespace for simulation."""
    class Args:
        pass

    args = Args()
    args.agent = 'g2p2c'
    args.patient_id = patient_id
    args.sensor = 'GuardianRT'
    args.pump = 'Insulet'
    args.action_type = 'exponential'
    args.action_scale = 5
    args.insulin_max = 5
    args.insulin_min = 0
    args.glucose_max = 600
    args.glucose_min = 39
    args.t_meal = 20
    args.n_features = 2
    args.n_handcrafted_features = 1
    args.use_handcraft = 0
    args.feature_history = 12
    args.calibration = 12
    args.n_action = 1
    args.n_hidden = 16
    args.n_rnn_layers = 1
    args.rnn_directions = 1
    args.bidirectional = False
    args.max_epi_length = 288 * 10
    args.max_test_epi_len = max(288, int(duration_hours * 60 / 5) + 36)
    args.n_step = 256
    args.return_type = 'average'
    args.gamma = 1
    args.lambda_ = 1
    args.entropy_coef = 0.001
    args.grad_clip = 20
    args.eps_clip = 0.1
    args.target_kl = 0.01
    args.normalize_reward = True
    args.shuffle_rollout = True
    args.n_training_workers = 2
    args.n_testing_workers = 2
    args.n_pi_epochs = 5
    args.n_vf_epochs = 5
    args.pi_lr = 3e-4
    args.vf_lr = 3e-4
    args.batch_size = 1024
    args.aux_mode = 'dual'
    args.aux_lr = 3e-4
    args.aux_buffer_max = 1000
    args.aux_frequency = 1
    args.aux_vf_coef = 0.01
    args.aux_pi_coef = 0.01
    args.aux_batch_size = 1024
    args.n_aux_epochs = 5
    args.use_planning = 'yes'
    args.planning_n_step = 6
    args.n_planning_simulations = 50
    args.plan_batch_size = 1024
    args.n_plan_epochs = 1
    args.planning_lr = 3e-4
    args.verbose = False
    args.debug = 0
    args.seed = 0
    args.kl = 1
    args.expert_bolus = False
    args.expert_cf = False
    args.use_meal_announcement = False
    args.use_carb_announcement = False
    args.use_tod_announcement = False
    args.target_glucose = 140
    args.use_bolus = True
    args.use_cf = False
    args.glucose_cf_target = 150
    args.carb_estimation_method = 'real'
    args.bgp_pred_mode = False
    args.n_bgp_steps = 0
    args.pretrain_period = 5760
    args.sample_size = 1000
    args.sac_v2 = False
    args.discrete_actions = False
    args.noise_model = 'normal_dist'
    args.noise_application = 1
    args.noise_std = 0.2
    args.soft_tau = 0.005
    args.mu_penalty = 1
    args.action_penalty_limit = 0
    args.action_penalty_coef = 0.1
    args.replay_buffer_type = 'random'
    args.replay_buffer_alpha = 0.6
    args.replay_buffer_beta = 0.4
    args.replay_buffer_temporal_decay = 1
    args.target_action_std = 0.2
    args.target_action_lim = 0.5

    # Meal configuration - deterministic or ±variation% uniform random
    # RandomScenario samples uniform(mbar - 3*msd, mbar + 3*msd), so msd = (mbar * pct/100) / 3
    # meal_amounts = [breakfast_carbs, snack1, lunch_carbs, snack2, dinner_carbs, snack3]
    args.meal_amount = meal_amounts
    args.meal_time = meal_times_minutes
    if meal_variance_pct and meal_variance_pct > 0:
        frac = float(meal_variance_pct) / 100.0
        args.meal_variance = [
            max((amt * frac) / 3.0, 1e-8) if amt > 0 else 1e-8
            for amt in meal_amounts
        ]
    else:
        args.meal_variance = [1e-8, 1e-8, 1e-8, 1e-8, 1e-8, 1e-8]
    args.time_variance = [1e-8, 1e-8, 1e-8, 1e-8, 1e-8, 1e-8]
    args.meal_prob = [1 if meal_amounts[0] > 0 else -1, -1,
                      1 if meal_amounts[2] > 0 else -1, -1,
                      1 if meal_amounts[4] > 0 else -1, -1]

    import tempfile
    args.experiment_dir = tempfile.gettempdir()
    args.folder_id = 'simulation'
    args.main_dir = MAIN_PATH

    return args


@st.cache_resource(show_spinner=False)
def load_model(actor_path, critic_path, _args, device='cpu'):
    """Load and cache trained G2P2C model."""
    import torch
    from agents.g2p2c.models import ActorCritic
    policy = ActorCritic(_args, load=True, actor_path=actor_path,
                         critic_path=critic_path, device=device)
    policy.to(device)
    policy.eval()
    return policy


def run_simulation(policy, args, device='cpu', seed=100, duration_hours=30.0, auto_extend_recovery=False):
    """Run a multi-hour simulation (default 30h) and collect data."""
    import tempfile
    mpl_dir = os.path.join(tempfile.gettempdir(), 'g2p2c_mplconfig')
    os.makedirs(mpl_dir, exist_ok=True)
    os.environ.setdefault('MPLCONFIGDIR', mpl_dir)

    from gym.envs.registration import registry as _gym_registry
    if 'simglucose' not in sys.modules and 'simglucose-v0' in _gym_registry.env_specs:
        _gym_registry.env_specs.pop('simglucose-v0', None)

    import torch
    from utils.core import get_env, custom_reward
    from utils.pumpAction import Pump
    from utils.statespace import StateSpace

    patients = (
        [f'adolescent#0{str(i).zfill(2)}' for i in range(1, 11)] +
        [f'child#0{str(i).zfill(2)}' for i in range(1, 11)] +
        [f'adult#0{str(i).zfill(2)}' for i in range(1, 11)]
    )
    patient_name = patients[args.patient_id]
    # Use unique env_id each run to avoid "Cannot re-register" error
    unique_id = uuid.uuid4().hex[:8]
    env_id = f'simglucose-sim-{seed}-{unique_id}-v0'

    env = get_env(args, patient_name=patient_name, env_id=env_id,
                  custom_reward=custom_reward, seed=seed)

    state_space = StateSpace(args)
    pump = Pump(args, patient_name=patient_name)
    std_basal = pump.get_basal()

    # Reset environment
    init_state = env.reset()
    cur_state, feat = state_space.update(cgm=init_state.CGM, ins=0, meal=0)
    pump.calibrate(init_state)

    # Calibration period
    for t in range(args.calibration):
        state, reward, is_done, info = env.step(std_basal)
        cur_state, feat = state_space.update(
            cgm=state.CGM, ins=std_basal,
            meal=info['remaining_time'], hour=t,
            meal_type=info['meal_type']
        )

    # Calculate steps based on duration (5-min intervals)
    target_steps = int(duration_hours * 60 / 5)
    max_steps = 432  # Cap auto-extension at 36 hours maximum

    glucose_data = []
    insulin_data = []
    meal_data = []
    time_data = []

    step = 0
    while step < target_steps or (auto_extend_recovery and step < max_steps):
        with torch.no_grad():
            policy_step = policy.get_action(cur_state, feat)

        selected_action = policy_step['action'][0]
        rl_action, pump_action = pump.action(
            agent_action=selected_action,
            prev_state=init_state, prev_info=None
        )

        state, _reward, is_done, info = env.step(pump_action)

        # Time of day calculation (simulation starts at 23:00 + calibration 1h -> 00:00 midnight)
        total_minutes_from_23 = (args.calibration + step) * 5
        total_clock_minutes = 23 * 60 + total_minutes_from_23
        clock_minutes = total_clock_minutes % (24 * 60)
        hours = clock_minutes // 60
        mins = clock_minutes % 60
        day_offset = total_clock_minutes // (24 * 60)

        if day_offset >= 2:
            time_str = f"{hours:02d}:{mins:02d} (+1d)"
        else:
            time_str = f"{hours:02d}:{mins:02d}"

        # Collect data
        glucose_data.append(state.CGM)
        insulin_data.append(pump_action)
        meal_carbs = info['meal'] * info['sample_time']
        meal_data.append(meal_carbs)
        time_data.append(time_str)

        # Update state
        cur_state, feat = state_space.update(
            cgm=state.CGM, ins=pump_action,
            meal=info['remaining_time'], hour=(step + 1),
            meal_type=info['meal_type'], carbs=info.get('future_carb', 0)
        )

        step += 1

        # If in auto-extend mode and past baseline target:
        if auto_extend_recovery and step >= target_steps:
            # Stop once dinner glucose has recovered to normal range for at least 3 steps (15 mins)
            if len(glucose_data) >= 3 and all(g <= 180 for g in glucose_data[-3:]):
                break

    delivered_meals = [
        {"time": t_str, "carbs": round(float(c), 1)}
        for t_str, c in zip(time_data, meal_data)
        if c > 0
    ]

    return {
        'glucose': glucose_data,
        'insulin': insulin_data,
        'meals': meal_data,
        'time': time_data,
        'delivered_meals': delivered_meals,
    }


def compute_clinical_metrics(glucose_data):
    """Compute clinical glycemic control metrics from a glucose trace."""
    bg = np.array(glucose_data, dtype=np.float64)
    total = len(bg)

    if total == 0:
        return {}

    mean_bg = float(np.mean(bg))
    std_bg = float(np.std(bg))
    cv = (std_bg / mean_bg * 100.0) if mean_bg > 0 else 0.0

    # Time in / above / below ranges (%)
    tir = float(np.sum((bg >= 70) & (bg <= 180)) / total * 100.0)
    tar = float(np.sum(bg > 180) / total * 100.0)
    tbr = float(np.sum(bg < 70) / total * 100.0)
    tar_l1 = float(np.sum((bg > 180) & (bg <= 250)) / total * 100.0)
    tar_l2 = float(np.sum(bg > 250) / total * 100.0)
    tbr_l1 = float(np.sum((bg >= 54) & (bg < 70)) / total * 100.0)
    tbr_l2 = float(np.sum(bg < 54) / total * 100.0)

    # Risk indices (Kovatchev)
    LBGI, HBGI, RI = _compute_risk_index(glucose_data)

    return {
        'Mean Blood Glucose': f'{mean_bg:.2f} mg/dL',
        'Time In Range': f'{tir:.2f}%',
        'TAR': f'{tar:.2f}%',
        'TBR': f'{tbr:.2f}%',
        'CV': f'{cv:.2f}%',
        'TAR Level 2': f'{tar_l2:.2f}%',
        'TAR Level 1': f'{tar_l1:.2f}%',
        'TBR Level 1': f'{tbr_l1:.2f}%',
        'TBR Level 2': f'{tbr_l2:.2f}%',
        'Risk Index': f'{RI:.2f}',
        'LBGI': f'{LBGI:.2f}',
        'HBGI': f'{HBGI:.2f}',
        'numeric': {
            'mean_bg': round(mean_bg, 2),
            'tir': round(tir, 2),
            'tar': round(tar, 2),
            'tbr': round(tbr, 2),
            'cv': round(cv, 2),
            'lbgi': round(LBGI, 2),
            'hbgi': round(HBGI, 2),
            'ri': round(RI, 2),
            'tar_l1': round(tar_l1, 2),
            'tar_l2': round(tar_l2, 2),
            'tbr_l1': round(tbr_l1, 2),
            'tbr_l2': round(tbr_l2, 2),
        },
    }


def compute_meal_recovery_times(sim_data, meal_config):
    """
    For each meal, find:
    - The time glucose first exceeded 180 mg/dL after the meal
    - The time glucose returned to the 70-180 mg/dL normal range
    - The recovery duration in minutes and clock time
    Returns a list of dicts with meal name, peak glucose, and recovery info.
    """
    glucose = np.array(sim_data['glucose'])
    time_labels = sim_data['time']
    n = len(glucose)

    recovery_results = []

    for meal_name, config in meal_config.items():
        meal_time_minutes = config['time_minutes']

        # Determine meal step on Day 1 (5 min steps from midnight)
        expected_step = int(meal_time_minutes // 5)
        meal_step = min(expected_step, min(287, n - 1))

        if meal_step >= n:
            recovery_results.append({
                'meal': meal_name,
                'carbs': config['carbs'],
                'meal_time': f"{meal_time_minutes // 60:02d}:{meal_time_minutes % 60:02d}",
                'peak_glucose': 'N/A',
                'recovery_time': 'Never left range',
                'recovery_minutes': 0,
                'total_from_meal_mins': 0,
            })
            continue

        # Search window for peak: from meal time to meal + 6 hours (72 steps)
        search_end = min(meal_step + 72, n)
        window = glucose[meal_step:search_end]

        if len(window) == 0:
            continue

        peak_glucose = float(np.max(window))
        peak_step = meal_step + int(np.argmax(window))

        # Check if glucose ever went above 180 after this meal
        if peak_glucose <= 180:
            recovery_results.append({
                'meal': meal_name,
                'carbs': config['carbs'],
                'meal_time': f"{meal_time_minutes // 60:02d}:{meal_time_minutes % 60:02d}",
                'peak_glucose': f'{peak_glucose:.0f} mg/dL',
                'recovery_time': 'Stayed in range ✅',
                'recovery_minutes': 0,
                'total_from_meal_mins': 0,
            })
            continue

        # Find when glucose first exceeds 180 after the meal
        exit_step = None
        for i in range(meal_step, min(peak_step + 12, n)):
            if glucose[i] > 180:
                exit_step = i
                break
        if exit_step is None:
            exit_step = meal_step

        # Find when glucose returns to <= 180 after the peak (search all the way to end of simulation)
        recovery_step = None
        for i in range(peak_step, n):
            if glucose[i] <= 180:
                recovery_step = i
                break

        if recovery_step is not None:
            recovery_mins = (recovery_step - exit_step) * 5
            total_from_meal = (recovery_step - meal_step) * 5
            recovery_time_str = time_labels[recovery_step] if recovery_step < len(time_labels) else 'N/A'
            recovery_results.append({
                'meal': meal_name,
                'carbs': config['carbs'],
                'meal_time': f"{meal_time_minutes // 60:02d}:{meal_time_minutes % 60:02d}",
                'peak_glucose': f'{peak_glucose:.0f} mg/dL',
                'recovery_time': f'{recovery_mins} min (at {recovery_time_str})',
                'recovery_minutes': recovery_mins,
                'total_from_meal_mins': total_from_meal,
            })
        else:
            current_g = glucose[-1]
            trend_str = " (trending down 📉)" if current_g < peak_glucose else ""
            recovery_results.append({
                'meal': meal_name,
                'carbs': config['carbs'],
                'meal_time': f"{meal_time_minutes // 60:02d}:{meal_time_minutes % 60:02d}",
                'peak_glucose': f'{peak_glucose:.0f} mg/dL',
                'recovery_time': f'Stabilizing: {current_g:.0f} mg/dL{trend_str}',
                'recovery_minutes': -1,
                'total_from_meal_mins': (n - meal_step) * 5,
            })

    return recovery_results


def create_simulation_chart(sim_data):
    """Create the glucose + insulin chart matching the reference design."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    glucose = sim_data['glucose']
    insulin = sim_data['insulin']
    meals = sim_data['meals']
    time_labels = sim_data['time']

    # Create time axis (minutes from midnight)
    n = len(glucose)
    time_minutes = [i * 5 for i in range(n)]
    time_datetime = [datetime(2024, 1, 1) + timedelta(minutes=m) for m in time_minutes]

    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        row_heights=[0.7, 0.3],
        subplot_titles=None
    )

    # --- Glucose Trace (Top) ---
    # Target range band (70-180)
    fig.add_trace(go.Scatter(
        x=time_datetime, y=[180] * n,
        fill=None, mode='lines',
        line=dict(color='rgba(0,0,0,0)'),
        showlegend=False, hoverinfo='skip'
    ), row=1, col=1)

    fig.add_trace(go.Scatter(
        x=time_datetime, y=[70] * n,
        fill='tonexty',
        mode='lines',
        line=dict(color='rgba(0,0,0,0)'),
        fillcolor='rgba(76, 175, 80, 0.08)',
        name='TIR 70-180 mg/dL',
        showlegend=True
    ), row=1, col=1)

    # Boundary lines at 70 and 180
    fig.add_trace(go.Scatter(
        x=time_datetime, y=[70] * n,
        mode='lines',
        line=dict(color='#ff6b6b', width=1, dash='dot'),
        showlegend=False, hoverinfo='skip'
    ), row=1, col=1)

    fig.add_trace(go.Scatter(
        x=time_datetime, y=[180] * n,
        mode='lines',
        line=dict(color='#ff6b6b', width=1, dash='dot'),
        showlegend=False, hoverinfo='skip'
    ), row=1, col=1)

    # Glucose line
    fig.add_trace(go.Scatter(
        x=time_datetime, y=glucose,
        mode='lines',
        name='Glucose (mg/dL) / Sensor: Guardian RT',
        line=dict(color='#00d4ff', width=2.5),
        hovertemplate='%{y:.1f} mg/dL<extra></extra>'
    ), row=1, col=1)

    # Meal markers (red dashed vertical lines + labels)
    for i, (carb, t) in enumerate(zip(meals, time_datetime)):
        if carb > 0:
            # Vertical dashed line
            fig.add_vline(
                x=t, row=1, col=1,
                line=dict(color='#ff6b6b', width=1.5, dash='dash'),
            )
            # Carb label annotation
            fig.add_annotation(
                x=t, y=520,
                text=f"<b>{carb:.0f} g</b>",
                showarrow=False,
                font=dict(color='#ff6b6b', size=13),
                bgcolor='rgba(255, 107, 107, 0.15)',
                bordercolor='#ff6b6b',
                borderwidth=1,
                borderpad=4,
                row=1, col=1
            )

    # Midnight Day 2 marker if simulation extends beyond 24h
    if n > 288:
        midnight_dt = datetime(2024, 1, 2, 0, 0)
        fig.add_vline(
            x=midnight_dt, row=1, col=1,
            line=dict(color='rgba(255, 255, 255, 0.35)', width=1.5, dash='dashdot'),
        )
        fig.add_annotation(
            x=midnight_dt, y=570,
            text="<b>🌙 Next Day (+1d)</b>",
            showarrow=False,
            font=dict(color='#a0d8b0', size=11),
            bgcolor='rgba(26, 47, 42, 0.85)',
            bordercolor='#2d524a',
            borderwidth=1,
            borderpad=3,
            row=1, col=1
        )

    # --- Insulin Bars (Bottom) ---
    fig.add_trace(go.Bar(
        x=time_datetime, y=insulin,
        name='Insulin (U/min) / Pump: Insulet',
        marker_color='rgba(100, 120, 180, 0.7)',
        hovertemplate='%{y:.4f} U/min<extra></extra>'
    ), row=2, col=1)

    # Grid lines at key glucose levels
    for level in [70, 180, 250, 300, 400, 600]:
        fig.add_hline(
            y=level, row=1, col=1,
            line=dict(color='rgba(255,255,255,0.1)', width=0.5, dash='dot')
        )

    # Layout
    fig.update_layout(
        height=550,
        plot_bgcolor='#1a2f2a',
        paper_bgcolor='#1a2f2a',
        font=dict(color='#e0e0e0', size=12),
        margin=dict(l=60, r=20, t=30, b=40),
        legend=dict(
            orientation='h',
            yanchor='top',
            y=-0.15,
            xanchor='center',
            x=0.5,
            bgcolor='rgba(0,0,0,0)',
            font=dict(size=11, color='#e0e0e0')
        ),
        hovermode='x unified'
    )

    # Y-axis for glucose
    fig.update_yaxes(
        title_text='<b>Glucose (mg/dL)</b>',
        title_font=dict(color='#ff6b6b', size=13),
        range=[0, 620],
        tickvals=[70, 180, 250, 300, 400, 600],
        gridcolor='rgba(255,255,255,0.05)',
        row=1, col=1
    )

    # Y-axis for insulin
    fig.update_yaxes(
        title_text='<b>Insulin (U/min)</b>',
        title_font=dict(color='#00d4ff', size=13),
        gridcolor='rgba(255,255,255,0.05)',
        row=2, col=1
    )

    # X-axis
    fig.update_xaxes(
        tickformat='%H:%M',
        dtick=3 * 3600000,  # every 3 hours
        gridcolor='rgba(255,255,255,0.05)',
        hoverformat='%H:%M (%a)',
        row=2, col=1
    )

    return fig


# ============================================================
# MAIN APP
# ============================================================

def main():
    # --- Check for Mobile Snap Mode via Query Params ---
    params = st.query_params
    if params.get("mobile") in ("1", "true", "True") or params.get("snap"):
        target_meal = params.get("meal") or params.get("snap") or "Breakfast"
        render_mobile_capture_page(target_meal)
        return

    # --- Header ---
    st.markdown("""
    <div class="sim-header">
        <h2>🩺 SIMULATION CONSOLE</h2>
    </div>
    """, unsafe_allow_html=True)

    # --- Check for available patients ---
    available_patients = get_available_patients()

    if not available_patients:
        st.error("""
        **No trained weights found!**

        Please place trained weights in the `trained_weights/` folder:
        ```
        trained_weights/
          g2p2c_adult_001_Actor.pth
          g2p2c_adult_001_Critic.pth
        ```

        Train models using `kaggle_train_g2p2c.py` on Kaggle first.
        """)
        st.stop()

    def _apply_scenario_preset():
        preset = st.session_state.get('scenario_preset', '')
        if preset.startswith('Report:'):
            preset_meals = {
                'Breakfast': (60.0, '07:30'),
                'Lunch': (50.0, '14:00'),
                'Dinner': (70.0, '20:00'),
            }
            for m_name, (m_carbs, m_time_str) in preset_meals.items():
                st.session_state[f'meal_items_{m_name}'] = [0]
                st.session_state[f'meal_next_id_{m_name}'] = 1
                st.session_state[f'{m_name}_0_food'] = '-- Custom (enter carbs manually) --'
                st.session_state[f'{m_name}_0_prev_food'] = '-- Custom (enter carbs manually) --'
                st.session_state[f'{m_name}_0_unit'] = 'grams'
                st.session_state[f'{m_name}_0_qty'] = 1.0
                st.session_state[f'{m_name}_0_rate'] = m_carbs
                st.session_state[f'{m_name}_carbs'] = int(m_carbs)
                st.session_state[f'{m_name}_last_calc_carbs'] = int(m_carbs)
                st.session_state[f'{m_name}_time'] = datetime.strptime(m_time_str, '%H:%M').time()
            st.session_state['horizon_choice'] = '30 Hours (+6h Post-Dinner) [Recommended]'
            st.session_state['meal_variation_pct'] = 25 if 'Variation' in preset else 0

    # --- Control Panel ---
    col1, col2, col3, col4 = st.columns([1, 1, 1.2, 1.5])

    with col1:
        st.markdown('<p class="input-label">Cohort</p>', unsafe_allow_html=True)
        cohort = st.selectbox('Cohort', ['Adult'], label_visibility='collapsed')

    with col2:
        st.markdown('<p class="input-label">Subject</p>', unsafe_allow_html=True)
        patient_labels = [p['label'] for p in available_patients]
        selected_label = st.selectbox('Subject', patient_labels, label_visibility='collapsed')
        selected_patient = next(p for p in available_patients if p['label'] == selected_label)

    with col3:
        st.markdown('<p class="input-label">Controller</p>', unsafe_allow_html=True)
        controller = st.selectbox('Controller', ['🤖 G2P2C (AI)'], label_visibility='collapsed')

    with col4:
        st.markdown('<p class="input-label">Simulation Horizon ⏱️</p>', unsafe_allow_html=True)
        horizon_options = [
            '30 Hours (+6h Post-Dinner) [Recommended]',
            '28 Hours (+4h Post-Dinner)',
            '32 Hours (+8h Post-Dinner)',
            'Auto-Extend (Until Full Recovery)',
            '24 Hours (Standard Day)',
        ]
        if 'horizon_choice' not in st.session_state:
            st.session_state['horizon_choice'] = horizon_options[0]
        horizon_choice = st.selectbox(
            'Simulation Horizon',
            horizon_options,
            key='horizon_choice',
            label_visibility='collapsed',
            help='Extends simulation past midnight into the next morning so dinners have enough time to balance and return to target range (70-180 mg/dL).'
        )

    # --- Scenario Preset & Meal Variation Controls ---
    sc_col1, sc_col2, sc_col3 = st.columns([2.2, 1.0, 0.8])
    with sc_col1:
        st.markdown('<p class="input-label">Scenario Preset</p>', unsafe_allow_html=True)
        preset_options = [
            'Custom Meal Protocol',
            'Report: Normal Meal (30h | B:60g@07:30, L:50g@14:00, D:70g@20:00)',
            'Report: Meal Variation ±25% (30h | B:60g@07:30, L:50g@14:00, D:70g@20:00)',
        ]
        scenario_preset = st.selectbox(
            'Scenario Preset',
            preset_options,
            key='scenario_preset',
            on_change=_apply_scenario_preset,
            label_visibility='collapsed',
        )
    with sc_col2:
        st.markdown('<p class="input-label">Random Meal Variation (±%)</p>', unsafe_allow_html=True)
        if 'meal_variation_pct' not in st.session_state:
            st.session_state['meal_variation_pct'] = 0
        meal_variation_pct = st.number_input(
            'Meal Variation (%)',
            min_value=0, max_value=50, step=5,
            key='meal_variation_pct',
            label_visibility='collapsed',
            help='0% = exact meal carbs; 25% = ±25% random uniform variation per meal.'
        )
    with sc_col3:
        st.markdown('<p class="input-label">Random Seed</p>', unsafe_allow_html=True)
        sim_seed = st.number_input(
            'Random Seed',
            min_value=0, max_value=100000, step=1,
            value=42,
            key='sim_seed',
            label_visibility='collapsed',
            help='Controls patient initialization and ±% random meal variation.'
        )

    # --- Meal Protocol with Food Selection ---
    st.markdown('<p class="section-header">Meal protocol</p>', unsafe_allow_html=True)

    # Import food database
    food_list = _get_cached_food_list()
    if food_list:
        from food_database import get_food_info
        has_food_db = True
    else:
        get_food_info = None
        has_food_db = False

    # Check food vision availability
    has_vision = _load_food_vision() is not None and _has_groq_key()

    meal_config = {}
    meals = [
        ('Breakfast', '08:00', 'Apple'),
        ('Lunch', '13:00', 'Roti/Chapati'),
        ('Dinner', '20:00', 'Plain Cooked Rice'),
    ]

    food_options = ['-- Custom (enter carbs manually) --'] + food_list if has_food_db else ['-- Custom (enter carbs manually) --']

    for meal_name, default_time, initial_food in meals:
        st.markdown('<div class="sim-card">', unsafe_allow_html=True)
        st.markdown(f'<p class="meal-label"><b>{meal_name}</b></p>', unsafe_allow_html=True)

        # --- Create tabs: Manual Entry | Scan Photo ---
        if has_vision:
            tab_manual, tab_scan = st.tabs(["📝 Manual Entry", "📸 Scan Photo"])
        else:
            tab_manual = st.container()
            tab_scan = None

        # ===== SCAN PHOTO TAB =====
        scan_carbs = 0.0
        if tab_scan is not None:
            with tab_scan:
                get_info_fn = get_food_info if has_food_db else None
                scan_carbs = _render_scan_tab(
                    meal_name, food_list, get_info_fn, food_options
                )

        # ===== MANUAL ENTRY TAB =====
        with tab_manual:
            items_key = f'meal_items_{meal_name}'
            next_id_key = f'meal_next_id_{meal_name}'

            # Initialize item list for this meal if not already present
            if items_key not in st.session_state:
                st.session_state[items_key] = [0]
                st.session_state[next_id_key] = 1
                default_item_food = initial_food if initial_food in food_list else food_options[0]
                st.session_state[f'{meal_name}_0_food'] = default_item_food
                f_init = get_food_info(default_item_food) if has_food_db else None
                if f_init:
                    st.session_state[f'{meal_name}_0_unit'] = f_init['default_unit']
                    st.session_state[f'{meal_name}_0_qty'] = float(f_init['default_qty'])
                    st.session_state[f'{meal_name}_0_rate'] = float(f_init['carbs_per_unit'])
                    st.session_state[f'{meal_name}_0_prev_food'] = default_item_food
                else:
                    st.session_state[f'{meal_name}_0_unit'] = 'grams'
                    st.session_state[f'{meal_name}_0_qty'] = 1.0
                    st.session_state[f'{meal_name}_0_rate'] = 0.0
                    st.session_state[f'{meal_name}_0_prev_food'] = food_options[0]

            item_ids = list(st.session_state[items_key])
            meal_item_details = []
            item_to_remove = None
            total_meal_carbs = 0.0

            if has_food_db:
                # Header column titles
                h1, h2, h3, h4, h5, h6 = st.columns([2.8, 1.2, 0.9, 1.2, 0.9, 0.5])
                with h1:
                    st.markdown('<p class="input-label">Food Item</p>', unsafe_allow_html=True)
                with h2:
                    st.markdown('<p class="input-label">Unit</p>', unsafe_allow_html=True)
                with h3:
                    st.markdown('<p class="input-label">Qty</p>', unsafe_allow_html=True)
                with h4:
                    st.markdown('<p class="input-label">Carbs/Unit (g) ✏️</p>', unsafe_allow_html=True)
                with h5:
                    st.markdown('<p class="input-label">Carbs</p>', unsafe_allow_html=True)
                with h6:
                    st.write("")

                for item_id in item_ids:
                    food_key = f'{meal_name}_{item_id}_food'
                    unit_key = f'{meal_name}_{item_id}_unit'
                    qty_key = f'{meal_name}_{item_id}_qty'
                    rate_key = f'{meal_name}_{item_id}_rate'
                    prev_food_key = f'{meal_name}_{item_id}_prev_food'

                    # Sync defaults when food selection changes
                    current_food = st.session_state.get(food_key, food_options[0])
                    prev_food = st.session_state.get(prev_food_key)

                    if current_food != prev_food:
                        st.session_state[prev_food_key] = current_food
                        if current_food != '-- Custom (enter carbs manually) --':
                            f_info = get_food_info(current_food)
                            if f_info:
                                st.session_state[unit_key] = f_info['default_unit']
                                st.session_state[qty_key] = float(f_info['default_qty'])
                                st.session_state[rate_key] = float(f_info['carbs_per_unit'])
                        else:
                            st.session_state[unit_key] = 'grams'
                            st.session_state[qty_key] = 1.0
                            st.session_state[rate_key] = 0.0

                    c1, c2, c3, c4, c5, c6 = st.columns([2.8, 1.2, 0.9, 1.2, 0.9, 0.5])

                    with c1:
                        selected_food = st.selectbox(
                            f'{meal_name} Item {item_id}',
                            food_options,
                            key=food_key,
                            label_visibility='collapsed'
                        )

                    is_custom = (selected_food == '-- Custom (enter carbs manually) --')
                    food_info = get_food_info(selected_food) if not is_custom else None

                    with c2:
                        if food_info:
                            avail_units = list(food_info['available_units'].keys())
                            if st.session_state.get(unit_key) not in avail_units:
                                st.session_state[unit_key] = food_info['default_unit']
                            selected_unit = st.selectbox(
                                f'{meal_name} Unit {item_id}',
                                avail_units,
                                key=unit_key,
                                label_visibility='collapsed'
                            )
                        else:
                            selected_unit = 'grams'
                            st.markdown('<p style="color:#8fbc8f;font-size:12px;margin-top:8px;">grams</p>', unsafe_allow_html=True)

                    with c3:
                        default_qty = food_info['default_qty'] if food_info else 1.0
                        max_qty = 1000.0 if default_qty > 50 else 500.0
                        step_val = 5.0 if default_qty >= 50 else 0.5
                        quantity = st.number_input(
                            f'{meal_name} Qty {item_id}',
                            min_value=0.0, max_value=max_qty,
                            step=step_val,
                            key=qty_key,
                            label_visibility='collapsed'
                        )

                    with c4:
                        carb_rate = st.number_input(
                            f'{meal_name} Rate {item_id}',
                            min_value=0.0, max_value=500.0,
                            step=1.0,
                            key=rate_key,
                            help=f'Carbs per {food_info["default_unit"] if food_info else "unit"}. Edit if product nutrition differs!',
                            label_visibility='collapsed'
                        )

                    # Calculate item carbohydrates
                    if food_info:
                        conv = food_info['available_units'].get(selected_unit, 1.0)
                    else:
                        conv = 1.0
                    item_carbs = round(carb_rate * quantity * conv, 1)
                    total_meal_carbs += item_carbs

                    with c5:
                        st.markdown(f'<div style="padding-top:8px;font-weight:600;color:#68d391;font-size:13px;">{item_carbs:.0f}g</div>', unsafe_allow_html=True)

                    with c6:
                        if st.button('🗑️', key=f'del_{meal_name}_{item_id}', help='Remove this food item'):
                            item_to_remove = item_id

                    if not is_custom:
                        meal_item_details.append(f"{quantity:g}x {selected_food} ({item_carbs:.0f}g)")
                    elif item_carbs > 0:
                        meal_item_details.append(f"Custom ({item_carbs:.0f}g)")

                if item_to_remove is not None:
                    st.session_state[items_key].remove(item_to_remove)
                    for suffix in ('food', 'unit', 'qty', 'rate', 'prev_food'):
                        st.session_state.pop(f'{meal_name}_{item_to_remove}_{suffix}', None)
                    st.rerun()

                if not item_ids:
                    st.info(f"No food items in {meal_name} (0g). Click '➕ Add Food to {meal_name}' or enter carbs below.")

                # Add Item Button & Combination Summary
                add_col1, add_col2 = st.columns([1.5, 4])
                with add_col1:
                    if st.button(f'➕ Add Food to {meal_name}', key=f'add_btn_{meal_name}'):
                        new_id = st.session_state[next_id_key]
                        st.session_state[items_key].append(new_id)
                        st.session_state[next_id_key] += 1
                        # Pick a different default next food
                        new_default_food = food_list[0] if food_list else food_options[0]
                        st.session_state[f'{meal_name}_{new_id}_food'] = new_default_food
                        f_new = get_food_info(new_default_food) if has_food_db else None
                        if f_new:
                            st.session_state[f'{meal_name}_{new_id}_unit'] = f_new['default_unit']
                            st.session_state[f'{meal_name}_{new_id}_qty'] = float(f_new['default_qty'])
                            st.session_state[f'{meal_name}_{new_id}_rate'] = float(f_new['carbs_per_unit'])
                            st.session_state[f'{meal_name}_{new_id}_prev_food'] = new_default_food
                        st.rerun()

                with add_col2:
                    if meal_item_details:
                        summary_str = " + ".join(meal_item_details)
                        st.markdown(f'<p style="color:#80cbc4;font-size:12px;margin-top:6px;margin-bottom:0;">🥗 <b>Combination:</b> {summary_str}</p>', unsafe_allow_html=True)

                auto_carbs = round(total_meal_carbs)

            else:
                auto_carbs = 40 if meal_name == 'Breakfast' else (80 if meal_name == 'Lunch' else 60)

        # Automatically synchronize Total Carbohydrates with the calculated sum of items
        carbs_key = f'{meal_name}_carbs'
        last_calc_key = f'{meal_name}_last_calc_carbs'

        if carbs_key not in st.session_state:
            st.session_state[carbs_key] = int(auto_carbs)
            st.session_state[last_calc_key] = auto_carbs
        elif st.session_state.get(last_calc_key) != auto_carbs:
            st.session_state[carbs_key] = int(auto_carbs)
            st.session_state[last_calc_key] = auto_carbs

        # Total Carbs and Meal Time row
        ct1, ct2 = st.columns([1, 1])
        with ct1:
            carbs = st.number_input(
                f'{meal_name} Total Carbohydrates (g)',
                min_value=0, max_value=500,
                step=5,
                key=carbs_key,
                help='Auto-calculated sum of all food items in this meal. You can edit directly to override.'
            )
            if st.session_state.get(carbs_key) != int(auto_carbs):
                st.caption(f'⚠️ Manually overridden (Calculated sum: {int(auto_carbs)}g)')
        with ct2:
            time_key = f'{meal_name}_time'
            if time_key not in st.session_state:
                st.session_state[time_key] = datetime.strptime(default_time, '%H:%M').time()
            time_val = st.time_input(
                f'{meal_name} Time',
                key=time_key
            )

        st.markdown('</div>', unsafe_allow_html=True)

        meal_config[meal_name] = {
            'carbs': carbs,
            'time': time_val,
            'time_minutes': time_val.hour * 60 + time_val.minute
        }

    # --- Run Button ---
    st.markdown('<div class="run-btn-container">', unsafe_allow_html=True)
    run_clicked = st.button('▶ Run', use_container_width=True, type='primary')
    st.markdown('</div>', unsafe_allow_html=True)

    # Determine simulation horizon from user selection
    if '30 Hours' in horizon_choice:
        sim_hours = 30.0
        auto_ext = False
    elif '28 Hours' in horizon_choice:
        sim_hours = 28.0
        auto_ext = False
    elif '32 Hours' in horizon_choice:
        sim_hours = 32.0
        auto_ext = False
    elif 'Auto-Extend' in horizon_choice:
        sim_hours = 24.0
        auto_ext = True
    else:
        sim_hours = 24.0
        auto_ext = False

    # --- Run Simulation ---
    if run_clicked:
        with st.spinner('🔄 Loading model and running simulation...'):
            try:
                # Build meal arrays for the scenario
                # Format: [breakfast, snack1, lunch, snack2, dinner, snack3]
                meal_amounts = [
                    meal_config['Breakfast']['carbs'], 0,
                    meal_config['Lunch']['carbs'], 0,
                    meal_config['Dinner']['carbs'], 0
                ]

                # Create simulation arguments
                args = create_sim_args(
                    patient_id=selected_patient['id'],
                    meal_amounts=meal_amounts,
                    meal_times_minutes=[
                        meal_config['Breakfast']['time_minutes'],
                        0,
                        meal_config['Lunch']['time_minutes'],
                        0,
                        meal_config['Dinner']['time_minutes'],
                        0
                    ],
                    duration_hours=sim_hours if not auto_ext else 36.0,
                    meal_variance_pct=meal_variation_pct,
                )

                device = 'cpu'

                # Load model (cached)
                policy = load_model(
                    selected_patient['actor_path'],
                    selected_patient['critic_path'],
                    args, device
                )

                # Run simulation with chosen duration horizon
                sim_data = run_simulation(
                    policy, args, device, seed=int(sim_seed),
                    duration_hours=sim_hours,
                    auto_extend_recovery=auto_ext
                )

                # Store results in session state
                st.session_state['sim_data'] = sim_data
                st.session_state['sim_done'] = True
                st.session_state['meal_config'] = meal_config
                st.session_state['sim_variation_pct'] = meal_variation_pct
                st.session_state['sim_patient_name'] = selected_patient['name']

            except Exception as e:
                st.error(f"Simulation failed: {str(e)}")
                import traceback
                st.code(traceback.format_exc())

    # --- Display Results ---
    if st.session_state.get('sim_done', False):
        sim_data = st.session_state['sim_data']
        saved_meal_config = st.session_state.get('meal_config', meal_config)
        saved_var_pct = st.session_state.get('sim_variation_pct', 0)
        saved_patient_name = st.session_state.get('sim_patient_name', selected_patient['name'])

        st.markdown("---")

        # Show delivered meal amounts (especially useful under ±25% random variation)
        delivered = sim_data.get('delivered_meals', [])
        if delivered:
            meals_str = " | ".join(f"{m['time']}: {m['carbs']}g" for m in delivered)
            var_label = f" (±{saved_var_pct}% random variation)" if saved_var_pct > 0 else " (Fixed)"
            st.caption(f"Subject: **{saved_patient_name}** | Delivered Meals{var_label}: {meals_str}")

        # Glucose & Insulin Chart
        fig = create_simulation_chart(sim_data)
        st.plotly_chart(fig, use_container_width=True)

        # Legend badges
        st.markdown("""
        <div style="text-align: center; margin: 8px 0 16px 0;">
            <span class="legend-badge legend-glucose">● Glucose (mg/dL) / Sensor: Guardian RT</span>
            <span class="legend-badge legend-insulin">● Insulin (U/min) / Pump: Insulet</span>
            <span class="legend-badge legend-carb">● Carbohydrate amount (g)</span>
        </div>
        <div style="text-align: center; margin-bottom: 20px;">
            <span class="legend-badge legend-tir">● TIR 70-180 mg/dL</span>
            <span class="legend-badge legend-tbr">● TBR L1 54-70 / L2 <54 mg/dL</span>
            <span class="legend-badge legend-tar">● TAR L1 180-250 / L2 >250 mg/dL</span>
        </div>
        """, unsafe_allow_html=True)

        # Clinical Metrics
        st.markdown('<p class="section-header">Clinical Metrics</p>', unsafe_allow_html=True)

        metrics = compute_clinical_metrics(sim_data['glucose'])

        # Row 1: Primary Report Metrics — Mean BG, TIR, TAR, TBR
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.markdown(f"""
            <div class="metric-card">
                <h4>Mean Blood Glucose</h4>
                <p class="metric-value" style="color: #00d4ff;">{metrics.get('Mean Blood Glucose', 'N/A')}</p>
            </div>
            """, unsafe_allow_html=True)
        with c2:
            st.markdown(f"""
            <div class="metric-card">
                <h4>TIR (70–180 mg/dL)</h4>
                <p class="metric-value" style="color: #4caf50;">{metrics.get('Time In Range', 'N/A')}</p>
            </div>
            """, unsafe_allow_html=True)
        with c3:
            st.markdown(f"""
            <div class="metric-card">
                <h4>TAR (&gt;180 mg/dL)</h4>
                <p class="metric-value" style="color: #ff9800;">{metrics.get('TAR', 'N/A')}</p>
            </div>
            """, unsafe_allow_html=True)
        with c4:
            st.markdown(f"""
            <div class="metric-card">
                <h4>TBR (&lt;70 mg/dL)</h4>
                <p class="metric-value" style="color: #ffeb3b;">{metrics.get('TBR', 'N/A')}</p>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # Row 2: Variability & Risk Indices — CV, LBGI, HBGI, Risk Index
        c5, c6, c7, c8 = st.columns(4)
        with c5:
            st.markdown(f"""
            <div class="metric-card">
                <h4>CV (Coeff. of Variation)</h4>
                <p class="metric-value">{metrics.get('CV', 'N/A')}</p>
            </div>
            """, unsafe_allow_html=True)
        with c6:
            st.markdown(f"""
            <div class="metric-card">
                <h4>LBGI</h4>
                <p class="metric-value">{metrics.get('LBGI', 'N/A')}</p>
            </div>
            """, unsafe_allow_html=True)
        with c7:
            st.markdown(f"""
            <div class="metric-card">
                <h4>HBGI</h4>
                <p class="metric-value">{metrics.get('HBGI', 'N/A')}</p>
            </div>
            """, unsafe_allow_html=True)
        with c8:
            st.markdown(f"""
            <div class="metric-card">
                <h4>Risk Index (LBGI+HBGI)</h4>
                <p class="metric-value">{metrics.get('Risk Index', 'N/A')}</p>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # Row 3: Detailed Level 1 & Level 2 Breakdown
        c9, c10, c11, c12 = st.columns(4)
        with c9:
            st.markdown(f"""
            <div class="metric-card">
                <h4>TAR Level 1 (180–250)</h4>
                <p class="metric-value">{metrics.get('TAR Level 1', 'N/A')}</p>
            </div>
            """, unsafe_allow_html=True)
        with c10:
            st.markdown(f"""
            <div class="metric-card">
                <h4>TAR Level 2 (&gt;250)</h4>
                <p class="metric-value">{metrics.get('TAR Level 2', 'N/A')}</p>
            </div>
            """, unsafe_allow_html=True)
        with c11:
            st.markdown(f"""
            <div class="metric-card">
                <h4>TBR Level 1 (54–70)</h4>
                <p class="metric-value">{metrics.get('TBR Level 1', 'N/A')}</p>
            </div>
            """, unsafe_allow_html=True)
        with c12:
            st.markdown(f"""
            <div class="metric-card">
                <h4>TBR Level 2 (&lt;54)</h4>
                <p class="metric-value">{metrics.get('TBR Level 2', 'N/A')}</p>
            </div>
            """, unsafe_allow_html=True)

        # Summary stats
        st.markdown("<br>", unsafe_allow_html=True)
        glucose_arr = np.array(sim_data['glucose'])
        sim_hrs = len(glucose_arr) * 5 / 60
        st.markdown(f"""
        <div class="sim-card" style="text-align: center;">
            <span style="margin-right: 30px;">📊 Mean Glucose: <b>{glucose_arr.mean():.1f} mg/dL</b></span>
            <span style="margin-right: 30px;">📈 Max: <b>{glucose_arr.max():.1f} mg/dL</b></span>
            <span style="margin-right: 30px;">📉 Min: <b>{glucose_arr.min():.1f} mg/dL</b></span>
            <span style="margin-right: 30px;">📐 CV: <b>{metrics.get('CV', 'N/A')}</b></span>
            <span>⏱ Duration: <b>{sim_hrs:.1f} hours ({len(glucose_arr)} steps)</b></span>
        </div>
        """, unsafe_allow_html=True)

        # --- Meal Recovery Times ---
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<p class="section-header">⏱ Meal Recovery (Time to Normal Range: 70-180 mg/dL)</p>',
                    unsafe_allow_html=True)

        recovery_data = compute_meal_recovery_times(sim_data, saved_meal_config)
        rc_cols = st.columns(len(recovery_data))
        for idx, rec in enumerate(recovery_data):
            with rc_cols[idx]:
                # Color coding based on recovery
                if rec['recovery_minutes'] == 0:
                    color = '#4caf50'  # green - stayed in range
                    icon = '✅'
                elif rec['recovery_minutes'] < 0:
                    color = '#ff9800' if 'Stabilizing' in rec['recovery_time'] else '#ff5252'
                    icon = '📉' if 'Stabilizing' in rec['recovery_time'] else '⚠️'
                elif rec['recovery_minutes'] <= 60:
                    color = '#4caf50'  # green - fast recovery
                    icon = '🟢'
                elif rec['recovery_minutes'] <= 180:
                    color = '#ffeb3b'  # yellow - moderate
                    icon = '🟡'
                else:
                    color = '#ff9800'  # orange - slow
                    icon = '🟠'

                total_meal_info = f" | Total from meal: {rec['total_from_meal_mins']}m" if rec.get('total_from_meal_mins') and rec['recovery_minutes'] > 0 else ""

                st.markdown(f"""
                <div class="metric-card">
                    <h4>{icon} {rec['meal']} Recovery</h4>
                    <p class="metric-value" style="color: {color}; font-size: 19px;">{rec['recovery_time']}</p>
                    <p style="color:#8fbc8f; font-size:11px; margin:4px 0 0 0;">
                        Carbs: {rec['carbs']}g at {rec['meal_time']} | Peak: {rec['peak_glucose']}{total_meal_info}
                    </p>
                </div>
                """, unsafe_allow_html=True)

    # --- Batch Evaluation for All Available Adult Patients ---
    def _run_batch_for_protocol(m_amounts, m_times, duration_h, var_pct, seed_val, auto_ext_flag, label_prefix=""):
        rows = []
        progress = st.progress(0.0, text=f"{label_prefix}Running batch evaluation...")
        for idx, pat in enumerate(available_patients):
            progress.progress(
                idx / len(available_patients),
                text=f"{label_prefix}Simulating {pat['name']} ({idx + 1}/{len(available_patients)})..."
            )
            b_args = create_sim_args(
                patient_id=pat['id'],
                meal_amounts=m_amounts,
                meal_times_minutes=m_times,
                duration_hours=duration_h if not auto_ext_flag else 36.0,
                meal_variance_pct=var_pct,
            )
            b_policy = load_model(pat['actor_path'], pat['critic_path'], b_args, 'cpu')
            b_sim = run_simulation(
                b_policy, b_args, 'cpu', seed=int(seed_val),
                duration_hours=duration_h, auto_extend_recovery=auto_ext_flag
            )
            b_metrics = compute_clinical_metrics(b_sim['glucose']).get('numeric', {})
            delivered_str = ", ".join(f"{m['time']}:{m['carbs']}g" for m in b_sim.get('delivered_meals', []))
            rows.append({
                'Adult Patient': f"#{pat['num']}",
                'Mean BG (mg/dL)': b_metrics.get('mean_bg', 0.0),
                'TIR (%)': b_metrics.get('tir', 0.0),
                'TAR (%)': b_metrics.get('tar', 0.0),
                'TBR (%)': b_metrics.get('tbr', 0.0),
                'CV (%)': b_metrics.get('cv', 0.0),
                'LBGI': b_metrics.get('lbgi', 0.0),
                'HBGI': b_metrics.get('hbgi', 0.0),
                'Delivered Meals': delivered_str,
            })
        progress.progress(1.0, text=f"{label_prefix}Complete!")
        return pd.DataFrame(rows)

    st.markdown("<br>", unsafe_allow_html=True)
    with st.expander("📊 Batch Evaluate All Available Adult Patients (Report Table)"):
        b_carbs = (
            f"B:{meal_config['Breakfast']['carbs']}g@{meal_config['Breakfast']['time'].strftime('%H:%M')}, "
            f"L:{meal_config['Lunch']['carbs']}g@{meal_config['Lunch']['time'].strftime('%H:%M')}, "
            f"D:{meal_config['Dinner']['carbs']}g@{meal_config['Dinner']['time'].strftime('%H:%M')}"
        )
        st.caption(
            f"Current protocol: **{sim_hours:.0f}h** | **{b_carbs}** | "
            f"**±{meal_variation_pct}% variation** | **seed={int(sim_seed)}** "
            f"across {len(available_patients)} trained adult subjects in `trained_weights/`."
        )

        b_col1, b_col2 = st.columns(2)
        with b_col1:
            run_current_batch = st.button("▶ Run Current Protocol (All Patients)", key="run_batch_eval", use_container_width=True)
        with b_col2:
            run_both_report = st.button("▶ Run Both 30h Report Scenarios (Normal + ±25%)", key="run_both_report_eval", type="primary", use_container_width=True)

        if run_current_batch:
            meal_amounts = [
                meal_config['Breakfast']['carbs'], 0,
                meal_config['Lunch']['carbs'], 0,
                meal_config['Dinner']['carbs'], 0,
            ]
            meal_times = [
                meal_config['Breakfast']['time_minutes'], 0,
                meal_config['Lunch']['time_minutes'], 0,
                meal_config['Dinner']['time_minutes'], 0,
            ]
            df_cur = _run_batch_for_protocol(
                meal_amounts, meal_times, sim_hours, meal_variation_pct, int(sim_seed), auto_ext
            )
            mode_label = f"±{meal_variation_pct}% Meal Variation" if meal_variation_pct > 0 else "Normal / Fixed Meal (0% variation)"
            st.session_state['batch_results_list'] = [{
                'title': f"{mode_label} — {sim_hours:.0f}h ({b_carbs}, seed={int(sim_seed)})",
                'df': df_cur,
                'filename': f"g2p2c_results_{int(sim_hours)}h_var{int(meal_variation_pct)}.csv",
            }]

        if run_both_report:
            report_amounts = [60, 0, 50, 0, 70, 0]
            report_times = [7 * 60 + 30, 0, 14 * 60, 0, 20 * 60, 0]
            df_norm = _run_batch_for_protocol(
                report_amounts, report_times, 30.0, 0.0, int(sim_seed), False, label_prefix="[1/2 Normal] "
            )
            df_var = _run_batch_for_protocol(
                report_amounts, report_times, 30.0, 25.0, int(sim_seed), False, label_prefix="[2/2 ±25% Var] "
            )
            st.session_state['batch_results_list'] = [
                {
                    'title': f"Scenario 1: Normal Meal (0% variation) — 30h (B:60g@07:30, L:50g@14:00, D:70g@20:00, seed={int(sim_seed)})",
                    'df': df_norm,
                    'filename': f"g2p2c_normal_30h_seed{int(sim_seed)}.csv",
                },
                {
                    'title': f"Scenario 2: Meal Variation (±25% random) — 30h (B:60g@07:30, L:50g@14:00, D:70g@20:00, seed={int(sim_seed)})",
                    'df': df_var,
                    'filename': f"g2p2c_variation25_30h_seed{int(sim_seed)}.csv",
                },
            ]

        for idx_res, res_entry in enumerate(st.session_state.get('batch_results_list', [])):
            st.markdown(f"**{res_entry['title']}**")
            st.dataframe(res_entry['df'], use_container_width=True, hide_index=True)
            csv_bytes = res_entry['df'].to_csv(index=False).encode('utf-8')
            st.download_button(
                f"⬇️ Download CSV ({res_entry['filename']})",
                data=csv_bytes,
                file_name=res_entry['filename'],
                mime="text/csv",
                key=f"dl_batch_{idx_res}",
            )


if __name__ == '__main__':
    main()
