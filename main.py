import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from analytics import load_dataset, summary_metrics, daily_waste, item_waste
from prediction import train_model, predict_waste

st.set_page_config(page_title="FoodWise | Waste Intelligence", page_icon="🥗", layout="wide")

# ---------- Visual theme ----------
st.markdown("""
<style>
:root { --forest:#103b2b; --green:#16834a; --lime:#b7e36a; --orange:#ff9f43; --cream:#fffaf1; }
.stApp { background: linear-gradient(135deg,#f8fff7 0%,#fff8ed 55%,#f4fff9 100%); }
.block-container { padding-top: 1.5rem; max-width: 1450px; }
[data-testid="stSidebar"] { background: linear-gradient(180deg,#0d3027,#14523a); }
[data-testid="stSidebar"] * { color:#f7fff7 !important; }
h1,h2,h3 { color:#103b2b; }
.hero { background:linear-gradient(115deg,#103b2b 0%,#16834a 48%,#ff9f43 130%); color:white; border-radius:24px; padding:26px 30px; margin-bottom:20px; box-shadow:0 12px 28px #103b2b22; }
.hero h1 { color:white; margin:0; font-size:2.15rem; }
.hero p { color:#e3f5e9; margin:.4rem 0 0; font-size:1.02rem; }
.metric { border-radius:20px; transition:transform .2s ease, box-shadow .2s ease; padding:18px 20px; min-height:125px; color:#102c22; box-shadow:0 8px 22px #1d4d3212; border:1px solid #ffffffa8; }
.metric .label { font-size:.92rem; opacity:.85; }\n.metric:hover { transform:translateY(-4px); box-shadow:0 14px 28px #1d4d3222; }\n[data-testid='stMetric'] { background:linear-gradient(135deg,#fff,#f0fff4); padding:14px; border-radius:18px; border:1px solid #dcefe0; }\n.stProgress > div > div { background:linear-gradient(90deg,#ff9f43,#b7e36a,#16834a); }
.metric .value { font-size:1.8rem; font-weight:800; margin-top:8px; }
.metric .hint { font-size:.8rem; opacity:.75; }
.panel { background:#ffffffd9; border:1px solid #e6eee5; border-radius:22px; padding:18px 20px; box-shadow:0 8px 24px #183d2910; }
.stButton>button { background:linear-gradient(90deg,#16834a,#70b844); color:white; border:0; border-radius:14px; font-weight:700; padding:.65rem 1rem; }
.stButton>button:hover { background:linear-gradient(90deg,#10683a,#5ca335); color:white; }
div[data-testid="stForm"] { background:#ffffffd9; border:1px solid #e6eee5; border-radius:20px; padding:18px; }
.small-note { color:#617568; font-size:.85rem; }
</style>
""", unsafe_allow_html=True)

DATA_PATH = Path(__file__).with_name("dataset.csv")
IMAGE_PATH = Path(__file__).with_name("food_hero.png")

# ---------- Demo sign-in / sign-up ----------
if "authenticated" not in st.session_state:
    st.session_state.authenticated = False
if "demo_users" not in st.session_state:
    st.session_state.demo_users = {}

def auth_screen():
    st.markdown("<div style='height:20px'></div>", unsafe_allow_html=True)
    left, right = st.columns([1.1, 1], gap="large")
    with left:
        st.markdown("""
        <div class="hero" style="min-height:260px;display:flex;flex-direction:column;justify-content:center">
          <div style="font-size:1rem;color:#c9f3d2;font-weight:700;letter-spacing:.08em">FOODWISE • WASTE INTELLIGENCE</div>
          <h1 style="margin-top:12px">Turn food data into<br>less waste.</h1>
          <p>Plan smarter. Measure impact. Build a more sustainable kitchen.</p>
        </div>
        """, unsafe_allow_html=True)
        if IMAGE_PATH.exists():
            st.image(str(IMAGE_PATH), use_container_width=True)
        st.markdown("<p class='small-note'>A student project demo using synthetic sample data.</p>", unsafe_allow_html=True)
    with right:
        st.markdown("<div class='panel'>", unsafe_allow_html=True)
        st.markdown("### Welcome to FoodWise")
        st.write("Sign in to open your analytics workspace.")
        mode = st.radio("Account", ["Sign in", "Sign up"], horizontal=True, label_visibility="collapsed")
        email = st.text_input("Email", placeholder="you@example.com")
        password = st.text_input("Password", type="password", placeholder="Enter password")
        if mode == "Sign up":
            confirm = st.text_input("Confirm password", type="password", placeholder="Re-enter password")
            if st.button("Create demo account", use_container_width=True):
                if not email or not password:
                    st.warning("Enter an email and password.")
                elif password != confirm:
                    st.error("Passwords do not match.")
                elif email in st.session_state.demo_users:
                    st.warning("This demo account already exists. Please sign in.")
                else:
                    st.session_state.demo_users[email] = password
                    st.success("Demo account created. Select Sign in to continue.")
        else:
            if st.button("Sign in", use_container_width=True):
                # Demo-only authentication; credentials are stored only in this Streamlit session.
                if email and password and (email not in st.session_state.demo_users or st.session_state.demo_users[email] == password):
                    st.session_state.authenticated = True
                    st.session_state.user_email = email
                    st.rerun()
                else:
                    st.error("Email or password is incorrect.")
        st.markdown("<p class='small-note'>Demo mode: first sign-in accepts any non-empty email/password. Sign-up accounts last only for this running session. Not secure for real users.</p>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

if not st.session_state.authenticated:
    auth_screen()
    st.stop()

# ---------- Load data ----------
@st.cache_data
def get_data():
    return load_dataset(str(DATA_PATH))

try:
    data = get_data()
except Exception as exc:
    st.error(f"Could not load dataset.csv: {exc}")
    st.info("Keep dataset.csv in the same folder as main.py.")
    st.stop()
if data.empty:
    st.error("No valid rows found in dataset.csv.")
    st.stop()

# ---------- Sidebar ----------
with st.sidebar:
    st.markdown("## 🥗 FoodWise")
    st.caption("WASTE INTELLIGENCE")
    page = st.radio("Workspace", ["Dashboard", "Analytics", "Prediction", "Dataset"], label_visibility="collapsed")
    st.divider()
    st.markdown(f"**Signed in**  \n{st.session_state.get('user_email','Demo user')}")
    if st.button("Log out", use_container_width=True):
        st.session_state.authenticated = False
        st.rerun()

# ---------- Header and filters ----------
hero_left, hero_right = st.columns([1.35, 1], gap="large")
with hero_left:
    st.markdown(f"""
    <div class="hero" style="min-height:220px;display:flex;flex-direction:column;justify-content:center">
      <div style="font-size:.85rem;letter-spacing:.1em;color:#d6ffe0;font-weight:800">YOUR SUSTAINABILITY WORKSPACE</div>
      <h1>Food Waste Dashboard</h1>
      <p>Understand today's numbers, spot patterns, and make tomorrow's preparation smarter.</p>
      <div style="margin-top:14px;font-weight:700;color:#ffe2a8">♻️ Measure • Predict • Reduce</div>
    </div>
    """, unsafe_allow_html=True)
with hero_right:
    if IMAGE_PATH.exists():
        st.image(str(IMAGE_PATH), use_container_width=True)

with st.expander("🎛️ Filter dashboard", expanded=False):
    f1, f2 = st.columns(2)
    food_options = sorted(data["Food_Item"].unique().tolist())
    selected_foods = f1.multiselect("Food items", food_options, default=food_options)
    dmin, dmax = data["Date"].min().date(), data["Date"].max().date()
    date_range = f2.date_input("Date range", value=(dmin,dmax), min_value=dmin, max_value=dmax)

filtered = data[data["Food_Item"].isin(selected_foods)].copy()
if isinstance(date_range,(tuple,list)) and len(date_range)==2:
    filtered = filtered[(filtered["Date"].dt.date>=date_range[0]) & (filtered["Date"].dt.date<=date_range[1])]
if filtered.empty:
    st.warning("No records match these filters.")
    st.stop()
m=summary_metrics(filtered)

if page in ["Dashboard","Analytics"]:
    st.markdown("### At a glance")
    cols=st.columns(4)
    specs=[
        ("🍲 Food prepared",f'{m["prepared"]:,.1f} kg',"#d8f3dc"),
        ("🍽️ Food consumed",f'{m["consumed"]:,.1f} kg',"#fff0c2"),
        ("♻️ Food wasted",f'{m["wasted"]:,.1f} kg',"#ffe0d6"),
        ("📉 Waste rate",f'{m["waste_pct"]:.1f}%',"#e5ddff"),
    ]
    for col,(label,value,color) in zip(cols,specs):
        col.markdown(f'<div class="metric" style="background:{color}"><div class="label">{label}</div><div class="value">{value}</div><div class="hint">Based on selected records</div></div>',unsafe_allow_html=True)

    # Extra impact cards and goal tracker
    waste_target = st.number_input("🎯 Set a waste-reduction goal (%)", min_value=1, max_value=90, value=25, step=1)
    current_rate = float(m["waste_pct"])
    progress = min(1.0, max(0.0, (waste_target - current_rate) / waste_target)) if waste_target else 0.0
    goal_col, rescue_col, risk_col = st.columns(3)
    with goal_col:
        st.markdown('<div class="panel"><b>🌿 Waste reduction goal</b>', unsafe_allow_html=True)
        st.progress(progress)
        st.caption(f"Goal: keep waste below {waste_target}% • Current: {current_rate:.1f}%")
        st.markdown('</div>', unsafe_allow_html=True)
    with rescue_col:
        rescue_share = st.slider("🥡 Potential food rescue share", 0, 100, 60, 5)
        rescue_kg = m["wasted"] * rescue_share / 100
        st.markdown(f'<div class="metric" style="background:linear-gradient(135deg,#fff0c2,#ffe0d6)"><div class="label">Potential surplus to rescue</div><div class="value">{rescue_kg:,.1f} kg</div><div class="hint">Illustrative estimate, not a confirmed donation</div></div>', unsafe_allow_html=True)
    with risk_col:
        risk = "HIGH" if current_rate >= 25 else "MEDIUM" if current_rate >= 15 else "LOW"
        risk_color = {"HIGH":"#ffd7d7","MEDIUM":"#fff0c2","LOW":"#d8f3dc"}[risk]
        st.markdown(f'<div class="metric" style="background:{risk_color}"><div class="label">Waste risk indicator</div><div class="value">{risk}</div><div class="hint">Based on current waste percentage</div></div>', unsafe_allow_html=True)

    st.markdown("<div style='height:12px'></div>",unsafe_allow_html=True)
    a,b=st.columns([1.2,1],gap="large")
    with a:
        st.markdown('<div class="panel">',unsafe_allow_html=True)
        st.markdown("#### 📈 Food waste trend")
        trend=daily_waste(filtered)
        fig,ax=plt.subplots(figsize=(8,3.2))
        ax.plot(trend["Date"],trend["Food_Wasted_kg"],marker="o",linewidth=2.5)
        ax.fill_between(trend["Date"],trend["Food_Wasted_kg"],alpha=.15)
        ax.set_ylabel("Waste (kg)"); ax.set_xlabel("Date"); ax.grid(axis="y",alpha=.2)
        fig.tight_layout(); st.pyplot(fig,use_container_width=True); plt.close(fig)
        st.markdown('</div>',unsafe_allow_html=True)
    with b:
        st.markdown('<div class="panel">',unsafe_allow_html=True)
        st.markdown("#### 🥕 Waste by food item")
        by_item=item_waste(filtered)
        fig,ax=plt.subplots(figsize=(6,3.2))
        ax.barh(by_item["Food_Item"],by_item["Food_Wasted_kg"])
        ax.invert_yaxis(); ax.set_xlabel("Waste (kg)"); ax.grid(axis="x",alpha=.2)
        fig.tight_layout(); st.pyplot(fig,use_container_width=True); plt.close(fig)
        st.markdown('</div>',unsafe_allow_html=True)

    high=by_item.iloc[0]
    st.markdown(f"""<div class="hero" style="margin-top:18px;background:linear-gradient(100deg,#fff0c2,#f5ffd9);color:#17422d">
    <h1 style="color:#17422d;font-size:1.45rem">🌱 Small changes, meaningful impact</h1>
    <p style="color:#315d43">Your highest-waste item in this selection is <b>{high['Food_Item']}</b> ({high['Food_Wasted_kg']:.1f} kg). Consider preparing smaller batches and checking demand before the next service.</p>
    </div>""",unsafe_allow_html=True)

    st.markdown("### 🌈 Weekly waste rhythm")
    weekday_order=["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
    weekday_data=filtered.groupby("Day",as_index=False)["Food_Wasted_kg"].mean()
    weekday_data["Day"]=pd.Categorical(weekday_data["Day"],categories=weekday_order,ordered=True)
    weekday_data=weekday_data.sort_values("Day")
    wc1,wc2=st.columns([1.2,1],gap="large")
    with wc1:
        fig,ax=plt.subplots(figsize=(8,2.8))
        ax.bar(weekday_data["Day"].astype(str),weekday_data["Food_Wasted_kg"])
        ax.set_ylabel("Average waste (kg)"); ax.tick_params(axis="x",rotation=25); ax.grid(axis="y",alpha=.2)
        fig.tight_layout(); st.pyplot(fig,use_container_width=True); plt.close(fig)
    with wc2:
        worst_day=weekday_data.dropna().sort_values("Food_Wasted_kg",ascending=False).head(1)
        if not worst_day.empty:
            st.markdown(f'<div class="panel"><h4>🧠 Smart insight</h4><p>Average waste is highest on <b>{str(worst_day.iloc[0]["Day"])}</b> in the selected data. Review customer demand and prepare smaller batches on that day.</p><p style="color:#16834a;font-weight:700">Tip: compare forecast customers with actual attendance.</p></div>',unsafe_allow_html=True)

if page in ["Dashboard","Prediction"]:
    st.markdown("### 🤖 Machine-learning prediction")
    st.write("Estimate waste for a planned preparation scenario.")
    try:
        model,mae=train_model(data)
        if mae is not None:
            st.caption(f"Random Forest test MAE: {mae:.2f} kg (synthetic demonstration data).")
        with st.form("prediction_form"):
            p1,p2,p3=st.columns(3)
            food= p1.selectbox("Food item",sorted(data["Food_Item"].unique()))
            day= p2.selectbox("Day",["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"])
            customers=p3.number_input("Expected customers",1,10000,100,1)
            p4,p5=st.columns(2)
            prepared=p4.number_input("Food prepared (kg)",0.1,10000.0,25.0,.5)
            consumed=p5.number_input("Expected consumed (kg)",0.0,10000.0,22.0,.5)
            go=st.form_submit_button("✨ Predict food waste")
        if go:
            if consumed>prepared:
                st.warning("Consumed quantity cannot exceed prepared quantity.")
            else:
                estimate=predict_waste(model,food,prepared,consumed,customers,day)
                st.success(f"Estimated food waste: **{estimate:.2f} kg**")
                if estimate>prepared*.2:
                    st.info("Recommendation: reduce the batch size or review demand for this item.")
                else:
                    st.info("Recommendation: track actual leftovers and adjust preparation gradually.")
    except Exception as exc:
        st.error(f"Prediction could not be generated: {exc}")

if page=="Dataset":
    st.markdown("### 🧾 Dataset explorer")
    st.dataframe(filtered,use_container_width=True)
    st.download_button("Download filtered CSV",filtered.to_csv(index=False).encode("utf-8"),"food_waste_filtered.csv","text/csv")

st.markdown("<p class='small-note'>FoodWise academic demo • Sample data is synthetic; predictions are illustrative and should not be treated as real-world forecasts.</p>",unsafe_allow_html=True)
