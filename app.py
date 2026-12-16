"""Streamlit soft-sensor app: predicts distillate ethanol mole fraction.
Run:  streamlit run app.py   (ethanol_model.joblib must be in the same folder)"""
import joblib
import pandas as pd
import streamlit as st

AZEOTROPE = 0.894
bundle = joblib.load("ethanol_model.joblib")
ranges = bundle["train_ranges"]


def engineer_features(data):
    # same feature engineering as in the notebook (section 2.1)
    out = data.copy()
    out["reflux_ratio"] = out["L"] / out["D"]
    out["boilup_ratio"] = out["V"] / out["B"]
    out["distillate_cut"] = out["D"] / out["F"]
    out["dT_rect"] = out["T7"] - out["T1"]
    out["dT_strip"] = out["T14"] - out["T8"]
    out["T_mean"] = out[[f"T{i}" for i in range(1, 15)]].mean(axis=1)
    out["T1_sq"] = (out["T1"] - 350.0) ** 2
    return out


st.set_page_config(page_title="Ethanol soft sensor", layout="wide")
st.title("Ethanol purity soft sensor")
st.caption(f"Model: {bundle['model_name']}  |  CHES210 project – Ganna Wael and Malak Ahmed")
result_box = st.container(border=True)      # filled at the end, shown at the top

left, right = st.columns(2)
with left:
    st.subheader("Flows [kmol/h]")
    D = st.slider("Distillate D", 100.0, 400.0, 260.0, 10.0)
    B = st.slider("Bottoms B", 50.0, 500.0, 340.0, 10.0)
    R = st.slider("Reflux ratio L/D", 0.5, 4.0, 3.0, 0.1)
    F = D + B                      # overall balance
    L = R * D
    V = L + D                      # condenser balance
    st.write(f"Feed F = D + B = **{F:.0f}**,  reflux L = **{L:.0f}**,  boil-up V = **{V:.0f}**")
with right:
    st.subheader("Tray temperatures [K] (1 = top)")
    temps = []
    cols = st.columns(2)
    for i in range(1, 15):
        lo, hi = ranges[f"T{i}"]["min"], ranges[f"T{i}"]["max"]
        default = round(lo + 0.2 * (hi - lo), 2)
        with cols[(i - 1) % 2]:
            temps.append(st.number_input(f"T{i}", value=default, min_value=340.0, max_value=380.0, step=0.05))

row = pd.DataFrame([{**{f"T{i+1}": t for i, t in enumerate(temps)}, "L": L, "V": V, "D": D, "B": B, "F": F}])
pred = float(bundle["model"].predict(engineer_features(row)[bundle["features"]])[0])
pred = min(pred, AZEOTROPE)

with result_box:
    st.metric("Predicted ethanol mole fraction in distillate", f"{pred:.4f}")
    st.progress(min(max(pred / AZEOTROPE, 0.0), 1.0), text=f"{100 * pred / AZEOTROPE:.1f} % of the azeotropic limit (0.894)")
    if any(temps[i] > temps[i + 1] + 0.5 for i in range(13)):
        st.warning("Temperatures should rise from top to bottom – check the inputs.")
    outside = [f"T{i+1}" for i, t in enumerate(temps)
               if not ranges[f"T{i+1}"]["min"] - 1 <= t <= ranges[f"T{i+1}"]["max"] + 1]
    if outside:
        st.info("Outside the training range (prediction less reliable): " + ", ".join(outside))
