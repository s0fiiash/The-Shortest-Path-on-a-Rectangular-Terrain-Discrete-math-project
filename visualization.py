import plotly.graph_objects as go
import streamlit as st

from test_map_gen import generate_map

with st.sidebar:
    st.title("Генератор карти")

    size = st.slider("Розмір карти", 50, 500, 200)
    seed = st.number_input("Seed", 0, 1000000, 67)

    if st.button("Згенерувати"):
        st.session_state["M"] = generate_map(size, size, int(seed))

if "M" in st.session_state:
    M = st.session_state["M"]
    fig = go.Figure(go.Surface(z=M))
    fig.update_layout(
        height=700,
        scene=dict(aspectratio=dict(x=1, y=1, z=0.3)),
    )
    st.plotly_chart(fig)
