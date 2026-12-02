import numpy as np
import plotly.graph_objects as go
import streamlit as st
from algorithm import *

from test_map_gen import generate_map

st.set_page_config(page_title="Visualization", page_icon="🏔️")

STEP = 10

with st.sidebar:
    st.title("Генератор карти")

    size = st.slider("Розмір карти", 50, 5000, 200)
    seed = st.number_input("Seed", 0, 1000000, 67)
    smooth = st.number_input("Smoothing", 0, 30, 6)

    if st.button("Згенерувати"):
        st.session_state["M"] = generate_map(size, size, int(seed), smooth=smooth)

if "M" in st.session_state:
    M = st.session_state["M"]
    fig = go.Figure(go.Surface(z=M))

    n, m = M.shape

    start = (0, 0)
    finish = (n - 1, m - 1)

    path, total = a_star(start, finish, M, STEP)

    x_axis = np.arange(m) * STEP
    y_axis = np.arange(n) * STEP

    fig = go.Figure(go.Surface(x=x_axis, y=y_axis, z=M))

    if path:
        rows = np.array([p[0] for p in path])
        cols = np.array([p[1] for p in path])
        fig.add_trace(
            go.Scatter3d(
                x=cols * STEP,
                y=rows * STEP,
                z=M[rows, cols] + 50,
                mode="lines",
                line=dict(color="red", width=6),
                name="path",
            )
        )

    fig.update_layout(
        height=700,
        scene=dict(aspectratio=dict(x=1, y=1, z=0.3)),
    )
    st.plotly_chart(fig)
