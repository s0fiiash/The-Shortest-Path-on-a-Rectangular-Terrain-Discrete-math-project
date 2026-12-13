import time

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from algorithm import a_star
from algorithm_numba import a_star as a_star_jit
from test_map_gen import generate_map

MAX_RES = 100
st.set_page_config(page_title="Visualization", page_icon="🫃")
@st.cache_resource
def warmup():
    tiny = np.zeros((3, 3))
    a_star_jit((0, 0), (2, 2), tiny, 1.0)
warmup()
with st.sidebar:
    st.title("Генератор карти")

    size = st.slider("Розмір карти", 50, 5000, 67)
    seed = st.number_input("Seed", 0, 1000000, 67)
    smooth = st.number_input("Smoothing", 0, 30, 6)

    if st.button("Згенерувати"):
        st.session_state["M"] = generate_map(size, size, int(seed), smooth=smooth)

        st.session_state.pop("result", None)

if "M" not in st.session_state:
    st.stop()

M = st.session_state["M"]
n, m = M.shape


with st.sidebar:
    st.divider()
    st.title("Пошук шляху")
    step = st.number_input("Step", min_value=0.1, value=100.0, step=1.0)
    algo = st.radio("Алгоритм", ["A*", "Дейкстра"])
    jit = st.radio("JIT", ["true", "false"])
    fastest = st.checkbox("Найшвидший шлях (час)")
    st.subheader("Точки")
    aj = st.number_input("A: X", 0, m - 1, 0, key=f"aj_{n}_{m}")
    ai = st.number_input("A: Y", 0, n - 1, 0, key=f"ai_{n}_{m}")
    bj = st.number_input("B: X", 0, m - 1, m - 1, key=f"bj_{n}_{m}")
    bi = st.number_input("B: Y", 0, n - 1, n - 1, key=f"bi_{n}_{m}")
    run = st.button("Запустити алгоритм", type="primary")
start, finish = (int(ai), int(aj)), (int(bi), int(bj))

if run:
    with st.spinner("Рахую шлях..."):
        t = time.perf_counter()
        if jit == "true" and not fastest:
            path, total = a_star_jit(
                start, finish, M, step, use_heuristic=(algo == "A*")
            )
        else:
            path, total = a_star(
                start, finish, M.tolist(), step,
                use_heuristic=(algo == "A*"), find_fastest=fastest
            )
        elapsed = time.perf_counter() - t
    st.session_state["result"] = {
        "fastest": fastest,
        "start": start,
        "finish": finish,
        "step": step,
        "algo": algo,
        "path": path,
        "total": total,
        "elapsed": elapsed,
    }
result = st.session_state.get("result")


if result:
    c1, c2, c3 = st.columns(3)
    c1.metric("Час, с" if result["fastest"] else "Довжина шляху", f"{result['total']:.2f}")
    c2.metric("Клітинок у шляху", len(result["path"]))
    c3.metric(f"Час ({result['algo']})", f"{result['elapsed']:.3f} с")
    changed = (
        result["start"] != start
        or result["finish"] != finish
        or result["step"] != step
        or result["algo"] != algo
    )


draw_step = result["step"] if result else step
lift = 0.01 * M.max()
k = max(1, int(np.ceil(max(n, m) / MAX_RES)))
fig = go.Figure(
    go.Surface(
        x=np.arange(0, m, k) * draw_step,
        y=np.arange(0, n, k) * draw_step,
        z=M[::k, ::k],
    )
)

a_pt = result["start"] if result else start
b_pt = result["finish"] if result else finish
for label, (i, j), color in (("A", a_pt, "green"), ("B", b_pt, "blue")):
    fig.add_trace(
        go.Scatter3d(
            x=[j * draw_step],
            y=[i * draw_step],
            z=[M[i, j] + lift],
            mode="markers+text",
            text=[label],
            textposition="top center",
            marker=dict(size=7, color=color),
            name=label,
        )
    )

if result and result["path"]:
    rows = np.array([p[0] for p in result["path"]])
    cols = np.array([p[1] for p in result["path"]])
    fig.add_trace(
        go.Scatter3d(
            x=cols * draw_step,
            y=rows * draw_step,
            z=M[rows, cols] + lift,
            mode="lines",
            line=dict(color="red", width=6),
            name="path",
        )
    )

fig.update_layout(
    scene=dict(aspectratio=dict(x=1, y=1, z=0.3)),
    height=800,
)
st.plotly_chart(fig)
