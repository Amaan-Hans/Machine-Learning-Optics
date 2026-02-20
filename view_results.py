import os
from pathlib import Path

from PIL import Image
import streamlit as st

from quantum_computing_optics.results import load_experiments, select_experiment


def show_images(folder: str) -> None:
    folder_path = Path(folder)
    true_img = Image.open(folder_path / "true_field.png")
    recovered_img = Image.open(folder_path / "recovered_field.png")
    zernike_img = Image.open(folder_path / "zernike_phase.png")

    st.write("### True Field (Amplitude | Phase | Intensity)")
    st.image(true_img, use_container_width=True)
    st.write("### Recovered Field")
    st.image(recovered_img, use_container_width=True)
    st.write("### Zernike Polynomial Phase")
    st.image(zernike_img, use_container_width=True)


st.title("Gerchberg-Saxton Sweep Explorer")
st.write("Interactively browse sweep results under `Runs/`.")

experiments = load_experiments()
if not experiments:
    st.error("No experiments found in `Runs/`.")
    st.stop()

alphas = sorted({exp["alpha"] for exp in experiments})
sigmas = sorted({exp["sigma"] for exp in experiments})
betas = sorted({exp["beta"] for exp in experiments})
ns = sorted({exp["n"] for exp in experiments})
ms = sorted({exp["m"] for exp in experiments})

st.sidebar.header("Select Parameters")
alpha = st.sidebar.slider("alpha", float(min(alphas)), float(max(alphas)), float(alphas[0]), step=0.01)
sigma = st.sidebar.slider("sigma", float(min(sigmas)), float(max(sigmas)), float(sigmas[0]), step=1e-5)
beta = st.sidebar.slider("beta", float(min(betas)), float(max(betas)), float(betas[0]), step=0.01)
n = st.sidebar.selectbox("n (Zernike index)", ns)
m = st.sidebar.selectbox("m (Zernike index)", ms)

selected = select_experiment(experiments, alpha, sigma, beta, n, m)
if not selected or not os.path.isdir(selected["folder"]):
    st.error("Could not resolve experiment folder.")
    st.stop()

st.subheader("Metadata")
st.json(selected)
show_images(selected["folder"])
