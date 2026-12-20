import glob
import os
import numpy as np
import gradio as gr
import isp

RAWS = {os.path.basename(p): p for p in sorted(glob.glob("samples/raw_*.npy"))}


def process(raw_name, upload, stage, demosaic, wb, exposure, shading):
    raw = np.load(upload.name if upload is not None else RAWS[raw_name])
    st, gains = isp.run(raw, demosaic=demosaic, wb=wb, exposure=exposure, shading=shading)
    name = isp.STAGES[int(stage)]
    info = f"stage {int(stage)}: {name}   |   WB gains B,G,R = {np.round(gains, 2).tolist()}"
    return isp.visual(name, st[name])[..., ::-1], info


with gr.Blocks(title="Build-Your-Own ISP") as demo:
    gr.Markdown("# Build-Your-Own ISP\nStep through a camera pipeline, from the 12-bit Bayer mosaic to the final JPEG-ready image.")
    with gr.Row():
        with gr.Column(scale=1):
            raw_name = gr.Dropdown(list(RAWS), value=next(iter(RAWS)), label="sample RAW")
            upload = gr.File(label="or upload your own .npy RGGB mosaic", file_types=[".npy"])
            stage = gr.Slider(0, len(isp.STAGES) - 1, value=len(isp.STAGES) - 1, step=1, label="pipeline stage")
            demosaic = gr.Radio(["bilinear", "malvar"], value="malvar", label="demosaic")
            wb = gr.Radio(["none", "gray-world", "white-patch"], value="white-patch", label="white balance")
            exposure = gr.Slider(0.3, 3.0, value=1.0, step=0.1, label="exposure")
            shading = gr.Slider(0.0, 0.8, value=0.45, step=0.05, label="lens-shading correction strength")
        with gr.Column(scale=2):
            out = gr.Image(label="output")
            info = gr.Textbox(label="info")
    inputs = [raw_name, upload, stage, demosaic, wb, exposure, shading]
    for c in inputs:
        c.change(process, inputs, [out, info])
    demo.load(process, inputs, [out, info])

if __name__ == "__main__":
    demo.launch()
