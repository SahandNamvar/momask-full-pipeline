import subprocess
from pathlib import Path
import uuid
import zipfile
import gradio as gr

BASE_DIR = Path(__file__).resolve().parent
MOMASK_DIR = BASE_DIR / "momask-codes"

CHECKPOINTS_T2M_DIR = MOMASK_DIR / "checkpoints" / "t2m"
CHECKPOINT_ZIP_ID = "1vXS7SHJBgWPt59wupQ5UUzhFObrnGkQ0"
CHECKPOINT_ZIP_PATH = CHECKPOINTS_T2M_DIR / "humanml3d_models.zip"

# Ensure required model checkpoint files are present, downloading and extracting if necessary
def ensure_checkpoints():
    required_files = [
        CHECKPOINTS_T2M_DIR / "length_estimator" / "model" / "finest.tar",
        CHECKPOINTS_T2M_DIR / "rvq_nq6_dc512_nc512_noshare_qdp0.2" / "model" / "net_best_fid.tar",
        CHECKPOINTS_T2M_DIR / "t2m_nlayer8_nhead6_ld384_ff1024_cdp0.1_rvq6ns" / "model" / "latest.tar",
        CHECKPOINTS_T2M_DIR / "tres_nlayer8_ld384_ff1024_rvq6ns_cdp0.2_sw" / "model" / "net_best_fid.tar",
    ]

    if all(path.exists() for path in required_files):
        return

    CHECKPOINTS_T2M_DIR.mkdir(parents=True, exist_ok=True)

    if not CHECKPOINT_ZIP_PATH.exists():
        subprocess.run(
            [
                "gdown",
                CHECKPOINT_ZIP_ID,
                "-O",
                str(CHECKPOINT_ZIP_PATH),
            ],
            check=True,
        )

    with zipfile.ZipFile(CHECKPOINT_ZIP_PATH, "r") as zip_ref:
        zip_ref.extractall(CHECKPOINTS_T2M_DIR)

    if not all(path.exists() for path in required_files):
        raise gr.Error("Checkpoint download completed, but required model files are still missing.")

# Main function to generate motion from text prompt
def generate_motion(prompt: str):
    prompt = (prompt or "").strip()
    if not prompt:
        raise gr.Error("Please enter a motion prompt.")

    run_id = uuid.uuid4().hex[:8]
    exp_name = f"hf_test_{run_id}"

    try:
        yield None, "<div class='status-box preparing'>Preparing model files...</div>"

        ensure_checkpoints()

        yield None, "<div class='status-box running'>Running MoMask inference...</div>"

        cmd = [
            "python",
            str(MOMASK_DIR / "gen_t2m.py"),
            "--gpu_id", "-1",
            "--ext", exp_name,
            "--text_prompt", prompt,
        ]

        subprocess.run(cmd, cwd=MOMASK_DIR, check=True)

        npy_path = (
            MOMASK_DIR
            / "generation"
            / exp_name
            / "joints"
            / "0"
            / "sample0_repeat0_len196_ik.npy"
        )

        if not npy_path.exists():
            raise gr.Error("Motion file was not generated.")

        output_dir = BASE_DIR / "outputs"
        output_dir.mkdir(exist_ok=True)
        output_path = output_dir / f"motion_{run_id}.mp4"

        yield None, "<div class='status-box rendering'>Rendering animation...</div>"

        subprocess.run(
            [
                "python",
                str(MOMASK_DIR / "export_clean_video.py"),
                str(npy_path),
                str(output_path),
            ],
            cwd=MOMASK_DIR,
            check=True,
        )

        if not output_path.exists():
            raise gr.Error("Video file was not created.")

        yield str(output_path), "<div class='status-box done'>Done.</div>"

    except subprocess.CalledProcessError as e:
        raise gr.Error(f"Generation failed: {e}")
    except gr.Error:
        raise
    except Exception as e:
        raise gr.Error(f"Something went wrong during generation: {e}")

# Custom CSS
custom_css = """
/* ================================
   GLOBAL LAYOUT
================================ */

.gradio-container {
    max-width: 1100px !important;
    margin: 0 auto !important;
}

.main-row {
    align-items: stretch !important;
}

.main-row > div {
    align-self: stretch !important;
}


/* ================================
   HEADER
================================ */

#hero {
    text-align: center;
    margin-bottom: 6px;
    font-size: 24px;
}

#subhero {
    text-align: center;
    color: #b8b8b8;
    margin-bottom: 18px;
}


/* ================================
   VIDEO PANEL (RIGHT SIDE)
================================ */

#video_panel {
    min-height: 505px !important;
    height: 100%;
    display: flex !important;
    position: relative;
}

#video_panel > .wrap,
#video_panel .wrap {
    flex: 1 1 auto !important;
    min-height: 505px !important;
    display: flex !important;
    align-items: center;
    justify-content: center;
}

#video_panel video {
    width: 100%;
    height: 100%;
    min-height: 505px !important;
    object-fit: contain;
}

#video_panel .empty {
    display: none !important;
}

#video_panel[data-empty="true"] {
    background: var(--block-background-fill, #2b3445);
    border-radius: 8px;
}

#video_panel[data-empty="true"]::before {
    content: "Generated motion will appear here";
    position: absolute;
    inset: 0;
    display: flex;
    align-items: center;
    justify-content: center;
    color: #9ca3af;
    font-size: 18px;
    opacity: 0.7;
    text-align: center;
    pointer-events: none;
}


/* ================================
   STATUS BOX
================================ */

#status_box {
    margin-top: auto;
}

#status_box .status-box {
    background: #374151;
    padding: 10px 12px;
    border-radius: 6px;
    font-weight: 600;
    font-size: 14px;
    min-height: 38px;
    display: flex;
    align-items: center;
    box-sizing: border-box;
}

#status_box .status-box.ready {
    color: #9ca3af;
}

#status_box .status-box.preparing {
    color: #fbbf24;
}

#status_box .status-box.running {
    color: #f97316;
}

#status_box .status-box.rendering {
    color: #3b82f6;
}

#status_box .status-box.done {
    color: #22c55e;
}


/* ================================
   FOOTER LINKS
================================ */

#hero_bottom {
    text-align: center;
    margin-top: 32px;
    margin-bottom: 14px;
}

.bottom-links {
    width: 100%;
    text-align: center;
    font-size: 14px;
    font-weight: 600;
    color: #e5e7eb;
    line-height: 1.4;
}

.bottom-links a {
    color: #e5e7eb !important;
    text-decoration: underline;
    text-underline-offset: 3px;
    margin: 0 6px;
}

.bottom-links a:hover {
    opacity: 0.8;
}

.divider {
    color: #9ca3af;
    margin: 0 4px;
}


/* ================================
   SUB-FOOTER TEXT
================================ */

#subhero_bottom {
    width: 100%;
    text-align: center;
    color: #b8b8b8;
    font-size: 14px;
    margin-top: 4px;
    line-height: 1.5;
}

#subhero_bottom a {
    color: #b8b8b8 !important;
    text-decoration: underline;
    text-underline-offset: 3px;
}

#subhero_bottom a:hover {
    opacity: 0.8;
}
"""


with gr.Blocks() as demo:
    gr.Markdown(
        """
        # MoMask: AI Text-to-Motion Generation
        """,
        elem_id="hero",
    )

    gr.Markdown(
        """
        Turn natural-language motion prompts into 3D animated human motion.
        """,
        elem_id="subhero",
    )

    with gr.Row(elem_classes="main-row"):
        with gr.Column(scale=4):
            prompt = gr.Textbox(
                label="Motion Prompt",
                placeholder="Example: A person walks in a clockwise circle and stops where he began.",
                lines=3,
            )

            with gr.Row():
                submit_btn = gr.Button("Generate Motion", variant="primary")
                clear_btn = gr.Button("Clear")

            gr.Examples(
                examples=[
                    ["Walking in a clockwise circle."],
                    ["A person is running on a treadmill."],
                    ["Walking and then stepping over an object."],
                    ["The person kicks with his right leg and jabs several times."],
                ],
                inputs=prompt,
                label="Example Prompts",
            )

            gr.Markdown("**Status**")

            status = gr.Markdown(
                value="<div class='status-box ready'>Ready.</div>",
                elem_id="status_box",
            )

            gr.Markdown(
                """
                **Notes**
                - Generation can take a little time: ~10–20 seconds.
                - Downloadable MP4: 10 seconds (196 frames) @ 20 FPS.
                """,
            )

        with gr.Column(scale=5):
            video = gr.Video(
                label="Generated Motion",
                autoplay=True,
                elem_id="video_panel",
            )

    gr.HTML(
        """
        <div class="bottom-links">
            <a href="https://www.sahandnamvar.com" target="_blank">Developed by Sahand Namvar</a>
            <span class="divider">|</span>
            <a href="https://github.com/SahandNamvar" target="_blank">GitHub Repository</a>
        </div>
        """,
        elem_id="hero_bottom",
    )

    gr.HTML(
        """
        <div id="subhero_bottom">
            Based on the original
            <a href="https://ericguo5513.github.io/momask/" target="_blank">MoMask model</a>
            by Eric Guo et al.
        </div>
        """
    )

    submit_btn.click(
        fn=generate_motion,
        inputs=prompt,
        outputs=[video, status],
    ).then(
        fn=lambda: gr.update(),
        outputs=video,
        js="""
        () => {
            const panel = document.querySelector('#video_panel');
            if (panel) panel.setAttribute('data-empty', 'false');
        }
        """
    )

    clear_btn.click(
        fn=lambda: ("", None, "<div class='status-box ready'>Ready.</div>"),
        inputs=None,
        outputs=[prompt, video, status],
    ).then(
        fn=lambda: gr.update(),
        outputs=video,
        js="""
        () => {
            const panel = document.querySelector('#video_panel');
            if (panel) panel.setAttribute('data-empty', 'true');
        }
        """
    )

    demo.load(
        fn=None,
        inputs=None,
        outputs=None,
        js="""
        () => {
            const panel = document.querySelector('#video_panel');
            if (panel) panel.setAttribute('data-empty', 'true');
        }
        """
    )

if __name__ == "__main__":
    demo.launch(css=custom_css, theme=gr.themes.Soft())