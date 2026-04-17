# MoMask: AI Text-to-Motion Generation

This project provides a full **Generative AI as a Service application** that converts natural language prompts into human motion animations using the MoMask model.

Users can input a text prompt (e.g., _"A person walks in a circle"_) and receive a rendered 3D animation of the motion.

---

## Demo

The application runs as a web interface powered by Gradio.

- **Input:** Natural language motion prompt
- **Output:** Rendered 3D human motion animation (MP4)

---

## Features

- Text-to-motion generation using MoMask
- Clean 3D motion rendering (custom visualization pipeline)
- Web-based UI with Gradio
- CPU-compatible (no GPU required, but GPU recommended for faster inference)
- Downloadable MP4 output

---

## Project Structure

```
momask-full-pipeline/
├── momask-codes/          # Original MoMask repository (model + inference)
├── momask-colab/          # Colab notebook for testing and development (inference demo)
├── app.py                 # Application (Gradio UI + rendering)
├── requirements.txt
└── README.md
```

---

## Setup Instructions (Local)

### 1. Clone the repository

```bash
git clone https://github.com/SahandNamvar/momask-full-pipeline.git
cd momask-full-pipeline
```

**Note:** The `momask-codes` directory includes the original MoMask codebase along with additional patches required for this project. The `app.py` file handles the Gradio interface and rendering pipeline. To ensure proper functionality, keep the directory structure unchanged. The [original repository](https://github.com/EricGuo5513/momask-codes) does not contain these updates, so be sure to use the version provided here.

---

### 2. Create environment

```bash
conda create -n momask-space python=3.10 -y
conda activate momask-space
```

---

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

---

### 4. Install PyTorch (Apple Silicon / CPU)

```bash
pip install torch torchvision torchaudio
```

---

### 5. (Optional) Download pretrained models

This step is optional. The `app.py` will automatically download on first run.

Navigate to:

```bash
cd momask-codes/checkpoints/t2m
```

Download models manually:

```bash
gdown 1vXS7SHJBgWPt59wupQ5UUzhFObrnGkQ0 -O humanml3d_models.zip
unzip humanml3d_models.zip
```

---

### 6. Run the application

```bash
python app.py
```

Open browser at:

```
http://127.0.0.1:7860
```

---

## Usage

1. Enter a motion prompt
2. Click **Generate Motion**
3. Wait for processing (~10–20 seconds on CPU)
4. View and download the generated animation (MP4, stick figure visualization)

---

## Example Prompts

- Walking in a clockwise circle
- A person is running on a treadmill
- Walking and stepping over an object
- The person kicks with his right leg and jabs

---

## Requirements

- Python 3.10
- Conda (recommended)
- FFmpeg (required for video rendering)

---

## Architecture Overview

```
Text Prompt → MoMask Model → Motion Tokens → Joint Coordinates → Renderer → MP4 Output
```

---

## Implementation Details

### Model

- MoMask (Masked Motion Transformer)
- HumanML3D dataset representation

### Pipeline

1. Text prompt → motion tokens (MoMask)
2. Tokens → joint coordinates (NumPy)
3. Joint data → 3D animation (Matplotlib + FFmpeg)
4. Output → MP4 video

### Key Files

- `gen_t2m.py`: model inference
- `export_clean_video.py`: custom renderer
- `app.py`: Gradio interface

---

## Limitations

- CPU inference is slower (~10–20 seconds)
- Motion length is fixed (~10 seconds @ 20 FPS)
- Visualization is basic (stick figure)

---

## Credits

- MoMask model: https://ericguo5513.github.io/momask/
- Dataset: HumanML3D
- Gradio for UI

---

## Author

**Sahand Namvar**

- Website: https://www.sahandnamvar.com
- GitHub: https://github.com/SahandNamvar

---

## License

This project builds on the MoMask repository and follows its licensing terms.
