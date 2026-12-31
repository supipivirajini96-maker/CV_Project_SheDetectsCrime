import base64
import os
import tempfile
from pathlib import Path

from dash import Dash, dcc, html, Input, Output, State, callback_context, no_update

# =========================
# THEME / STYLE CONSTANTS
# =========================
PRIMARY_PINK = "#ff3366"
PRIMARY_PINK_DARK = "#e52759"
DARK_BG = "#05060b"
CARD_BG = "#101219"
TEXT_MUTED = "#b0b3c1"

app = Dash(__name__, suppress_callback_exceptions=True)
server = app.server  # for deployment (Gunicorn, etc.)

UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)


# =========================
# BACKEND – MODEL HOOK
# =========================

import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as T
import cv2
import numpy as np

LABEL2IDX = {"Normal": 0, "Fighting": 1, "Robbery": 2, "Shooting": 3}
IDX2LABEL = {v: k for k, v in LABEL2IDX.items()}

class ResNetLSTM(nn.Module):
    def __init__(self, lstm_hidden=128, lstm_layers=1, num_classes=4,
                 dropout=0.4, freeze_resnet="full"):
        super().__init__()
        resnet = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
        self.feature_dim = resnet.fc.in_features
        modules = list(resnet.children())[:-1]  # remove fc
        self.resnet = nn.Sequential(*modules)

        # Freezing is not important for inference, but we keep it for compatibility
        if freeze_resnet == "full":
            for p in self.resnet.parameters():
                p.requires_grad = False
        elif freeze_resnet == "partial":
            for name, p in resnet.named_parameters():
                if "layer4" not in name:
                    p.requires_grad = False
                else:
                    p.requires_grad = True
        elif freeze_resnet == "none":
            for p in self.resnet.parameters():
                p.requires_grad = True

        self.lstm = nn.LSTM(
            input_size=self.feature_dim,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(lstm_hidden, 128)
        self.relu = nn.ReLU()
        self.out = nn.Linear(128, num_classes)

    def forward(self, x):
        # x: (B, T, 3, H, W)
        B, T, C, H, W = x.shape
        x = x.view(B * T, C, H, W)
        feats = self.resnet(x)             # (B*T, 2048, 1, 1)
        feats = feats.view(B, T, -1)       # (B, T, 2048)
        out, _ = self.lstm(feats)          # (B, T, hidden)
        last = out[:, -1, :]               # last time step
        x = self.dropout(last)
        x = self.fc1(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.out(x)                    # (B, num_classes)
        return x

# =========================
# Inference configuration
# =========================
SEQ_LEN = 30  
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Same transforms as in training
frame_transform = T.Compose([
    T.ToPILImage(),
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225])
])

# Path to the best model during training
MODEL_PATH = "model/resnet50_lstm_partial_best.pth"  

# These hyperparams must match
model = ResNetLSTM(
    lstm_hidden=128,     # --hidden_dim
    lstm_layers=1,       # --num_layers
    dropout=0.4,         # --dropout
    freeze_resnet="full" # freeze mode used when training this file
).to(device)

# Load weights
state_dict = torch.load(MODEL_PATH, map_location=device)
model.load_state_dict(state_dict)
model.eval()  

#Convert a video file into a tensor

def sample_indices(total_frames, seq_len):
    if total_frames <= 0:
        return np.array([0] * seq_len, dtype=int)
    if total_frames < seq_len:
        idxs = np.linspace(0, total_frames - 1, total_frames).astype(int)
        extra = np.full((seq_len - total_frames,), idxs[-1], dtype=int)
        return np.concatenate([idxs, extra])
    return np.linspace(0, total_frames - 1, seq_len).astype(int)


def video_to_tensor(video_path, seq_len=SEQ_LEN):
    """
    Read a video from disk and return a tensor of shape (1, T, 3, 224, 224)
    ready for the model.
    """
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if cap is not None else 0
    idxs = sample_indices(total, seq_len)

    frames = []
    for idx in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ret, frame = cap.read()
        if not ret:
            continue
        frame = frame[:, :, ::-1]  # BGR -> RGB
        try:
            frame_t = frame_transform(frame)
            frames.append(frame_t)
        except Exception:
            continue

    if cap is not None:
        cap.release()

    # Handle edge cases
    if len(frames) == 0:
        frames = [torch.zeros(3, 224, 224, dtype=torch.float) for _ in range(seq_len)]
    elif len(frames) < seq_len:
        pad = [frames[-1]] * (seq_len - len(frames))
        frames += pad

    frames = torch.stack(frames)          # (T, 3, 224, 224)
    frames = frames.unsqueeze(0)          # (1, T, 3, 224, 224) -> batch size 1
    return frames.to(device)

@torch.no_grad()
def classify_video(video_path: str):
    """
    Run the trained ResNetLSTM on a single video file.

    Returns:
        label_str: one of ["Normal", "Fighting", "Robbery", "Shooting"]
        confidence: float in [0, 1]
    """
    # 1) Convert video to tensor
    x = video_to_tensor(video_path, seq_len=SEQ_LEN)  # (1, T, 3, 224, 224)

    # 2) Forward pass
    logits = model(x)              # (1, num_classes)
    probs = torch.softmax(logits, dim=1)[0]  # (num_classes,)

    # 3) Get predicted class + confidence
    idx = int(torch.argmax(probs).item())
    label_str = IDX2LABEL[idx]
    confidence = float(probs[idx].item())

    return label_str, confidence


# =========================
# REUSABLE COMPONENTS
# =========================
def logo_and_brand():
    return html.Div(
        [
            html.Div(
                "🛡️",
                style={
                    "display": "inline-flex",
                    "justifyContent": "center",
                    "alignItems": "center",
                    "width": "32px",
                    "height": "32px",
                    "borderRadius": "999px",
                    "border": f"2px solid {PRIMARY_PINK}",
                    "fontSize": "18px",
                    "marginRight": "10px",
                },
            ),
            html.Span(
                "SheDetects Crime",
                style={
                    "fontSize": "20px",
                    "fontWeight": "600",
                    "color": "white",
                },
            ),
        ],
        style={
            "display": "flex",
            "alignItems": "center",
        },
    )


def feature_card(icon, title, desc):
    return html.Div(
        [
            html.Div(
                icon,
                style={
                    "fontSize": "28px",
                    "marginBottom": "16px",
                    "color": PRIMARY_PINK,
                },
            ),
            html.H3(
                title,
                style={
                    "color": "white",
                    "fontSize": "20px",
                    "marginBottom": "8px",
                },
            ),
            html.P(
                desc,
                style={
                    "color": TEXT_MUTED,
                    "fontSize": "14px",
                    "maxWidth": "260px",
                    "margin": "0 auto",
                },
            ),
        ],
        style={
            "background": CARD_BG,
            "borderRadius": "20px",
            "padding": "32px 24px",
            "textAlign": "center",
            "boxShadow": "0 16px 40px rgba(0,0,0,0.4)",
            "border": "1px solid rgba(255,255,255,0.04)",
            "width": "280px",
        },
    )


def result_box(label, confidence):
    """
    Create the detection result UI.
    - For Normal -> green theme + tick icon.
    - For others -> orange theme + exclamation icon (as in screenshots).
    """
    is_normal = label.lower() == "normal"

    if is_normal:
        main_color = "#2ecc71"
        bg_color = "rgba(46, 204, 113, 0.08)"
        icon_char = "✓"
    else:
        main_color = "#ffa726"
        bg_color = "rgba(255, 167, 38, 0.08)"
        icon_char = "!"

    return html.Div(
        [
            html.Div(
                [
                    html.Div(
                        icon_char,
                        style={
                            "width": "72px",
                            "height": "72px",
                            "borderRadius": "999px",
                            "border": f"4px solid {main_color}",
                            "display": "flex",
                            "alignItems": "center",
                            "justifyContent": "center",
                            "fontSize": "36px",
                            "fontWeight": "700",
                            "color": main_color,
                            "marginBottom": "16px",
                        },
                    ),
                    html.H2(
                        "Detection Result",
                        style={
                            "color": "white",
                            "fontSize": "26px",
                            "marginBottom": "8px",
                        },
                    ),
                    html.H3(
                        label,
                        style={
                            "color": main_color,
                            "fontSize": "22px",
                            "marginBottom": "8px",
                        },
                    ),
                    html.P(
                        f"Confidence: {confidence * 100:.1f}%",
                        style={"color": TEXT_MUTED, "fontSize": "15px"},
                    ),
                ],
                style={
                    "textAlign": "center",
                },
            )
        ],
        style={
            "marginTop": "32px",
            "padding": "40px 24px",
            "borderRadius": "20px",
            "background": bg_color,
            "border": f"1px solid {main_color}33",
            "boxShadow": "0 16px 40px rgba(0,0,0,0.6)",
        },
    )


# =========================
# PAGE LAYOUTS
# =========================
home_layout = html.Div(
    [
        # Top nav
        html.Div(
            logo_and_brand(),
            style={
                "position": "fixed",
                "top": "16px",
                "left": "32px",
                "zIndex": 1000,
            },
        ),

        html.Div(
            [
                # Centered hero
                html.Div(
                    [
                        html.H1(
                            "SheDetects Crime",
                            style={
                                "color": "white",
                                "fontSize": "52px",
                                "textAlign": "center",
                                "marginBottom": "16px",
                            },
                        ),
                        html.P(
                            '"Because safety knows no gender, and vigilance recognizes no bounds. '
                            'She watches, she analyzes, she protects."',
                            style={
                                "color": TEXT_MUTED,
                                "textAlign": "center",
                                "fontSize": "16px",
                                "maxWidth": "700px",
                                "margin": "0 auto 40px auto",
                            },
                        ),
                        html.Div(
                            [
                                feature_card(
                                    "🎥",
                                    "Video Analysis",
                                    "Upload CCTV or surveillance footage for instant, AI-assisted insights.",
                                ),
                                feature_card(
                                    "🛡️",
                                    "Real-time Detection",
                                    "Flag potential threats in just a few seconds using advanced models.",
                                ),
                                feature_card(
                                    "⚠️",
                                    "Multi-class Recognition",
                                    "Classify Normal activity, Robbery, Fighting, or Shooting in a single pass.",
                                ),
                            ],
                            style={
                                "display": "flex",
                                "gap": "24px",
                                "justifyContent": "center",
                                "flexWrap": "wrap",
                                "marginBottom": "48px",
                            },
                        ),
                        html.Div(
                            dcc.Link(
                                html.Button(
                                    "Start Detection  ➜",
                                    id="start-detection-btn",
                                    style={
                                        "background": PRIMARY_PINK,
                                        "color": "white",
                                        "border": "none",
                                        "padding": "16px 40px",
                                        "borderRadius": "999px",
                                        "fontSize": "16px",
                                        "fontWeight": "600",
                                        "cursor": "pointer",
                                        "boxShadow": "0 12px 30px rgba(255,51,102,0.4)",
                                    },
                                ),
                                href="/analyze",
                                style={"textDecoration": "none"},
                            ),
                            style={"textAlign": "center"},
                        ),
                    ],
                    style={
                        "maxWidth": "1100px",
                        "margin": "120px auto 40px auto",
                        "padding": "24px",
                    },
                )
            ]
        ),
    ],
    style={
        "minHeight": "100vh",
        "background": "radial-gradient(circle at top, #1a1b28 0, #05060b 55%)",
        "fontFamily": "system-ui, -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif",
    },
)

analyze_layout = html.Div(
    [
        # Top bar: logo left, back link right
        html.Div(
            [
                logo_and_brand(),
                dcc.Link(
                    "← Back to Home",
                    href="/",
                    style={
                        "color": TEXT_MUTED,
                        "fontSize": "14px",
                        "textDecoration": "none",
                    },
                ),
            ],
            style={
                "display": "flex",
                "justifyContent": "space-between",
                "alignItems": "center",
                "padding": "18px 32px 0 32px",
            },
        ),

        html.Div(
            [
                html.H1(
                    "Crime Detection Analysis",
                    style={
                        "color": "white",
                        "textAlign": "center",
                        "fontSize": "36px",
                        "marginTop": "40px",
                        "marginBottom": "8px",
                    },
                ),
                html.P(
                    "Upload a video to analyze and detect potential criminal activity.",
                    style={
                        "color": TEXT_MUTED,
                        "textAlign": "center",
                        "marginBottom": "40px",
                    },
                ),

                html.Div(
                    [
                        # Upload area + video display
                        html.Div(
                            [
                                html.H3(
                                    "Upload Video",
                                    style={
                                        "color": "white",
                                        "fontSize": "18px",
                                        "marginBottom": "4px",
                                    },
                                ),
                                html.P(
                                    "Select a video file to analyze for criminal activity",
                                    style={
                                        "color": TEXT_MUTED,
                                        "fontSize": "14px",
                                        "marginBottom": "16px",
                                    },
                                ),
                                dcc.Upload(
                                    id="upload-video",
                                    children=html.Div(
                                        [
                                            html.Div(
                                                "⤓",
                                                style={
                                                    "fontSize": "38px",
                                                    "marginBottom": "8px",
                                                },
                                            ),
                                            html.Div(
                                                "Click to upload or drag and drop",
                                                style={"fontSize": "14px"},
                                            ),
                                            html.Div(
                                                "MP4, AVI, MOV, or WebM (MAX. 100MB)",
                                                style={
                                                    "fontSize": "12px",
                                                    "opacity": 0.7,
                                                    "marginTop": "4px",
                                                },
                                            ),
                                        ],
                                        style={"color": TEXT_MUTED},
                                    ),
                                    style={
                                        "borderWidth": "2px",
                                        "borderStyle": "dashed",
                                        "borderRadius": "16px",
                                        "borderColor": "rgba(255,255,255,0.16)",
                                        "padding": "40px 20px",
                                        "textAlign": "center",
                                        "background": "rgba(8,10,20,0.8)",
                                        "cursor": "pointer",
                                    },
                                    multiple=False,
                                ),
                                html.Div(
                                    id="video-preview",
                                    style={"marginTop": "24px"},
                                ),
                                html.Div(
                                    [
                                        html.Button(
                                            "Analyze Video",
                                            id="analyze-btn",
                                            n_clicks=0,
                                            disabled=True,
                                            style={
                                                "marginTop": "24px",
                                                "background": PRIMARY_PINK,
                                                "color": "white",
                                                "border": "none",
                                                "padding": "14px 32px",
                                                "borderRadius": "999px",
                                                "fontSize": "15px",
                                                "fontWeight": "600",
                                                "cursor": "pointer",
                                                "opacity": 0.7,
                                            },
                                        )
                                    ],
                                    style={"textAlign": "center", "marginBottom": "8px"},
                                ),
                                html.Div(
                                    id="upload-helper",
                                    style={
                                        "textAlign": "center",
                                        "color": TEXT_MUTED,
                                        "fontSize": "12px",
                                    },
                                ),
                            ],
                            style={"marginBottom": "24px"},
                        ),

                        dcc.Loading(
                            id="loading-result",
                            type="default",
                            color=PRIMARY_PINK,
                            children=html.Div(
                                id="result-container",
                                style={"marginTop": "8px"},
                            ),
                        ),
                    ],
                    style={
                        "background": CARD_BG,
                        "borderRadius": "24px",
                        "padding": "28px 28px 40px 28px",
                        "maxWidth": "920px",
                        "margin": "0 auto 60px auto",
                        "boxShadow": "0 18px 40px rgba(0,0,0,0.6)",
                        "border": "1px solid rgba(255,255,255,0.06)",
                    },
                ),
            ]
        ),

        # Store for base64-encoded video contents
        dcc.Store(id="stored-video"),
    ],
    style={
        "minHeight": "100vh",
        "background": "radial-gradient(circle at top, #1a1b28 0, #05060b 55%)",
        "fontFamily": "system-ui, -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif",
        "paddingBottom": "40px",
    },
)


# =========================
# APP LAYOUT WITH ROUTING
# =========================
app.layout = html.Div(
    [
        dcc.Location(id="url", refresh=False),
        html.Div(id="page-content"),
    ]
)


@app.callback(Output("page-content", "children"), Input("url", "pathname"))
def display_page(pathname):
    if pathname == "/analyze":
        return analyze_layout
    return home_layout


# =========================
# CALLBACK: HANDLE UPLOAD
# =========================
@app.callback(
    Output("video-preview", "children"),
    Output("stored-video", "data"),
    Output("analyze-btn", "disabled"),
    Output("analyze-btn", "style"),
    Output("upload-helper", "children"),
    Input("upload-video", "contents"),
    State("upload-video", "filename"),
)
def handle_upload(contents, filename):
    if contents is None:
        # Nothing uploaded yet
        default_style = {
            "marginTop": "24px",
            "background": PRIMARY_PINK,
            "color": "white",
            "border": "none",
            "padding": "14px 32px",
            "borderRadius": "999px",
            "fontSize": "15px",
            "fontWeight": "600",
            "cursor": "not-allowed",
            "opacity": 0.7,
        }
        return no_update, None, True, default_style, ""

    # Show video preview using the base64 content
    video_component = html.Div(
        [
            html.Video(
                src=contents,
                controls=True,
                style={
                    "width": "100%",
                    "maxHeight": "420px",
                    "borderRadius": "16px",
                    "marginTop": "16px",
                    "backgroundColor": "black",
                },
            ),
            html.Div(
                f"{filename} ",
                style={
                    "marginTop": "4px",
                    "color": TEXT_MUTED,
                    "fontSize": "12px",
                },
            ),
        ]
    )

    # Enable button + update style
    enabled_style = {
        "marginTop": "24px",
        "background": PRIMARY_PINK,
        "color": "white",
        "border": "none",
        "padding": "14px 32px",
        "borderRadius": "999px",
        "fontSize": "15px",
        "fontWeight": "600",
        "cursor": "pointer",
        "opacity": 1.0,
        "boxShadow": "0 12px 30px rgba(255,51,102,0.4)",
    }

    helper_text = "Video ready. Click “Analyze Video” to run detection."

    return video_component, contents, False, enabled_style, helper_text


# =========================
# CALLBACK: ANALYZE VIDEO
# =========================
@app.callback(
    Output("result-container", "children"),
    Input("analyze-btn", "n_clicks"),
    State("stored-video", "data"),
    prevent_initial_call=True,
)
def analyze_video(n_clicks, stored_contents):
    if not stored_contents:
        return html.Div(
            "Please upload a video before analyzing.",
            style={"color": TEXT_MUTED, "marginTop": "16px", "textAlign": "center"},
        )

    # Decode base64 data and store to a temp file
    content_type, content_string = stored_contents.split(",", 1)
    video_bytes = base64.b64decode(content_string)

    # Create temp file in UPLOAD_DIR so ML code can access it by path
    with tempfile.NamedTemporaryFile(
        delete=False, suffix=".mp4", dir=UPLOAD_DIR
    ) as tmp:
        tmp.write(video_bytes)
        temp_path = tmp.name

    # Run ML model
    try:
        label, confidence = classify_video(temp_path)
    finally:
        
        try:
            os.remove(temp_path)
        except OSError:
            pass

    # Build UI result box
    return result_box(label, confidence)


# =========================
# MAIN
# =========================
if __name__ == "__main__":

    app.run(host="127.0.0.1", port=8050, debug=True)
