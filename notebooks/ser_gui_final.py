import tkinter as tk
from tkinter import filedialog, messagebox
from tkinter import ttk
import numpy as np
import librosa
from keras.utils import pad_sequences
from keras.models import load_model
import pickle
import pygame
import os
import sounddevice as sd
import soundfile as sf
import tempfile
import threading


# ============================================================
# Configuration
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(BASE_DIR, "ser_lstm_model.h5")
ENCODER_PATH = os.path.join(BASE_DIR, "label_encoder.pkl")

WINDOW_WIDTH = 760
WINDOW_HEIGHT = 700

BG_COLOR = "#F5F7FB"
CARD_COLOR = "#FFFFFF"
PRIMARY = "#5B5FEF"
PRIMARY_DARK = "#4548C8"
SECONDARY = "#7C3AED"
TEXT_DARK = "#1F2937"
TEXT_GRAY = "#6B7280"
BORDER = "#E5E7EB"
SUCCESS = "#16A34A"
SUCCESS_BG = "#ECFDF3"
ORANGE = "#F59E0B"
RED = "#DC2626"


# ============================================================
# Load Model and Encoder
# ============================================================

try:
    model = load_model(MODEL_PATH)

    with open(ENCODER_PATH, "rb") as f:
        le = pickle.load(f)

except Exception as e:
    temp_root = tk.Tk()
    temp_root.withdraw()

    messagebox.showerror(
        "Model Loading Error",
        f"Unable to load the trained model or label encoder.\n\n{e}"
    )

    temp_root.destroy()
    raise SystemExit


# ============================================================
# Audio Feature Extraction
# ============================================================

def extract_features(file_path, max_len=174):
    y, sr = librosa.load(
        file_path,
        duration=3,
        offset=0.5
    )

    mfcc = librosa.feature.mfcc(
        y=y,
        sr=sr,
        n_mfcc=40
    )

    return mfcc.T


# ============================================================
# Global Variables
# ============================================================

selected_audio = None
is_recording = False


# ============================================================
# Helper Functions
# ============================================================

def set_status(text, color=TEXT_GRAY):
    status_label.config(
        text=text,
        foreground=color
    )


def update_result(emotion, confidence):
    result_label.config(
        text=emotion.capitalize(),
        foreground=SUCCESS
    )

    confidence_label.config(
        text=f"Confidence: {confidence:.1f}%"
    )

    result_card.config(
        highlightbackground="#BBF7D0",
        highlightcolor="#BBF7D0"
    )


def clear_result():
    result_label.config(
        text="Waiting for prediction...",
        foreground=TEXT_GRAY
    )

    confidence_label.config(
        text="Select an audio file or record your voice"
    )


# ============================================================
# Choose Audio
# ============================================================

def choose_audio():
    global selected_audio

    file_path = filedialog.askopenfilename(
        title="Select Audio File",
        filetypes=[
            ("WAV Audio", "*.wav"),
            ("All Audio Files", "*.wav *.mp3 *.flac *.ogg")
        ]
    )

    if file_path:

        selected_audio = file_path

        filename = os.path.basename(file_path)

        file_name_label.config(
            text=filename,
            foreground=TEXT_DARK
        )

        file_path_label.config(
            text=file_path
        )

        play_button.config(state="normal")
        predict_button.config(state="normal")

        clear_result()

        set_status(
            "Audio file selected successfully",
            SUCCESS
        )


# ============================================================
# Play Audio
# ============================================================

def play_audio():

    if not selected_audio:
        messagebox.showwarning(
            "No Audio",
            "Please select an audio file first."
        )
        return

    try:

        pygame.mixer.init()

        pygame.mixer.music.load(selected_audio)

        pygame.mixer.music.play()

        set_status(
            "Playing audio...",
            PRIMARY
        )

    except Exception as e:

        messagebox.showerror(
            "Playback Error",
            f"Unable to play audio.\n\n{e}"
        )


# ============================================================
# Prediction
# ============================================================

def predict_emotion(audio_path):

    try:

        set_status(
            "Analyzing audio...",
            PRIMARY
        )

        mfcc = extract_features(audio_path)

        mfcc = pad_sequences(
            [mfcc],
            maxlen=174,
            dtype="float32",
            padding="post"
        )

        prediction = model.predict(
            mfcc,
            verbose=0
        )

        predicted_index = np.argmax(prediction)

        emotion = le.inverse_transform(
            [predicted_index]
        )[0]

        confidence = float(
            np.max(prediction) * 100
        )

        # Tkinter UI updates must happen on main thread
        root.after(
            0,
            lambda: update_prediction_ui(
                emotion,
                confidence
            )
        )

    except Exception as e:

        root.after(
            0,
            lambda: prediction_error(e)
        )


def update_prediction_ui(emotion, confidence):

    update_result(
        emotion,
        confidence
    )

    set_status(
        "Prediction completed",
        SUCCESS
    )


def prediction_error(error):

    set_status(
        "Prediction failed",
        RED
    )

    messagebox.showerror(
        "Prediction Error",
        f"Error predicting emotion:\n\n{error}"
    )


# ============================================================
# Predict Selected Audio
# ============================================================

def predict_selected():

    if not selected_audio:

        messagebox.showwarning(
            "No Audio",
            "Please select an audio file first."
        )

        return

    predict_button.config(
        state="disabled"
    )

    threading.Thread(
        target=predict_emotion,
        args=(selected_audio,),
        daemon=True
    ).start()

    root.after(
        2000,
        lambda: predict_button.config(state="normal")
    )


# ============================================================
# Recording
# ============================================================

def record_and_predict():

    global is_recording

    if is_recording:
        return

    is_recording = True

    duration = 3
    fs = 22050

    record_button.config(
        state="disabled",
        text="Recording..."
    )

    set_status(
        "Recording from microphone...",
        ORANGE
    )

    clear_result()

    def record_thread():

        try:

            recording = sd.rec(
                int(duration * fs),
                samplerate=fs,
                channels=1,
                dtype="float32"
            )

            sd.wait()

            temp_file = tempfile.NamedTemporaryFile(
                delete=False,
                suffix=".wav"
            )

            temp_path = temp_file.name

            temp_file.close()

            sf.write(
                temp_path,
                recording,
                fs
            )

            predict_emotion(temp_path)

            os.unlink(temp_path)

        except Exception as e:

            root.after(
                0,
                lambda: messagebox.showerror(
                    "Recording Error",
                    f"Recording failed:\n\n{e}"
                )
            )

            root.after(
                0,
                lambda: set_status(
                    "Recording failed",
                    RED
                )
            )

        finally:

            root.after(
                0,
                finish_recording
            )

    threading.Thread(
        target=record_thread,
        daemon=True
    ).start()


def finish_recording():

    global is_recording

    is_recording = False

    record_button.config(
        state="normal",
        text="  Record & Predict  "
    )


# ============================================================
# Button Hover Effects
# ============================================================

def add_hover(button, normal_color, hover_color):

    def on_enter(event):
        button.config(
            background=hover_color
        )

    def on_leave(event):
        button.config(
            background=normal_color
        )

    button.bind(
        "<Enter>",
        on_enter
    )

    button.bind(
        "<Leave>",
        on_leave
    )


# ============================================================
# Main Window
# ============================================================

root = tk.Tk()

root.title("Speech Emotion Recognition")

root.geometry(
    f"{WINDOW_WIDTH}x{WINDOW_HEIGHT}"
)

root.resizable(
    False,
    False
)

root.configure(
    bg=BG_COLOR
)


# ============================================================
# Fonts
# ============================================================

FONT_TITLE = (
    "Segoe UI",
    25,
    "bold"
)

FONT_SUBTITLE = (
    "Segoe UI",
    11
)

FONT_SECTION = (
    "Segoe UI",
    13,
    "bold"
)

FONT_NORMAL = (
    "Segoe UI",
    10
)

FONT_BUTTON = (
    "Segoe UI",
    10,
    "bold"
)

FONT_RESULT = (
    "Segoe UI",
    25,
    "bold"
)


# ============================================================
# Header
# ============================================================

header = tk.Frame(
    root,
    bg=BG_COLOR
)

header.pack(
    fill="x",
    padx=45,
    pady=(30, 10)
)

title_label = tk.Label(
    header,
    text="Speech Emotion Recognition",
    font=FONT_TITLE,
    bg=BG_COLOR,
    fg=TEXT_DARK
)

title_label.pack(
    anchor="w"
)

subtitle_label = tk.Label(
    header,
    text="Analyze speech and detect emotions using deep learning",
    font=FONT_SUBTITLE,
    bg=BG_COLOR,
    fg=TEXT_GRAY
)

subtitle_label.pack(
    anchor="w",
    pady=(4, 0)
)


# ============================================================
# Audio Card
# ============================================================

audio_card = tk.Frame(
    root,
    bg=CARD_COLOR,
    highlightbackground=BORDER,
    highlightthickness=1
)

audio_card.pack(
    fill="x",
    padx=45,
    pady=15
)

audio_title = tk.Label(
    audio_card,
    text="  Audio Input",
    font=FONT_SECTION,
    bg=CARD_COLOR,
    fg=TEXT_DARK
)

audio_title.pack(
    anchor="w",
    padx=20,
    pady=(18, 10)
)


# File row

file_row = tk.Frame(
    audio_card,
    bg="#F9FAFB",
    highlightbackground=BORDER,
    highlightthickness=1
)

file_row.pack(
    fill="x",
    padx=20,
    pady=(0, 15)
)


file_icon = tk.Label(
    file_row,
    text="AUDIO",
    font=("Segoe UI", 8, "bold"),
    bg="#EDE9FE",
    fg=SECONDARY,
    padx=10,
    pady=7
)

file_icon.pack(
    side="left",
    padx=12,
    pady=12
)


file_info = tk.Frame(
    file_row,
    bg="#F9FAFB"
)

file_info.pack(
    side="left",
    fill="x",
    expand=True
)


file_name_label = tk.Label(
    file_info,
    text="No audio selected",
    font=("Segoe UI", 10, "bold"),
    bg="#F9FAFB",
    fg=TEXT_GRAY
)

file_name_label.pack(
    anchor="w"
)


file_path_label = tk.Label(
    file_info,
    text="Choose a WAV, MP3, FLAC or OGG file",
    font=("Segoe UI", 8),
    bg="#F9FAFB",
    fg=TEXT_GRAY
)

file_path_label.pack(
    anchor="w",
    pady=(2, 0)
)


choose_button = tk.Button(
    file_row,
    text="Choose Audio",
    command=choose_audio,
    bg=PRIMARY,
    fg="white",
    activebackground=PRIMARY_DARK,
    activeforeground="white",
    font=FONT_BUTTON,
    relief="flat",
    cursor="hand2",
    padx=18,
    pady=9,
    borderwidth=0
)

choose_button.pack(
    side="right",
    padx=12
)

add_hover(
    choose_button,
    PRIMARY,
    PRIMARY_DARK
)


# ============================================================
# Action Buttons
# ============================================================

action_frame = tk.Frame(
    root,
    bg=BG_COLOR
)

action_frame.pack(
    fill="x",
    padx=45,
    pady=5
)


play_button = tk.Button(
    action_frame,
    text="▶  Play Audio",
    command=play_audio,
    bg="#FFF7ED",
    fg="#C2410C",
    activebackground="#FFEDD5",
    activeforeground="#9A3412",
    font=FONT_BUTTON,
    relief="flat",
    cursor="hand2",
    padx=20,
    pady=12,
    state="disabled",
    borderwidth=0
)

play_button.pack(
    side="left",
    fill="x",
    expand=True,
    padx=(0, 7)
)


predict_button = tk.Button(
    action_frame,
    text="🔮  Predict Emotion",
    command=predict_selected,
    bg="#CDE8DF",
    fg="#020000",
    activebackground="#CDE8DF",
    activeforeground="#020000",
    font=("Segoe UI", 11, "bold"),
    relief="flat",
    cursor="hand2",
    padx=20,
    pady=12,
    state="disabled",
    borderwidth=0
)

predict_button.pack(
    side="left",
    fill="x",
    expand=True,
    padx=(7, 0)
)

add_hover(
    predict_button,
    "#CDE8DF",
    "#B7DCCE"
)


# ============================================================
# Recording Card
# ============================================================

record_card = tk.Frame(
    root,
    bg=CARD_COLOR,
    highlightbackground=BORDER,
    highlightthickness=1
)

record_card.pack(
    fill="x",
    padx=45,
    pady=15
)


record_title = tk.Label(
    record_card,
    text="Live Voice Detection",
    font=FONT_SECTION,
    bg=CARD_COLOR,
    fg=TEXT_DARK
)

record_title.pack(
    pady=(16, 2)
)


record_description = tk.Label(
    record_card,
    text="Record a 3-second voice sample and predict the emotion",
    font=("Segoe UI", 9),
    bg=CARD_COLOR,
    fg=TEXT_GRAY
)

record_description.pack(
    pady=(0, 12)
)


record_button = tk.Button(
    record_card,
    text="  Record & Predict  ",
    command=record_and_predict,
    bg=SECONDARY,
    fg="white",
    activebackground="#6D28D9",
    activeforeground="white",
    font=("Segoe UI", 11, "bold"),
    relief="flat",
    cursor="hand2",
    padx=25,
    pady=11,
    borderwidth=0
)

record_button.pack(
    pady=(0, 17)
)

add_hover(
    record_button,
    SECONDARY,
    "#6D28D9"
)


# ============================================================
# Prediction Result Card
# ============================================================

result_card = tk.Frame(
    root,
    bg=CARD_COLOR,
    highlightbackground=BORDER,
    highlightthickness=1
)

result_card.pack(
    fill="x",
    padx=45,
    pady=(0, 10)
)


result_header = tk.Label(
    result_card,
    text="PREDICTION RESULT",
    font=("Segoe UI", 9, "bold"),
    bg=CARD_COLOR,
    fg=TEXT_GRAY
)

result_header.pack(
    pady=(16, 5)
)


result_label = tk.Label(
    result_card,
    text="Waiting for prediction...",
    font=FONT_RESULT,
    bg=CARD_COLOR,
    fg=TEXT_GRAY
)

result_label.pack(
    pady=(2, 0)
)


confidence_label = tk.Label(
    result_card,
    text="Select an audio file or record your voice",
    font=("Segoe UI", 10),
    bg=CARD_COLOR,
    fg=TEXT_GRAY
)

confidence_label.pack(
    pady=(2, 15)
)


# ============================================================
# Status Bar
# ============================================================

status_frame = tk.Frame(
    root,
    bg=BG_COLOR
)

status_frame.pack(
    fill="x",
    padx=45
)


status_label = tk.Label(
    status_frame,
    text="Ready",
    font=("Segoe UI", 9),
    bg=BG_COLOR,
    fg=TEXT_GRAY
)

status_label.pack(
    side="left"
)


# ============================================================
# Footer
# ============================================================

footer_label = tk.Label(
    root,
    text="Speech Emotion Recognition  •  Deep Learning",
    font=("Segoe UI", 8),
    bg=BG_COLOR,
    fg="#9CA3AF"
)

footer_label.pack(
    side="bottom",
    pady=10
)


# ============================================================
# Start Application
# ============================================================

root.mainloop()