"""Generate a short narrated slide video for trying the app (Windows: uses the built-in speech synthesizer).

    python scripts/make_demo_video.py demo.mp4
"""
from __future__ import annotations

import subprocess
import sys
import tempfile
import wave
from pathlib import Path

import av
import cv2
import numpy as np

SLIDES = [
    ("Pour-Over Coffee in 4 Steps", ["A quick visual guide"],
     "Welcome. In this short guide you will learn how to brew pour-over coffee in four simple steps."),
    ("Step 1: Weigh and Grind", ["20 g coffee", "Medium-fine grind", "Ratio 1 : 16"],
     "First, weigh twenty grams of coffee and grind it medium fine. We use a ratio of one to sixteen."),
    ("Step 2: Heat the Water", ["320 g water", "93 to 96 degrees C"],
     "Next, heat three hundred and twenty grams of water to between ninety three and ninety six degrees."),
    ("Step 3: Bloom", ["Pour 40 g", "Wait 30 seconds"],
     "Pour forty grams of water to bloom the coffee, then wait thirty seconds so the gases can escape."),
    ("Step 4: Pour and Serve", ["Slow circles", "Total time about 3 minutes"],
     "Finally, pour the rest in slow circles. The whole brew should take about three minutes. Enjoy."),
]
W, H, FPS = 1280, 720, 10


def speak(text: str, out: Path) -> None:
    script = ("Add-Type -AssemblyName System.Speech; $s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
              f"$s.Rate = 0; $s.SetOutputToWaveFile('{out}'); $s.Speak(@'\n{text}\n'@); $s.Dispose()")
    subprocess.run(["powershell", "-NoProfile", "-Command", script], check=True)


def slide_image(title: str, bullets: list[str], index: int) -> np.ndarray:
    img = np.zeros((H, W, 3), np.uint8)
    img[:] = (48, 32, 24)
    cv2.rectangle(img, (0, 0), (W, 110), (90, 60, 40), -1)
    cv2.putText(img, title, (60, 75), cv2.FONT_HERSHEY_DUPLEX, 1.6, (255, 255, 255), 2, cv2.LINE_AA)
    for i, line in enumerate(bullets):
        cv2.putText(img, f"- {line}", (90, 230 + i * 90), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (200, 230, 255), 3,
                    cv2.LINE_AA)
    cv2.putText(img, f"{index + 1}/{len(SLIDES)}", (W - 140, H - 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                (160, 160, 160), 2, cv2.LINE_AA)
    return img


def main(out: Path) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        clips = []
        for i, (_, _, narration) in enumerate(SLIDES):
            wav = Path(tmp) / f"s{i}.wav"
            speak(narration, wav)
            with wave.open(str(wav)) as w:
                rate, channels = w.getframerate(), w.getnchannels()
                pcm = np.frombuffer(w.readframes(w.getnframes()), np.int16).reshape(-1, channels)[:, 0]
            pcm = np.concatenate([pcm, np.zeros(int(rate * 0.8), np.int16)])
            clips.append((pcm, rate))

        container = av.open(str(out), "w")
        vstream = container.add_stream("mpeg4", rate=FPS)
        vstream.width, vstream.height, vstream.pix_fmt = W, H, "yuv420p"
        vstream.bit_rate = 2_000_000
        rate = clips[0][1]
        astream = container.add_stream("aac", rate=rate)
        astream.layout = "mono"

        for i, ((title, bullets, _), (pcm, _)) in enumerate(zip(SLIDES, clips)):
            frame_bgr = slide_image(title, bullets, i)
            for _ in range(int(round(len(pcm) / rate * FPS))):
                frame = av.VideoFrame.from_ndarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB), format="rgb24")
                for packet in vstream.encode(frame):
                    container.mux(packet)
        audio = np.concatenate([c[0] for c in clips])
        step = 1024
        for start in range(0, len(audio), step):
            chunk = audio[start:start + step]
            aframe = av.AudioFrame.from_ndarray(chunk.reshape(1, -1), format="s16", layout="mono")
            aframe.sample_rate = rate
            for packet in astream.encode(aframe):
                container.mux(packet)
        for stream in (vstream, astream):
            for packet in stream.encode(None):
                container.mux(packet)
        container.close()
    print(f"Wrote {out}")


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "demo.mp4").resolve())
