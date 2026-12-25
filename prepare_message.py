"""Role 2: recording -> mono -> cut to MAX_SECONDS -> 4 kHz -> 100 kHz.
Usage: python prepare_message.py recording/my_voice.m4a"""
import glob, os, sys
import numpy as np
from scipy.signal import resample_poly
from utils import *


def find_recording():
    files = [f for f in sorted(glob.glob(path("recording", "*"))) if f.lower().endswith((".wav", ".m4a", ".mp3", ".aac", ".ogg", ".opus", ".3gp"))]
    real = [f for f in files if "PLACEHOLDER" not in f]
    if not files:
        raise SystemExit("Put the phone recording in the recording/ folder first.")
    return (real or files)[0]


def main(fname=None):
    fname = fname or find_recording()
    fs, x = load_audio(fname)
    raw_len = len(x) / fs
    if raw_len < 10:
        print(f"WARNING: the recording is only {raw_len:.1f} s, the project asks for 10 s")
    x = x[:MAX_SECONDS * fs]
    x = x - x.mean()
    g = np.gcd(FS, fs)
    up = resample_poly(x, FS // g, fs // g)          # upsample first
    m = lowpass(up, 3600, W)                         # then band-limit: stop band starts at 4 kHz
    m = m - m.mean()
    m = m / np.max(np.abs(m))                        # peak = 1, so the factor in front of it is the modulation index
    np.savez_compressed(path("message_100k.npz"), m=m)
    save_audio("01_message_4kHz.wav", m)

    fig, ax = plt.subplots(2, 1, figsize=(6.5, 4.6))
    ax[0].plot(np.arange(len(m)) / FS, m, color=BLUE, lw=.4)
    ax[0].set(xlabel="Time (s)", ylabel="Amplitude (norm.)", title="Band-limited message x(t)", xlim=(0, len(m) / FS))
    s = up / np.max(np.abs(up))
    for sig, c, l in ((s, GREY, "Recording"), (m, BLUE, "After 4 kHz low-pass")):
        f, p = psd_db(sig)
        ax[1].plot(f / 1e3, p, color=c, label=l, lw=1.2)
    ax[1].axvline(4, color=RED, ls="--", lw=1)
    ax[1].set(xlim=(0, 12), ylim=(-130, -20), xlabel="Frequency (kHz)", ylabel="PSD (dB/Hz)")
    ax[1].legend()
    save_fig(fig, "fig1_message.png")

    f, p = welch(m, FS, nperseg=8192)
    put_results(recording=os.path.basename(fname), placeholder="PLACEHOLDER" in fname, fs_rec=int(fs),
                raw_seconds=raw_len, used_seconds=len(m) / FS, msg_power=float(np.mean(m ** 2)),
                up=int(FS // g), down=int(fs // g),
                out_of_band_db=float(10 * np.log10(p[f > W].sum() / p.sum())))
    print("message ready:", os.path.basename(fname), fs, "Hz")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
