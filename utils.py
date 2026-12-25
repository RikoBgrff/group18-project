"""Shared helpers for Project 18 (load, save, filters, SNR). Every script imports this."""
import json, os, shutil, subprocess, tempfile
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.io import wavfile
from scipy.signal import firwin, fftconvolve, resample_poly, welch

HERE = os.path.dirname(os.path.abspath(__file__))
FS = 100_000      # simulation rate, Hz
FC = 20_000       # carrier, Hz (exactly FS/5, see report section 3)
W = 4_000         # message bandwidth, Hz
MAX_SECONDS = 20  # longest part of the recording that is used (set to 10 for a 10 s message)
FS_AUDIO = 16_000 # rate of the WAV files we listen to
BLUE, RED, GREEN, GREY = "#1f5fa8", "#c8452d", "#2c8a57", "#777777"

plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": .3,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 100, "savefig.dpi": 200, "legend.frameon": False})


def path(*p):
    return os.path.join(HERE, *p)


def load_audio(fname):
    """Read any audio file as mono float. Phone formats (M4A, MP3...) go through ffmpeg."""
    tmp = None
    if not fname.lower().endswith(".wav"):
        if shutil.which("ffmpeg") is None:
            raise SystemExit("Install ffmpeg, or export the recording as WAV from Audacity.")
        tmp = tempfile.mkstemp(suffix=".wav")[1]
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", fname, "-c:a", "pcm_s16le", tmp], check=True)
    fs, x = wavfile.read(tmp or fname)
    if tmp:
        os.remove(tmp)
    if x.dtype == np.uint8:
        x = (x.astype(float) - 128) / 128
    elif np.issubdtype(x.dtype, np.integer):
        x = x / float(np.iinfo(x.dtype).max)
    x = x.astype(float)
    return fs, x.mean(axis=1) if x.ndim > 1 else x


def save_audio(name, x, fs=FS):
    """Resample to 16 kHz, scale to 0.9 of full scale and save as 16-bit WAV."""
    g = np.gcd(FS_AUDIO, fs)
    y = resample_poly(x, FS_AUDIO // g, fs // g)
    y = 0.9 * y / (np.max(np.abs(y)) + 1e-12)
    wavfile.write(path("audio", name), FS_AUDIO, np.int16(y * 32767))


def lowpass(x, fpass, fstop, fs=FS, atten=70):
    """Linear-phase FIR low-pass (Kaiser). mode='same' removes the filter delay."""
    return fftconvolve(x, _taps(fpass, fstop, fs, atten), mode="same")


def _taps(fpass, fstop, fs, atten):
    from scipy.signal import kaiserord
    n, beta = kaiserord(atten, (fstop - fpass) / (fs / 2))
    return firwin(n | 1, (fpass + fstop) / 2, window=("kaiser", beta), fs=fs)


def bandpass(x, f1, f2, trans=1000, fs=FS, atten=70):
    from scipy.signal import kaiserord
    n, beta = kaiserord(atten, trans / (fs / 2))
    h = firwin(n | 1, [f1 - trans / 2, f2 + trans / 2], pass_zero=False, window=("kaiser", beta), fs=fs)
    return fftconvolve(x, h, mode="same")


def trim(x, seconds=0.05, fs=FS):
    """Drop the ends, where the filters are still filling up."""
    k = int(seconds * fs)
    return x[k:-k]


def output_snr_db(m, y):
    """Quality of y as a copy of m. The best gain a is fitted first, so volume does not count.
    SNR = |a m|^2 / |y - a m|^2. Everything that is not the message counts as noise."""
    m, y = trim(m), trim(y)
    m, y = m - m.mean(), y - y.mean()
    a = np.dot(y, m) / np.dot(m, m)
    return 10 * np.log10(np.sum((a * m) ** 2) / np.sum((y - a * m) ** 2))


def gain(m, y):
    m, y = trim(m), trim(y)
    m, y = m - m.mean(), y - y.mean()
    return float(np.dot(y, m) / np.dot(m, m))


def psd_db(x, fs=FS, n=4096):
    f, p = welch(x, fs, nperseg=n, detrend=False)
    return f, 10 * np.log10(p + 1e-20)


def load_message():
    d = np.load(path("message_100k.npz"))
    return d["m"]


def sine(f0=1000, dur=1.0, fs=FS):
    return np.cos(2 * np.pi * f0 * np.arange(int(dur * fs)) / fs)


def save_fig(fig, name):
    fig.tight_layout()
    fig.savefig(path("figures", name))
    plt.close(fig)


def smooth(s, w, k=10):
    """Interpolate a slice for plotting only: 5 samples per carrier cycle look ragged on screen."""
    pad = 50
    z = resample_poly(s[w.start - pad:w.stop + pad], k, 1)[pad * k:-pad * k]
    return np.arange(len(z)) / (k * FS) * 1e3, z


def put_results(**kw):
    """Collect the numbers used in the report in results.json."""
    f = path("results.json")
    d = json.load(open(f)) if os.path.exists(f) else {}
    d.update(kw)
    json.dump(d, open(f, "w"), indent=2)
