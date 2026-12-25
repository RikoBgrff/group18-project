"""Role 4: envelope detector and the over-modulation experiment."""
import numpy as np
from utils import *
from transmitter import am


def envelope_detector(s):
    """Full-wave rectifier -> low-pass -> remove DC."""
    y = lowpass(np.abs(s), W, 6000)
    return y - trim(y).mean()


def thd(y, f0=1000):
    """Total harmonic distortion of a recovered sine, in percent (harmonics up to 4 kHz)."""
    y = trim(y, 0.1)
    A = np.abs(np.fft.rfft(y * np.hanning(len(y))))
    hz = len(y) / FS
    pk = lambda f: A[int(round(f * hz)) - 2:int(round(f * hz)) + 3].max()
    return float(100 * np.sqrt(sum(pk(k * f0) ** 2 for k in (2, 3, 4))) / pk(f0))


def main():
    m = load_message()
    s = am(m, 0.8)
    y = envelope_detector(s)
    save_audio("02_envelope_m0.8.wav", y)
    a = gain(m, y)

    # window around the loudest moment of the message
    k0 = min(max(int(np.argmax(np.abs(m))) - 300, 0), len(m) - 1200)
    w = slice(k0, k0 + 1000)
    t = np.arange(1000) / FS * 1e3
    fig, ax = plt.subplots(3, 1, figsize=(6.5, 4.9), sharex=True)
    ax[0].plot(*smooth(s, w), color=GREY, lw=.6, label="s(t)")
    ax[0].plot(t, 1 + .8 * m[w], color=RED, lw=1.5, label="1 + m·x(t)")
    tt, ss = smooth(s, w); ax[1].plot(tt, np.abs(ss), color=GREY, lw=.5, label="Rectified |s(t)|")
    ax[1].plot(t, lowpass(np.abs(s), W, 6000)[w], color=RED, lw=1.5, label="After low-pass")
    ax[2].plot(t, m[w], color=BLUE, lw=2.5, alpha=.5, label="Original message")
    ax[2].plot(t, y[w] / a, "--", color=RED, lw=1.2, label="Recovered (rescaled)")
    for q in ax:
        q.set_ylabel("Amplitude"); q.margins(y=.3); q.legend(loc="upper right", ncol=2, fontsize=8)
    ax[2].set_xlabel("Time (ms)")
    save_fig(fig, "fig4_envelope.png")

    # over-modulation
    x = sine()
    mus = [0.5, 0.8, 1.0, 1.2, 1.5, 2.0]
    T = [thd(envelope_detector(am(x, u))) for u in mus]
    Q = [output_snr_db(m, envelope_detector(am(m, u))) for u in mus]
    save_audio("03_envelope_m1.5.wav", envelope_detector(am(m, 1.5)))
    save_audio("04_envelope_m2.0.wav", envelope_detector(am(m, 2.0)))
    fig, ax = plt.subplots(2, 3, figsize=(6.5, 3.8), sharex=True, sharey="row")
    q = slice(50000, 50250); t = np.arange(250) / FS * 1e3
    for j, u in enumerate((0.5, 1.0, 1.5)):
        su = am(x, u); yu = envelope_detector(su)
        ax[0, j].plot(*smooth(su, q), color=GREY, lw=.6)
        ax[0, j].plot(t, 1 + u * x[q], color=RED, lw=1.3)
        ax[0, j].set_title(f"m = {u}")
        ax[1, j].plot(t, u * x[q], color=BLUE, lw=2.5, alpha=.5, label="Message")
        ax[1, j].plot(t, yu[q] * np.pi / 2, "--", color=RED, lw=1.3, label="Detector")
        ax[1, j].set_xlabel("Time (ms)")
    ax[0, 0].set_ylabel("AM signal"); ax[1, 0].set_ylabel("Output")
    h, l = ax[1, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, bbox_to_anchor=(.5, -.02))
    fig.tight_layout(rect=(0, .05, 1, 1)); fig.savefig(path("figures", "fig5_overmod.png")); plt.close(fig)
    # same detector at 96 kHz, where harmonics of the rectifier alias next to the message band
    from scipy.signal import resample_poly
    x96 = resample_poly(m, 24, 25)
    s96 = (1 + .8 * x96) * np.cos(2 * np.pi * FC * np.arange(len(x96)) / 96000)
    q96 = output_snr_db(x96, lowpass(np.abs(s96), W, 6000, fs=96000))
    put_results(env_snr_96k=q96, env_snr_m08=output_snr_db(m, y), mus=mus, thd=T, env_q=Q)
    print("envelope detector, m=0.8, output SNR (dB):", output_snr_db(m, y))


if __name__ == "__main__":
    main()
