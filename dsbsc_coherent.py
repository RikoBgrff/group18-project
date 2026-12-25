"""Role 5: DSB-SC, coherent receiver, phase error."""
import numpy as np
from utils import *
from envelope_detector import envelope_detector


def dsbsc(msg, Ac=1.0):
    return Ac * msg * np.cos(2 * np.pi * FC * np.arange(len(msg)) / FS)


def coherent(s, phi_deg=0.0):
    """Multiply by 2cos(2 pi fc t + phi), then low-pass. Output = Ac x(t) cos(phi)."""
    n = np.arange(len(s))
    return lowpass(2 * s * np.cos(2 * np.pi * FC * n / FS + np.deg2rad(phi_deg)), W, 6000)


def main():
    m = load_message()
    s = dsbsc(m)
    tab = [0, 30, 60, 90]
    ys = {p: coherent(s, p) for p in tab}
    g = [gain(m, ys[p]) for p in tab]
    save_audio("05_coherent_phi0.wav", ys[0])
    # keep the true loudness for the phase files: same scale for all of them
    from scipy.io import wavfile
    from scipy.signal import resample_poly
    for p in (60, 90):
        z = resample_poly(ys[p], 4, 25)
        wavfile.write(path("audio", f"06_coherent_phi{p}.wav"), FS_AUDIO, np.int16(np.clip(.9 * z, -1, 1) * 32767))
    ed = envelope_detector(s)
    save_audio("07_envelope_on_dsbsc.wav", ed)

    phis = np.arange(0, 181, 10)
    G = [gain(m, coherent(s, p)) for p in phis]
    k0 = min(max(int(np.argmax(np.abs(m))) - 300, 0), len(m) - 1200)
    w = slice(k0, k0 + 1000); t = np.arange(1000) / FS * 1e3
    fig, ax = plt.subplots(1, 2, figsize=(6.5, 3))
    for p, c in zip(tab, (BLUE, GREEN, RED, "black")):
        ax[0].plot(t, ys[p][w], color=c, lw=1.2, label=f"φ = {p}°")
    ax[0].set(xlabel="Time (ms)", ylabel="Receiver output"); ax[0].margins(y=.35); ax[0].legend(fontsize=8, ncol=2)
    d = np.linspace(0, 180, 200)
    ax[1].plot(d, np.cos(np.deg2rad(d)), color=GREY, label="cos φ")
    ax[1].plot(phis, G, "o", ms=4, color=RED, label="Simulation")
    ax[1].set(xlabel="Phase error φ (degrees)", ylabel="Output gain", xticks=range(0, 181, 45)); ax[1].legend()
    save_fig(fig, "fig6_phase.png")

    x = sine(); sx = dsbsc(x); q = slice(50000, 50250); t = np.arange(250) / FS * 1e3
    fig, ax = plt.subplots(1, 2, figsize=(6.5, 2.7))
    ax[0].plot(*smooth(sx, q), color=GREY, lw=.6, label="DSB-SC signal"); ax[0].plot(t, np.abs(x[q]), color=RED, label="Envelope |x(t)|")
    ax[1].plot(t, x[q], color=BLUE, lw=2.5, alpha=.5, label="Message"); ax[1].plot(t, envelope_detector(sx)[q] * np.pi / 2, "--", color=RED, label="Envelope det.")
    ax[1].plot(t, coherent(sx)[q], ":", color="black", label="Coherent")
    for a in ax:
        a.set(xlabel="Time (ms)", ylabel="Amplitude"); a.margins(y=.45); a.legend(fontsize=8, loc="upper right", ncol=2)
    save_fig(fig, "fig7_env_dsbsc.png")
    put_results(phi=tab, phi_gain=g, phi_err_max=float(np.max(np.abs(np.array(G) - np.cos(np.deg2rad(phis))))),
                coh_snr=output_snr_db(m, ys[0]), env_on_dsbsc_snr=output_snr_db(m, ed),
                env_on_dsbsc_gain=gain(m, ed))
    print("gain at 0/30/60/90 deg:", np.round(g, 4))


if __name__ == "__main__":
    main()
