"""Role 3: AM transmitter, spectra, sideband power check."""
import numpy as np
from utils import *


def am(msg, mu, Ac=1.0):
    """s(t) = Ac [1 + m x(t)] cos(2 pi fc t), max|x| = 1. Here msg = x(t), mu = index m."""
    n = np.arange(len(msg))
    return Ac * (1 + mu * msg) * np.cos(2 * np.pi * FC * n / FS)


def sideband_fraction(s):
    """Power outside the carrier line divided by the total power (one FFT over whole periods)."""
    P = np.abs(np.fft.rfft(s)) ** 2
    k = round(FC * len(s) / FS)
    return float(1 - P[k] / P.sum())


def main():
    m = load_message()
    s = am(m, 0.8)
    fig, ax = plt.subplots(2, 1, figsize=(6.5, 4.8))
    f, p = psd_db(m)
    ax[0].plot(np.r_[-f[::-1], f] / 1e3, np.r_[p[::-1], p] - 3, color=BLUE, lw=1)
    ax[0].set(xlim=(-30, 30), ylim=(-130, -20), title="Message x(t)", ylabel="PSD (dB/Hz)", xlabel="Frequency (kHz)")
    f, p = psd_db(s)
    ax[1].plot(np.r_[-f[::-1], f] / 1e3, np.r_[p[::-1], p] - 3, color=RED, lw=1)
    ax[1].set(xlim=(-30, 30), ylim=(-130, -5), title="AM signal s(t), m = 0.8", ylabel="PSD (dB/Hz)", xlabel="Frequency (kHz)")
    save_fig(fig, "fig2_spectra.png")

    # sine message: lines at fc and fc +/- 1 kHz, and the power split
    x = sine()
    s1 = am(x, 1.0)
    A = 2 * np.abs(np.fft.rfft(s1)) / len(s1)
    fr = np.fft.rfftfreq(len(s1), 1 / FS)
    mus = np.linspace(0.05, 1, 20)
    fig, ax = plt.subplots(1, 2, figsize=(6.5, 2.9))
    sel = (fr > 17000) & (fr < 23000) & (A > 1e-6)
    ax[0].stem(fr[sel] / 1e3, A[sel], linefmt=RED, markerfmt="o", basefmt=" ")
    ax[0].set(xlim=(17, 23), ylim=(0, 1.1), xlabel="Frequency (kHz)", ylabel="Line amplitude", title="1 kHz sine, m = 1")
    ax[1].plot(mus, 100 * mus ** 2 / (2 + mus ** 2), color=GREY, label="m²/(2+m²)")
    ax[1].plot(mus, [100 * sideband_fraction(am(x, u)) for u in mus], "o", ms=4, color=RED, label="Simulation")
    ax[1].axhline(100 / 3, ls="--", lw=1, color=BLUE)
    ax[1].set(xlabel="Modulation index m", ylabel="Sideband power (%)", ylim=(0, 40), title="Share of power in sidebands")
    ax[1].legend(loc="upper left", bbox_to_anchor=(0, .85))
    save_fig(fig, "fig3_power.png")
    put_results(sb_sine_m1=sideband_fraction(s1), sb_sine_m05=sideband_fraction(am(x, .5)),
                sb_voice_m08=float(.64 * np.mean(m ** 2) / (1 + .64 * np.mean(m ** 2))),
                line_c=float(A[20000]), line_l=float(A[19000]), line_u=float(A[21000]))
    print("sideband share, sine, m=1:", sideband_fraction(s1))


if __name__ == "__main__":
    main()
