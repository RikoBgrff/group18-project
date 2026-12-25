"""Role 6: both receivers in white Gaussian noise at the same transmitted power.
Channel SNR  gamma = P_T / (N0 W), i.e. signal power over the noise power in a 4 kHz band."""
import numpy as np
from utils import *
from transmitter import am
from envelope_detector import envelope_detector
from dsbsc_coherent import dsbsc, coherent

SNRS = np.arange(0, 41, 4)
RUNS = 5


def channel(s, snr_db, rng):
    """Add white noise so that P_T/(N0 W) = snr_db, then the receiver's band-pass filter."""
    N0 = np.mean(s ** 2) / (10 ** (snr_db / 10) * W)
    return bandpass(s + rng.normal(0, np.sqrt(N0 * FS / 2), len(s)), FC - W, FC + W)


def curves(m, mu, seed=18):
    rng = np.random.default_rng(seed)
    sa, sd = am(m, mu), dsbsc(m)
    sa, sd = sa / np.sqrt(np.mean(sa ** 2)), sd / np.sqrt(np.mean(sd ** 2))   # equal power
    out = {k: [] for k in ("env", "am_coh", "dsb")}
    for g in SNRS:
        r = {k: [] for k in out}
        for _ in range(RUNS):
            ra, rd = channel(sa, g, rng), channel(sd, g, rng)
            r["env"].append(output_snr_db(m, envelope_detector(ra)))
            r["am_coh"].append(output_snr_db(m, coherent(ra)))
            r["dsb"].append(output_snr_db(m, coherent(rd)))
        for k in out:
            out[k].append(float(np.mean(r[k])))
    return out


def main():
    m = load_message(); mu = 0.8
    x = sine(dur=2.0)
    V, S = curves(m, mu), curves(x, 1.0)
    eta = lambda msg, u: u ** 2 * np.mean(msg ** 2) / (1 + u ** 2 * np.mean(msg ** 2))
    fig, ax = plt.subplots(1, 2, figsize=(6.5, 3.6), sharey=True)
    for a, R, e, ttl in ((ax[0], S, eta(x, 1), "1 kHz sine, m = 1"), (ax[1], V, eta(m, mu), "Voice, m = 0.8")):
        a.plot(SNRS, SNRS, color=GREY, lw=1, label="Theory")
        a.plot(SNRS, SNRS + 10 * np.log10(e), color=GREY, lw=1)
        a.plot(SNRS, R["dsb"], "o", ms=4, color=BLUE, label="DSB-SC, coherent")
        a.plot(SNRS, R["am_coh"], "^", ms=4, color=GREEN, label="AM, coherent")
        a.plot(SNRS, R["env"], "s-", ms=3.5, lw=1, color=RED, label="AM, envelope")
        a.set(title=ttl, xlabel="Channel SNR (dB)")
    ax[0].set_ylabel("Output SNR (dB)")
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=8)
    fig.tight_layout(rect=(0, .07, 1, 1)); fig.savefig(path("figures", "fig8_noise.png")); plt.close(fig)

    rng = np.random.default_rng(1)
    sa, sd = am(m, mu), dsbsc(m)
    for g in (10, 20, 30):
        save_audio(f"08_noise{g}dB_envelope.wav", envelope_detector(channel(sa, g, rng)))
        save_audio(f"08_noise{g}dB_coherent.wav", coherent(channel(sd, g, rng)))
    put_results(snrs=SNRS.tolist(), voice=V, sine=S, runs=RUNS,
                eta_voice_db=float(10 * np.log10(eta(m, mu))), eta_sine_db=float(10 * np.log10(eta(x, 1))))
    print("voice at 20 dB: envelope %.1f dB, coherent %.1f dB" % (V["env"][5], V["dsb"][5]))


if __name__ == "__main__":
    main()
