# Project 18: An AM Radio in Software (Group 18)

```
pip install -r requirements.txt
python run_all.py          # figures, audio and results.json (about 30 s)
python report/build_report.py   # report draft with the new numbers
```

M4A and MP3 need `ffmpeg`. Without it, export a WAV from Audacity.
`build_report.py` writes `report/Project18_Report_AUTO.docx`. Your edited `Project18_Report_DRAFT.docx` is never overwritten.
The first 20 s of the recording are used. Change `MAX_SECONDS` in `utils.py` for another length.

## Who owns what
| Role | File | Figures |
|---|---|---|
| 2 Data and infrastructure | `utils.py`, `prepare_message.py`, `run_all.py` | 1 |
| 3 Transmitter and spectra | `transmitter.py` | 2, 3 |
| 4 Envelope detector | `envelope_detector.py` | 4, 5 |
| 5 DSB-SC and coherent receiver | `dsbsc_coherent.py` | 6, 7 |
| 6 Noise study | `noise_study.py` | 8 |

## Main settings (top of `utils.py`)
Simulation rate 100 kHz, carrier 20 kHz, message bandwidth 4 kHz.

## Audio files
01 message, 02 envelope detector m = 0.8, 03 and 04 over-modulated (1.5 and 2.0), 05 coherent receiver,
06 phase error 60 and 90 degrees (true loudness, so the 90 degree file is silent), 07 envelope detector on DSB-SC,
08 both receivers at 10, 20 and 30 dB channel SNR.
