"""Runs the whole project: python run_all.py [recording file]"""
import sys
import prepare_message, transmitter, envelope_detector, dsbsc_coherent, noise_study
prepare_message.main(sys.argv[1] if len(sys.argv) > 1 else None)
for s in (transmitter, envelope_detector, dsbsc_coherent, noise_study):
    s.main()
print("Done: see figures/, audio/ and results.json")
