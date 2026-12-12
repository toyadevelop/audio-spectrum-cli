#!/usr/bin/env python3
"""Extract an impulse response from a recording and plot its response."""

import argparse
from pathlib import Path

from src.audio import read_wav, write_float_wav
from src.deconv import crop_impulse_response, deconvolve
from src.plot import create_measurement_plot
from src.simulation import simulate_recording
from src.sweep import generate_sweep


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Deconvolve a sweep recording and report its impulse response."
    )
    parser.add_argument("--recorded", type=Path, help="Mono recording of the sweep")
    parser.add_argument("--inverse", type=Path, help="Matching inverse-filter WAV")
    parser.add_argument(
        "--simulate",
        action="store_true",
        help="Simulate a 100 Hz high-pass / 5 kHz low-pass recording with weak noise",
    )
    parser.add_argument("--out-ir", type=Path, default=Path("ir.wav"))
    parser.add_argument("--out-plot", type=Path, default=Path("measurement.png"))
    parser.add_argument("--sample-rate", type=int, default=48_000)
    parser.add_argument(
        "--sweep-duration",
        type=float,
        default=5.0,
        help="Sweep duration used by --simulate (recorded mode infers it from the inverse WAV)",
    )
    parser.add_argument("--start-frequency", type=float, default=20.0)
    parser.add_argument("--end-frequency", type=float, default=20_000.0)
    parser.add_argument("--fade-duration", type=float, default=0.01)
    parser.add_argument("--ir-duration", type=float, default=1.0)
    parser.add_argument("--lowcut", type=float, default=100.0)
    parser.add_argument("--highcut", type=float, default=5_000.0)
    parser.add_argument("--noise-rms", type=float, default=1e-6)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--regularization", type=float, default=1e-12)
    args = parser.parse_args()

    if args.simulate:
        if args.recorded is not None or args.inverse is not None:
            parser.error("--simulate cannot be combined with --recorded or --inverse.")
        sample_rate = args.sample_rate
        duration = args.sweep_duration
    else:
        if args.recorded is None or args.inverse is None:
            parser.error("Specify both --recorded and --inverse, or use --simulate.")
        if args.recorded.resolve() in (args.out_ir.resolve(), args.out_plot.resolve()):
            parser.error("Output paths must not overwrite the recorded WAV.")
        if args.inverse.resolve() in (args.out_ir.resolve(), args.out_plot.resolve()):
            parser.error("Output paths must not overwrite the inverse WAV.")
        try:
            sample_rate, recorded = read_wav(args.recorded)
            inverse_rate, inverse = read_wav(args.inverse)
        except (OSError, ValueError) as exc:
            parser.exit(1, f"Error: {exc}\n")
        if sample_rate != inverse_rate:
            parser.error(
                f"Recorded sample rate is {sample_rate} Hz but inverse sample rate is "
                f"{inverse_rate} Hz."
            )
        if recorded.ndim != 1 or inverse.ndim != 1:
            parser.error("Recorded and inverse WAV files must both be mono.")
        duration = inverse.size / sample_rate

    if args.out_ir.resolve() == args.out_plot.resolve():
        parser.error("--out-ir and --out-plot must be different files.")

    try:
        sweep, generated_inverse = generate_sweep(
            sample_rate,
            args.start_frequency,
            args.end_frequency,
            duration,
            args.fade_duration,
        )
        if args.simulate:
            inverse = generated_inverse
            recorded = simulate_recording(
                sweep,
                sample_rate,
                highpass_hz=args.lowcut,
                lowpass_hz=args.highcut,
                noise_rms=args.noise_rms,
                seed=args.seed,
            )
        result = deconvolve(
            recorded, inverse, sweep, regularization=args.regularization
        )
        impulse_response = crop_impulse_response(
            result.impulse_response, sample_rate, args.ir_duration
        )
        write_float_wav(args.out_ir, sample_rate, impulse_response)
        ir_peak = create_measurement_plot(
            result.raw,
            impulse_response,
            sample_rate,
            args.out_plot,
            result.peak_index,
            args.start_frequency,
            args.end_frequency,
        )
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Error: {exc}\n")

    print(f"Detected inverse-filter convolution peak at sample {result.peak_index}")
    print(f"Detected IR peak at sample {ir_peak}")
    print(f"Saved impulse response to {args.out_ir}")
    print(f"Saved measurement plot to {args.out_plot}")


if __name__ == "__main__":
    main()
