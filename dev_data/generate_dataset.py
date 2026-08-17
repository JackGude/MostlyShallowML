"""Generate synthetic datasets for MostlyShallowML testing.

Fixtures are immutable reference files:
1. synthetic_spectra.csv (Single-target control baseline):
   - concentration (specimen property ~5..50 + scan noise).
   - Preserves historical baselines: Random MSE 0.050667, Grouped MSE 0.119219.

2. synthetic_spectra_multioutput.csv (Multi-target control baseline):
   - concentration (specimen property ~5..50 + scan noise).
   - density (per-scan physical property ~1..10 correlated with spectral shape).

3. synthetic_pure_leakage.csv (Leakage discriminator fixture):
   - Arbitrary random targets independent of features.
"""

from pathlib import Path
import numpy as np
import pandas as pd


def generate_single_target_control(output_csv: str | Path, n_specimens: int = 10, scans_per_specimen: int = 5):
    """Generate exact original control dataset for single-target regression baseline."""
    rng = np.random.RandomState(42)
    n_features = 8

    records = []
    for spec_id in range(1, n_specimens + 1):
        concentration = float(rng.uniform(5.0, 50.0))
        base_spectrum = concentration * 0.1 + rng.normal(0.5, 0.1, size=n_features)

        for scan_idx in range(1, scans_per_specimen + 1):
            noise = rng.normal(0.0, 0.02, size=n_features)
            spectrum = base_spectrum + noise

            row = {
                "specimen_id": f"SPEC_{spec_id:03d}",
                "scan_idx": scan_idx,
                "concentration": concentration + float(rng.normal(0, 0.05)),
            }
            for feat_idx in range(n_features):
                row[f"wavelength_{400 + feat_idx * 50}"] = float(spectrum[feat_idx])

            records.append(row)

    df = pd.DataFrame(records)
    Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False)
    print(f"Generated single-target control dataset: {len(df)} rows -> {output_csv}")


def generate_multioutput_control(output_csv: str | Path, n_specimens: int = 10, scans_per_specimen: int = 5):
    """Generate multi-target control dataset with concentration and density."""
    rng = np.random.RandomState(42)
    n_features = 8

    records = []
    for spec_id in range(1, n_specimens + 1):
        concentration = float(rng.uniform(5.0, 50.0))
        base_spectrum = concentration * 0.1 + rng.normal(0.5, 0.1, size=n_features)

        for scan_idx in range(1, scans_per_specimen + 1):
            noise = rng.normal(0.0, 0.02, size=n_features)
            spectrum = base_spectrum + noise

            target_concentration = concentration + float(rng.normal(0, 0.05))
            target_density = float(spectrum[7] * 1.5 - spectrum[0] * 0.4 + rng.normal(2.0, 0.05))

            row = {
                "specimen_id": f"SPEC_{spec_id:03d}",
                "scan_idx": scan_idx,
                "concentration": target_concentration,
                "density": target_density,
            }
            for feat_idx in range(n_features):
                row[f"wavelength_{400 + feat_idx * 50}"] = float(spectrum[feat_idx])

            records.append(row)

    df = pd.DataFrame(records)
    Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False)
    print(f"Generated multi-target control dataset: {len(df)} rows -> {output_csv}")


def generate_pure_leakage_spectra(output_csv: str | Path, n_specimens: int = 10, scans_per_specimen: int = 5):
    """Generate pure leakage discriminator dataset with two independent arbitrary targets."""
    rng = np.random.RandomState(42)
    n_features = 8

    records = []
    for spec_id in range(1, n_specimens + 1):
        concentration = float(rng.uniform(10.0, 90.0))
        density = float(rng.uniform(1.0, 5.0))

        specimen_signature = rng.normal(loc=0.0, scale=5.0, size=n_features)

        for scan_idx in range(1, scans_per_specimen + 1):
            noise = rng.normal(0.0, 0.05, size=n_features)
            spectrum = specimen_signature + noise

            row = {
                "specimen_id": f"SPEC_{spec_id:03d}",
                "scan_idx": scan_idx,
                "concentration": concentration + float(rng.normal(0, 0.02)),
                "density": density + float(rng.normal(0, 0.01)),
            }
            for feat_idx in range(n_features):
                row[f"wavelength_{400 + feat_idx * 50}"] = float(spectrum[feat_idx])

            records.append(row)

    df = pd.DataFrame(records)
    Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False)
    print(f"Generated pure leakage discriminator dataset: {len(df)} rows -> {output_csv}")


if __name__ == "__main__":
    dev_dir = Path(__file__).parent
    generate_single_target_control(dev_dir / "synthetic_spectra.csv")
    generate_multioutput_control(dev_dir / "synthetic_spectra_multioutput.csv")
    generate_pure_leakage_spectra(dev_dir / "synthetic_pure_leakage.csv")
