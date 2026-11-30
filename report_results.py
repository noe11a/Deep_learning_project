
"""Generate a Markdown report from existing GPU experiment results."""

from pathlib import Path
import os
import pandas as pd


ROOT = Path("results_gpu")
COMPARISONS = ROOT / "comparisons"


# 1. Find the latest complete comparison
def latest_comparison(prefix):

    required = [
        "summary.csv",
        "losses.png",
        "samples.png",
        "comparison_config.json"
    ]

    candidates = sorted(
        COMPARISONS.glob(f"{prefix}_*"),
        reverse=True
    )

    for directory in candidates:
        if all((directory / f).is_file() for f in required):
            return directory

    raise FileNotFoundError(
        f"No complete comparison found: {prefix}"
    )


width_dir = latest_comparison("width32_vs_width64")
init_dir = latest_comparison("initializations")
global_dir = latest_comparison("global_11_models")


# 2. Load comparison tables
df_width = pd.read_csv(width_dir / "summary.csv")
df_init = pd.read_csv(init_dir / "summary.csv")
df_global = pd.read_csv(global_dir / "summary.csv")

best_fid = df_global.loc[df_global["fid"].idxmin()]

best_loss = df_global.loc[
    df_global["best_valid_loss"].idxmin()
]


# 3. Format comparison tables
def format_table(df):

    columns = [
        "nb_channels",
        "learning_rate",
        "zero_init_input",
        "zero_init_output",
        "num_parameters",
        "best_epoch",
        "best_valid_loss",
        "edm_mse",
        "fid",
        "training_seconds"
    ]

    table = df[columns].copy()

    table = table.rename(columns={
        "nb_channels": "Width",
        "learning_rate": "LR",
        "zero_init_input": "Zero input",
        "zero_init_output": "Zero output",
        "num_parameters": "Parameters",
        "best_epoch": "Best epoch",
        "best_valid_loss": "Val. loss",
        "edm_mse": "EDM MSE",
        "fid": "FID",
        "training_seconds": "Time (s)"
    })

    table["Val. loss"] = table["Val. loss"].round(6)
    table["EDM MSE"] = table["EDM MSE"].round(6)
    table["FID"] = table["FID"].round(4)
    table["Time (s)"] = table["Time (s)"].round(2)

    return table.to_markdown(index=False)


# 4. Build the Markdown report
lines = []

lines.append("# EDM - GPU Experiments")
lines.append("")
lines.append(
    "Comparison of affine-conditioned diffusion models "
    "trained on FashionMNIST."
)
lines.append("")

lines.append("## 1. Experimental protocol")
lines.append("")

lines.append("""
| Setting | Value |
|---|---|
| Dataset | FashionMNIST |
| Architecture | Affine-conditioned model |
| Epochs | 20 |
| Training batch size | 32 |
| Optimizer | Adam |
| Training seed | 42 |
| Split seed | 42 |
| Residual blocks | 3 |
| Conditioning channels | 32 |
| Evaluation images | 1000 |
| Sampling steps | 50 |
| Sampling method | Euler |
| FID features | 2048 |
""")

lines.append("## 2. Best configurations")
lines.append("")

for title, row in [
    ("Best model according to FID", best_fid),
    ("Best model according to validation loss", best_loss)
]:

    lines.append(f"### {title}")
    lines.append("")

    table = pd.DataFrame({
        "Parameter / metric": row.index,
        "Value": row.values
    })

    lines.append(table.to_markdown(index=False))
    lines.append("")


if best_fid["run"] == best_loss["run"]:

    lines.append(
        "**The same configuration achieves the lowest "
        "FID and validation loss among the tested models.**"
    )
    lines.append("")


# 5. Add detailed comparisons and plots
sections = [
    (
        "3. Learning rate and network width",
        df_width,
        width_dir
    ),
    (
        "4. Zero-initialization experiments",
        df_init,
        init_dir
    ),
    (
        "5. Global comparison",
        df_global,
        global_dir
    )
]

for title, df, directory in sections:

    lines.append(f"## {title}")
    lines.append("")

    lines.append("### Quantitative results")
    lines.append("")

    lines.append(
        format_table(df.sort_values("fid"))
    )
    lines.append("")

    relative_dir = directory.relative_to(ROOT).as_posix()

    lines.append("### Training and validation losses")
    lines.append("")

    lines.append(
        f"![Loss curves]({relative_dir}/losses.png)"
    )
    lines.append("")

    lines.append("### Generated images")
    lines.append("")

    lines.append(
        f"![Generated samples]({relative_dir}/samples.png)"
    )
    lines.append("")

    lines.append(
        f"[Complete CSV results]({relative_dir}/summary.csv)"
    )
    lines.append("")


# 6. Denoising metrics for the best FID model
lines.append("## 6. Denoising performance of the best model")
lines.append("")

denoising = []

for sigma in [0.05, 0.2, 0.5, 1.0, 5.0]:

    denoising.append({
        "Sigma": sigma,
        "MSE": best_fid[f"mse_sigma_{sigma}"],
        "PSNR (dB)": best_fid[f"psnr_sigma_{sigma}_db"]
    })

df_denoising = pd.DataFrame(denoising)

lines.append(
    df_denoising.to_markdown(index=False, floatfmt=".6f")
)
lines.append("")


# 7. Record the best checkpoint
lines.append("## 7. Selected checkpoint")
lines.append("")

lines.append(
    f'`{best_fid["run"]}/best.pt`'
)
lines.append("")

lines.append(
    "Model weights are stored locally and excluded "
    "from the Git repository."
)
lines.append("")

lines.append(
    "FID is estimated using 1000 generated and validation "
    "images. Results correspond to a single training seed."
)


# 8. Save the report without overwriting an existing README
output = ROOT / "README.md"

if output.exists():
    output = ROOT / "EXPERIMENT_REPORT.md"

with output.open("x", encoding="utf-8") as f:
    f.write("\n".join(lines))

print(f"Report generated: {output}")
