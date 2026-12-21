import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUTPUTS = Path("outputs")
MODES = ("imu", "vo", "vio")


def load(name: str) -> dict:
    path = OUTPUTS / f"{name}_validation.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def markdown_table() -> str:
    lines = [
        "| Mode | Matched GT | ATE mean | ATE median | ATE RMSE | ATE p95 | ATE final | Relative translation RMSE | Relative rotation RMSE |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    labels = {"imu": "IMU-only", "vo": "Monocular VO", "vio": "Bias-aware VIO"}
    for mode in MODES:
        report = load(mode)
        if not report:
            continue
        ate = report["absolute_translation_error"]
        relative_t = report["relative_translation_error"]
        relative_r = report["relative_rotation_error_deg"]
        lines.append(
            f"| {labels[mode]} | {report['matched_ground_truth_frames']} "
            f"| {ate['mean']:.4f} | {ate['median']:.4f} | {ate['rmse']:.4f} "
            f"| {ate['p95']:.4f} | {ate['final']:.4f} "
            f"| {relative_t['rmse']:.4f} | {relative_r['rmse']:.4f}° |"
        )
    return "\n".join(lines)


def generate_comparison_plot() -> Path:
    labels = {"imu": "IMU-only", "vo": "Monocular VO", "vio": "Bias-aware VIO"}
    modes = []
    ate_rmse = []
    relative_rmse = []
    for mode in MODES:
        report = load(mode)
        if report:
            modes.append(labels[mode])
            ate_rmse.append(report["absolute_translation_error"]["rmse"])
            relative_rmse.append(report["relative_translation_error"]["rmse"])

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    axes[0].bar(
        modes, ate_rmse, color=["tab:green", "tab:orange", "tab:blue"][: len(modes)]
    )
    axes[0].set_title("Absolute Translation RMSE")
    axes[0].set_ylabel("Meters")
    axes[0].grid(axis="y", alpha=0.25)

    axes[1].bar(
        modes,
        relative_rmse,
        color=["tab:green", "tab:orange", "tab:blue"][: len(modes)],
    )
    axes[1].set_title("Relative Translation RMSE")
    axes[1].set_ylabel("Meters")
    axes[1].grid(axis="y", alpha=0.25)

    fig.suptitle("Zurich MAV Baseline Comparison")
    fig.tight_layout()
    output = OUTPUTS / "baseline_comparison.png"
    fig.savefig(output, dpi=160)
    plt.close(fig)
    return output


if __name__ == "__main__":
    table = markdown_table()
    readme_path = Path("README.md")
    text = readme_path.read_text(encoding="utf-8")
    marker = "## Quantitative Results\n"
    if marker not in text:
        raise RuntimeError("README.md quantitative section not found")

    section_start = text.index(marker)
    table_start = text.find("| Mode |", section_start)
    if table_start >= 0:
        table_end = text.find("\n\n## Result Plots", table_start)
        if table_end >= 0:
            text = text[:table_start] + table + text[table_end:]

    Path("outputs/report_comparison.md").parent.mkdir(parents=True, exist_ok=True)
    Path("outputs/report_comparison.md").write_text(table + "\n", encoding="utf-8")
    readme_path.write_text(text, encoding="utf-8")
    plot = generate_comparison_plot()
    print("Generated outputs/report_comparison.md")
    print(f"Generated {plot}")
