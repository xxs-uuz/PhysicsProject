from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from physics import EngineParameters
from report_plots import export_report_assets


def main():
    project_root = Path(__file__).resolve().parents[1]
    output_dir = project_root / "assets"
    files = export_report_assets(EngineParameters(), output_dir)
    print("已生成以下文件:")
    for file_path in files:
        print(file_path)


if __name__ == "__main__":
    main()
