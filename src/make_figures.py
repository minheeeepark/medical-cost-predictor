"""보고서 그림 생성 코드.

medical_cost_model.py를 먼저 실행해 모델 파일을 만든 뒤 실행한다.
figures 폴더에 그림 3개를 저장한다.
  fig1_bmi_smoker.png : BMI와 연간 의료비의 관계 (흡연 여부별)
  fig2_models.png     : 알고리즘별 5-fold 교차검증 평균 R²
  fig3_actual_pred.png: 평가 데이터의 실제값과 예측값 비교
"""
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parent.parent
DATASET_PATH = ROOT / "dataset" / "insurance.csv"
MODEL_PATH = ROOT / "models" / "medical_cost_model.joblib"
FIG_DIR = ROOT / "figures"
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#9a9a9a"
MODEL_NAMES = {"LinearRegression": "선형회귀", "Ridge": "Ridge", "DecisionTree": "결정트리",
               "RandomForest": "랜덤포레스트", "GradientBoosting": "그레이디언트부스팅"}


def set_korean_font():
    """운영체제에 설치된 한글 글꼴을 찾아 사용한다."""
    installed = {f.name for f in font_manager.fontManager.ttflist}
    for name in ["AppleGothic", "Apple SD Gothic Neo", "Malgun Gothic", "NanumGothic",
                 "Noto Sans CJK KR", "WenQuanYi Zen Hei"]:
        if name in installed:
            plt.rcParams["font.family"] = name
            break
    plt.rcParams.update({"axes.unicode_minus": False, "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False})


def fig_bmi_smoker(df):
    fig, ax = plt.subplots(figsize=(7, 3.8), dpi=200)
    for value, color, label in [("no", BLUE, "비흡연자"), ("yes", ORANGE, "흡연자")]:
        part = df[df["smoker"] == value]
        ax.scatter(part["bmi"], part["charges"], s=14, c=color, alpha=0.7, label=label,
                   edgecolors="white", linewidths=0.4)
    ax.axvline(30, color="#666666", ls="--", lw=1)
    ax.text(30.4, 61000, "BMI 30 (비만 기준)", color="#666666", fontsize=9, va="top")
    ax.set_xlabel("BMI")
    ax.set_ylabel("연간 의료비 (USD)")
    ax.yaxis.set_major_formatter(lambda v, p: f"{v / 1000:.0f}k")
    ax.grid(axis="y", color="#e5e5e5", lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_bmi_smoker.png")


def fig_models(comparison):
    names = [MODEL_NAMES[c["모델"]] for c in comparison][::-1]
    scores = [c["평균 R²"] for c in comparison][::-1]
    colors = [BLUE if n == "Ridge" else GRAY for n in names]
    fig, ax = plt.subplots(figsize=(7, 2.8), dpi=200)
    ax.hlines(range(len(names)), 0.6, scores, color="#dddddd", lw=1.5)
    ax.scatter(scores, range(len(names)), s=80, c=colors, zorder=3, edgecolors="white", linewidths=1.5)
    ax.set_yticks(range(len(names)), names)
    for i, v in enumerate(scores):
        ax.text(v + 0.006, i, f"{v:.3f}", va="center", fontsize=9)
    ax.set_xlim(0.6, 0.9)
    ax.set_xlabel("5-겹 교차검증 평균 R² (기본 설정)")
    ax.grid(axis="x", color="#e5e5e5", lw=0.6)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_models.png")


def fig_actual_pred(actual, pred, r2):
    fig, ax = plt.subplots(figsize=(5.5, 4.6), dpi=200)
    ax.scatter(actual, pred, s=16, c=BLUE, alpha=0.7, edgecolors="white", linewidths=0.4)
    top = max(actual.max(), pred.max()) * 1.05
    ax.plot([0, top], [0, top], color="#666666", ls="--", lw=1)
    ax.text(top * 0.86, top * 0.95, "예측 = 실제", color="#666666", fontsize=9, ha="right")
    ax.set_xlim(0, top)
    ax.set_ylim(0, top)
    ax.set_xlabel("실제 연간 의료비 (USD)")
    ax.set_ylabel("예측 연간 의료비 (USD)")
    ax.xaxis.set_major_formatter(lambda v, p: f"{v / 1000:.0f}k")
    ax.yaxis.set_major_formatter(lambda v, p: f"{v / 1000:.0f}k")
    ax.set_title(f"평가 데이터 {len(actual)}명, R² {r2:.3f}", fontsize=10)
    ax.grid(color="#eeeeee", lw=0.6)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_actual_pred.png")


def main():
    if not MODEL_PATH.is_file():
        raise SystemExit("모델 파일이 없습니다. 먼저 medical_cost_model.py를 실행해 주세요.")
    set_korean_font()
    FIG_DIR.mkdir(exist_ok=True)
    bundle = joblib.load(MODEL_PATH)
    df = pd.read_csv(DATASET_PATH).drop_duplicates()
    fig_bmi_smoker(df)
    fig_models(bundle["cv_comparison"])
    fig_actual_pred(bundle["test_actual"], bundle["test_pred"], bundle["test_r2"])
    print(f"그림 3개 저장 완료: {FIG_DIR}")


if __name__ == "__main__":
    main()
