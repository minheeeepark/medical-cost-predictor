"""나의 의료비 예측 도우미 - 모델 생성 코드.

insurance.csv를 전처리하고 파생 변수를 만든 뒤, 5개 회귀 알고리즘을
교차검증으로 비교하고 GridSearchCV로 튜닝한 최종 모델을 joblib으로 저장한다.
"""
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

from features import CATEGORICAL_FEATURES, NUMERIC_FEATURES, add_features

SCRIPT_DIR = Path(__file__).resolve().parent
DATASET_PATH = SCRIPT_DIR.parent / "dataset" / "insurance.csv"
MODEL_PATH = SCRIPT_DIR.parent / "models" / "medical_cost_model.joblib"
RANDOM_STATE = 42


def load_data():
    df = pd.read_csv(DATASET_PATH)
    print(f"[데이터] {df.shape[0]}행 {df.shape[1]}열, 결측치 {int(df.isna().sum().sum())}개")
    n_dup = int(df.duplicated().sum())
    df = df.drop_duplicates().reset_index(drop=True)
    print(f"[전처리] 중복 {n_dup}행 제거 → {len(df)}행")
    return df


def explore(df):
    """탐색적 분석: 의료비에 큰 영향을 주는 요인을 확인한다."""
    print("\n[탐색적 분석]")
    by_smoker = df.groupby("smoker")["charges"].mean()
    print(f"  비흡연자 평균 의료비: ${by_smoker['no']:,.0f}")
    print(f"  흡연자 평균 의료비  : ${by_smoker['yes']:,.0f} (약 {by_smoker['yes'] / by_smoker['no']:.1f}배)")
    smokers = df[df["smoker"] == "yes"]
    obese = smokers["bmi"] >= 30
    print(f"  흡연자 중 비만(BMI≥30) : ${smokers[obese]['charges'].mean():,.0f}")
    print(f"  흡연자 중 비만 아님    : ${smokers[~obese]['charges'].mean():,.0f}")
    corr = df[["age", "bmi", "children", "charges"]].corr()["charges"].drop("charges")
    print("  의료비와의 상관계수: " + ", ".join(f"{k} {v:.2f}" for k, v in corr.items()))


def build_pipeline(regressor):
    preprocess = ColumnTransformer([
        ("num", StandardScaler(), NUMERIC_FEATURES),
        ("cat", OneHotEncoder(drop="if_binary", handle_unknown="ignore"), CATEGORICAL_FEATURES),
    ])
    return Pipeline([("preprocess", preprocess), ("model", regressor)])


def main():
    df = load_data()
    explore(df)

    df = add_features(df)
    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df["charges"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )
    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    # 1단계: 5개 알고리즘을 같은 조건(cv=5)에서 비교
    candidates = {
        "LinearRegression": LinearRegression(),
        "Ridge": Ridge(),
        "DecisionTree": DecisionTreeRegressor(random_state=RANDOM_STATE),
        "RandomForest": RandomForestRegressor(random_state=RANDOM_STATE),
        "GradientBoosting": GradientBoostingRegressor(random_state=RANDOM_STATE),
    }
    print("\n[1단계] 알고리즘 비교 (5-겹 교차검증 R², 기본 설정)")
    comparison = []
    for name, reg in candidates.items():
        scores = cross_val_score(build_pipeline(reg), X_train, y_train, cv=cv, scoring="r2")
        comparison.append({"모델": name, "평균 R²": scores.mean(), "표준편차": scores.std()})
    comparison_table = pd.DataFrame(comparison)
    print(comparison_table.to_string(
        index=False,
        formatters={"평균 R²": "{:.3f}".format, "표준편차": "{:.3f}".format},
    ))

    # 2단계: 후보별 하이퍼파라미터 튜닝
    grids = {
        "Ridge": (Ridge(), {"model__alpha": [0.01, 0.1, 1, 3, 10, 30, 100]}),
        "DecisionTree": (DecisionTreeRegressor(random_state=RANDOM_STATE),
                         {"model__max_depth": [3, 4, 5, 6, 8], "model__min_samples_leaf": [1, 5, 10, 20]}),
        "RandomForest": (RandomForestRegressor(random_state=RANDOM_STATE),
                         {"model__n_estimators": [200, 400], "model__max_depth": [4, 6, 8],
                          "model__min_samples_leaf": [1, 5, 10]}),
        "GradientBoosting": (GradientBoostingRegressor(random_state=RANDOM_STATE),
                             {"model__n_estimators": [100, 200, 400], "model__learning_rate": [0.03, 0.1],
                              "model__max_depth": [2, 3, 4]}),
    }
    print("\n[2단계] GridSearchCV 하이퍼파라미터 튜닝 (cv=5)")
    tuned = {}
    for name, (reg, grid) in grids.items():
        search = GridSearchCV(build_pipeline(reg), grid, cv=cv, scoring="r2", n_jobs=-1)
        search.fit(X_train, y_train)
        params = {k.replace("model__", ""): v for k, v in search.best_params_.items()}
        tuned[name] = search
        print(f"  {name:<17} R² = {search.best_score_:.3f}  {params}")

    # 3단계: 최종 모델 선택
    # 교차검증 점수 차이가 0.005 이내이면, 설명하기 쉽고 과대적합 위험이 낮은
    # 선형 모델(Ridge)을 우선 선택한다.
    best_name = max(tuned, key=lambda n: tuned[n].best_score_)
    if tuned[best_name].best_score_ - tuned["Ridge"].best_score_ <= 0.005:
        best_name = "Ridge"
    model = tuned[best_name].best_estimator_
    print(f"\n[3단계] 최종 모델: {best_name} {tuned[best_name].best_params_}")

    pred = model.predict(X_test)
    r2 = r2_score(y_test, pred)
    mae = mean_absolute_error(y_test, pred)
    rmse = mean_squared_error(y_test, pred) ** 0.5
    print("[평가 데이터 성능]")
    print(f"  결정계수(R²)          : {r2:.3f}")
    print(f"  평균 절대 오차(MAE)    : ${mae:,.0f}")
    print(f"  평균 제곱근 오차(RMSE) : ${rmse:,.0f}")
    print(f"  목표(R² 0.80 이상): {'달성' if r2 >= 0.8 else '미달'}")

    # 4단계: 모델과 앱에서 쓸 참고 데이터를 함께 저장
    bundle = {
        "model": model,
        "model_name": best_name,
        "test_r2": float(r2),
        "test_mae": float(mae),
        "reference": df[["age", "sex", "bmi", "smoker", "charges"]],
    }
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, MODEL_PATH)
    print(f"\n모델 저장 완료: {MODEL_PATH}")


if __name__ == "__main__":
    main()
