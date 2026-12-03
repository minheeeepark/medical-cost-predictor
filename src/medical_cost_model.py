"""나의 의료비 예측 도우미 - Ridge 모델 생성 코드.

insurance.csv를 전처리하고 파생 변수를 만든 뒤, 5개 회귀 알고리즘을
교차검증으로 비교하고 Ridge의 alpha를 GridSearchCV로 튜닝한다.
최종 모델은 joblib으로 저장한다.
"""
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import GradientBoostingRegressor, IsolationForest, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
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

    # 이상치 점검(9장 이상탐지): Isolation Forest로 상위 2% 특이 데이터를 찾아 확인한다.
    check = pd.get_dummies(df[["age", "bmi", "children", "smoker", "charges"]], drop_first=True)
    iso = IsolationForest(contamination=0.02, random_state=RANDOM_STATE).fit(check)
    outliers = df[iso.predict(check) == -1]
    print(f"  이상치 후보 {len(outliers)}명: 흡연자 {int((outliers['smoker'] == 'yes').sum())}명, "
          f"평균 BMI {outliers['bmi'].mean():.1f}, 평균 의료비 ${outliers['charges'].mean():,.0f}")
    print("  → 입력 오류로 볼 근거가 없는 고위험군이므로 제거하지 않고 학습에 사용")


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

    # 기본 설정으로 5개 알고리즘을 5-fold 교차검증하여 비교
    candidates = {
        "LinearRegression": LinearRegression(),
        "Ridge": Ridge(),
        "DecisionTree": DecisionTreeRegressor(random_state=RANDOM_STATE),
        "RandomForest": RandomForestRegressor(random_state=RANDOM_STATE),
        "GradientBoosting": GradientBoostingRegressor(random_state=RANDOM_STATE),
    }
    print("\n[1단계] 알고리즘 비교 (5-fold 교차검증 R², 기본 설정)")
    comparison = []
    for name, reg in candidates.items():
        scores = cross_val_score(build_pipeline(reg), X_train, y_train, cv=cv, scoring="r2")
        comparison.append({"모델": name, "평균 R²": scores.mean(), "표준편차": scores.std()})
    print(pd.DataFrame(comparison).to_string(
        index=False,
        formatters={"평균 R²": "{:.3f}".format, "표준편차": "{:.3f}".format},
    ))

    # 파생 변수 효과 확인: 원래 피처 6개만 쓴 Ridge(alpha=3)와 비교
    base_X = X_train[["age", "bmi", "children", "sex", "smoker", "region"]]
    base_pipe = Pipeline([
        ("preprocess", ColumnTransformer([
            ("num", StandardScaler(), ["age", "bmi", "children"]),
            ("cat", OneHotEncoder(drop="if_binary", handle_unknown="ignore"), ["sex", "smoker", "region"]),
        ])),
        ("model", Ridge(alpha=3)),
    ])
    base_r2 = cross_val_score(base_pipe, base_X, y_train, cv=cv, scoring="r2").mean()
    with_r2 = cross_val_score(build_pipeline(Ridge(alpha=3)), X_train, y_train, cv=cv, scoring="r2").mean()
    print("\n[파생 변수 효과] Ridge(alpha=3) 5-fold 교차검증 R²")
    print(f"  원래 피처 6개만 사용: {base_r2:.3f}")
    print(f"  파생 변수 3개 추가  : {with_r2:.3f}")

    # Ridge alpha를 GridSearchCV로 튜닝하고 최적 모델을 테스트 데이터에서 평가
    print("\n[2단계] Ridge alpha 튜닝 (GridSearchCV, 5-fold)")
    search = GridSearchCV(
        build_pipeline(Ridge()),
        {"model__alpha": [0.01, 0.1, 1, 3, 10, 30, 100]},
        cv=cv,
        scoring="r2",
        n_jobs=-1,
    )
    search.fit(X_train, y_train)
    model = search.best_estimator_
    pred = model.predict(X_test)
    test_r2 = r2_score(y_test, pred)
    test_mae = mean_absolute_error(y_test, pred)

    print(f"  최적 alpha: {search.best_params_['model__alpha']}")
    print(f"  교차검증 평균 R²: {search.best_score_:.3f}")
    print("[테스트 데이터 성능]")
    print(f"  R² : {test_r2:.3f}")
    print(f"  MAE: ${test_mae:,.2f}")

    # 학습된 계수 확인 (수치형 피처는 표준화된 값 기준)
    names = model.named_steps["preprocess"].get_feature_names_out()
    coefs = pd.Series(model.named_steps["model"].coef_, index=names)
    print("\n[Ridge 계수] (수치형은 표준화 기준, 절댓값 큰 순)")
    for name, value in coefs.reindex(coefs.abs().sort_values(ascending=False).index).items():
        print(f"  {name.split('__')[-1]:<20} {value:+,.0f}")

    # 최적 모델과 평가 결과, 앱에서 사용할 참고 데이터를 저장
    bundle = {
        "model": model,
        "model_name": "Ridge",
        "best_params": search.best_params_,
        "cv_r2": float(search.best_score_),
        "test_r2": float(test_r2),
        "test_mae": float(test_mae),
        "reference": df[["age", "sex", "bmi", "smoker", "charges"]],
        "cv_comparison": comparison,
        "test_actual": y_test.to_numpy(),
        "test_pred": pred,
    }
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, MODEL_PATH)
    print(f"\n모델 저장 완료: {MODEL_PATH}")


if __name__ == "__main__":
    main()
