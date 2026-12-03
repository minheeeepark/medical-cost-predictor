"""모델 생성 코드와 앱이 함께 쓰는 파생 변수 함수."""
import pandas as pd

BASE_COLUMNS = ["age", "sex", "bmi", "children", "smoker", "region"]
NUMERIC_FEATURES = ["age", "bmi", "children", "age_sq", "smoker_obese", "smoker_bmi"]
CATEGORICAL_FEATURES = ["sex", "smoker", "region"]
OBESE_BMI = 30.0  # WHO 기준 비만 BMI


def calc_bmi(height_cm, weight_kg):
    """키(cm)와 몸무게(kg)로 BMI를 계산한다."""
    height_m = height_cm / 100
    return weight_kg / (height_m ** 2)


def add_features(df):
    """탐색적 분석에서 찾은 패턴을 반영한 파생 변수 3개를 추가한다.

    - age_sq      : 나이가 많아질수록 의료비가 가파르게 늘어나는 곡선 관계
    - smoker_obese: 흡연자이면서 비만(BMI 30 이상)이면 1
    - smoker_bmi  : 흡연자일 때만 BMI 값, 비흡연자는 0
    """
    df = df.copy()
    is_smoker = (df["smoker"] == "yes").astype(int)
    df["age_sq"] = df["age"] ** 2
    df["smoker_obese"] = is_smoker * (df["bmi"] >= OBESE_BMI).astype(int)
    df["smoker_bmi"] = is_smoker * df["bmi"]
    return df


def make_input(age, sex, bmi, children, smoker, region):
    """사용자 입력 한 건을 모델 입력용 DataFrame으로 만든다."""
    row = pd.DataFrame([{
        "age": age, "sex": sex, "bmi": bmi,
        "children": children, "smoker": smoker, "region": region,
    }])
    return add_features(row)
