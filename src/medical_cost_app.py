"""나의 의료비 예측 도우미 - 응용 SW (터미널 CLI 프로그램).

medical_cost_model.py로 만든 모델 파일을 joblib으로 불러와서
사용자 정보를 입력받아 연간 의료비를 예측한다.
"""
import math
from pathlib import Path

import joblib

from features import OBESE_BMI, calc_bmi, make_input

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "medical_cost_model.joblib"
USD_TO_KRW = 1400  # 환율 가정값(원/달러). 필요하면 수정해서 사용한다.
REGIONS = {"1": "northeast", "2": "northwest", "3": "southeast", "4": "southwest"}
REGION_NAMES = {"northeast": "북동부", "northwest": "북서부", "southeast": "남동부", "southwest": "남서부"}


def read_number(prompt, minimum, maximum, integer=False):
    while True:
        try:
            value = float(input(prompt))
        except ValueError:
            print("  숫자를 입력해 주세요.")
            continue
        if not math.isfinite(value) or not minimum <= value <= maximum:
            print(f"  {minimum}부터 {maximum}까지의 값을 입력해 주세요.")
        elif integer and not value.is_integer():
            print("  정수로 입력해 주세요.")
        else:
            return int(value) if integer else value


def read_choice(prompt, choices):
    while True:
        value = input(prompt).strip().lower()
        if value in choices:
            return choices[value]
        print(f"  다음 중 하나를 입력해 주세요: {', '.join(choices)}")


def read_profile():
    """사용자 정보를 입력받는다. 입력 범위는 학습 데이터 기준이다."""
    print("\n사용자 정보를 입력해 주세요. (학습 데이터 범위: 18~64세)")
    age = read_number("  나이 (18~64): ", 18, 64, integer=True)
    sex = read_choice("  성별 (m=남성, f=여성): ", {"m": "male", "f": "female"})
    height = read_number("  키 (cm, 130~210): ", 130, 210)
    weight = read_number("  몸무게 (kg, 35~200): ", 35, 200)
    children = read_number("  자녀 수 (0~5): ", 0, 5, integer=True)
    smoker = read_choice("  흡연 여부 (y=흡연, n=비흡연): ", {"y": "yes", "n": "no"})
    region = read_choice("  거주 지역 (1=북동부, 2=북서부, 3=남동부, 4=남서부): ", REGIONS)
    bmi = calc_bmi(height, weight)
    if not 15 <= bmi <= 54:
        print(f"  ※ BMI {bmi:.1f}은 학습 데이터 범위(약 16~53)를 벗어나 예측이 부정확할 수 있습니다.")
    return {"age": age, "sex": sex, "height": height, "weight": weight,
            "bmi": bmi, "children": children, "smoker": smoker, "region": region}


def predict(model, profile, **changes):
    """프로필(필요하면 일부 값을 바꿔서)로 연간 의료비(달러)를 예측한다."""
    p = {**profile, **changes}
    X = make_input(p["age"], p["sex"], p["bmi"], p["children"], p["smoker"], p["region"])
    return max(float(model.predict(X)[0]), 0.0)


def won(usd):
    return f"{usd * USD_TO_KRW:,.0f}원"


def bmi_label(bmi):
    if bmi < 18.5:
        return "저체중"
    if bmi < 25:
        return "정상"
    if bmi < OBESE_BMI:
        return "과체중"
    return "비만"


# ----- 기능 1: 연간 의료비 예측 -----
def feature_predict(bundle, profile):
    cost = predict(bundle["model"], profile)
    mae = bundle["test_mae"]
    print("\n[기능 1] 연간 의료비 예측 결과")
    print(f"  BMI: {profile['bmi']:.1f} ({bmi_label(profile['bmi'])})")
    print(f"  예상 연간 의료비: ${cost:,.0f} (약 {won(cost)})")
    print(f"  월 평균 환산    : ${cost / 12:,.0f} (약 {won(cost / 12)})")
    print(f"  ※ 평균 오차 약 ±${mae:,.0f} (약 ±{won(mae)}), 환율 {USD_TO_KRW:,}원/달러 가정")
    print(f"  ※ 모델: {bundle['model_name']}, 평가 데이터 R² {bundle['test_r2']:.2f}")


MENU = [
    ("1", "연간 의료비 예측", feature_predict),
]


def main():
    if not MODEL_PATH.is_file():
        raise SystemExit(f"모델 파일이 없습니다: {MODEL_PATH}\n먼저 medical_cost_model.py를 실행해 주세요.")
    bundle = joblib.load(MODEL_PATH)

    print("=" * 50)
    print("  나의 의료비 예측 도우미")
    print("  (미국 공개 의료비 데이터 insurance.csv 기반 참고용 예측)")
    print("=" * 50)
    profile = read_profile()

    while True:
        print("\n메뉴를 선택해 주세요.")
        for key, name, _ in MENU:
            print(f"  {key}. {name}")
        print("  9. 정보 다시 입력")
        print("  0. 종료")
        choice = input("선택: ").strip()
        if choice == "0":
            print("이용해 주셔서 감사합니다. 건강하세요!")
            break
        if choice == "9":
            profile = read_profile()
            continue
        for key, _, func in MENU:
            if choice == key:
                func(bundle, profile)
                break
        else:
            print("  메뉴 번호를 다시 확인해 주세요.")


if __name__ == "__main__":
    try:
        main()
    except (EOFError, KeyboardInterrupt):
        print("\n입력이 취소되었습니다.")
