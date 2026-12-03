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


# ----- 기능 2: 금연·감량 절감 시뮬레이션 -----
def feature_simulate(bundle, profile):
    model = bundle["model"]
    now = predict(model, profile)
    print("\n[기능 2] 금연·감량 시 의료비 절감 시뮬레이션")
    print(f"  현재 예상 연간 의료비: ${now:,.0f} (약 {won(now)})")

    target_bmi = 24.9  # 정상 BMI 상한
    target_weight = target_bmi * (profile["height"] / 100) ** 2
    scenarios = []
    if profile["smoker"] == "yes":
        scenarios.append(("금연", {"smoker": "no"}))
    if profile["bmi"] > target_bmi:
        lose = profile["weight"] - target_weight
        scenarios.append((f"정상 체중까지 {lose:.1f}kg 감량", {"bmi": target_bmi}))
        if profile["smoker"] == "yes":
            scenarios.append(("금연 + 감량", {"smoker": "no", "bmi": target_bmi}))
    if not scenarios:
        print("  현재 입력 조건에 적용할 금연·감량 시나리오가 없습니다.")
        return

    for name, change in scenarios:
        after = predict(model, profile, **change)
        saved = now - after
        rate = saved / now * 100 if now else 0
        print(f"  - {name} → ${after:,.0f}  (연 {won(saved)} 절감, {rate:.0f}%)")

    if profile["bmi"] > target_bmi:
        extra = read_number("  직접 감량해 볼 몸무게 (kg, 0~50, 건너뛰려면 0): ", 0, 50)
        if extra > 0:
            new_bmi = calc_bmi(profile["height"], profile["weight"] - extra)
            after = predict(model, profile, bmi=new_bmi)
            print(f"  - {extra:.1f}kg 감량 (BMI {new_bmi:.1f}) → ${after:,.0f}  (연 {won(now - after)} 절감)")


# ----- 기능 3: 또래 비교 + 월 적립액 계산 -----
def feature_compare(bundle, profile):
    cost = predict(bundle["model"], profile)
    ref = bundle["reference"]
    peers = ref[(ref["sex"] == profile["sex"]) & ((ref["age"] - profile["age"]).abs() <= 5)]
    sex_name = "남성" if profile["sex"] == "male" else "여성"
    print("\n[기능 3] 또래 비교 + 월 적립액 계산")
    print(f"  비교 집단: {profile['age'] - 5}~{profile['age'] + 5}세 {sex_name} {len(peers)}명 (중복 제거 후 전체 데이터)")
    peer_mean = peers["charges"].mean()
    rank = (peers["charges"] < cost).mean() * 100
    print(f"  또래 평균 의료비: ${peer_mean:,.0f} (약 {won(peer_mean)})")
    print(f"  나의 예상 의료비: ${cost:,.0f} (약 {won(cost)})")
    diff = cost - peer_mean
    status = "많은" if diff > 0 else "적은"
    print(f"  → 또래 평균보다 ${abs(diff):,.0f} {status} 편이며, 또래의 {rank:.0f}%가 나보다 의료비가 적습니다.")

    years = read_number("  의료비를 대비해 모을 기간 (년, 1~30): ", 1, 30, integer=True)
    buffer = read_choice("  여유 비율 (1=10%, 2=20%, 3=30%): ", {"1": 0.1, "2": 0.2, "3": 0.3})
    # 해마다 나이가 한 살씩 늘어난다고 보고 연도별 예상 의료비를 더한다.
    # 학습 데이터의 최대 나이가 64세이므로 64세를 넘는 해는 64세 기준으로 계산한다.
    yearly = [predict(bundle["model"], profile, age=min(profile["age"] + i, 64)) for i in range(years)]
    total = sum(yearly) * (1 + buffer)
    monthly = total / (years * 12)
    last_age = profile["age"] + years - 1
    print(f"  연도별 예상 의료비: {profile['age']}세 ${yearly[0]:,.0f} → {last_age}세 ${yearly[-1]:,.0f}")
    if last_age > 64:
        print("  ※ 학습 데이터 범위(64세)를 넘는 해는 64세 기준으로 계산했습니다.")
    print(f"  {years}년 동안 필요한 의료비(여유 {buffer:.0%} 포함): 약 {won(total)}")
    print(f"  → 매달 약 {won(monthly)}씩 적립하면 됩니다.")


MENU = [
    ("1", "연간 의료비 예측", feature_predict),
    ("2", "금연·감량 절감 시뮬레이션", feature_simulate),
    ("3", "또래 비교 + 월 적립액 계산", feature_compare),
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
