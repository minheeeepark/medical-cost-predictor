# 나의 의료비 예측 도우미

나이, 성별, 키·몸무게, 자녀 수, 흡연 여부, 거주 지역을 입력하면 **1년 의료비를 예측**해 주는 터미널(CLI) 프로그램입니다.
「데이터과학과 인공지능」 과제(데이터 기반 예측 모델 및 서비스 개발하기)로 만들었습니다.

## 기능
| 메뉴 | 기능 | 설명 |
|---|---|---|
| 1 | 연간 의료비 예측 | 예측 의료비를 달러·원화와 월 평균으로 보여 주고, BMI와 예상 오차도 함께 안내 |
| 2 | 금연·감량 절감 시뮬레이션 | 금연, 정상 체중(BMI 24.9)까지 감량, 둘 다 했을 때 줄어드는 의료비 비교 + 원하는 감량 kg 직접 입력 |
| 3 | 또래 비교 + 월 적립액 계산 | 같은 성별 ±5세 또래의 평균 의료비와 비교하고, 기간·여유 비율에 맞춘 월 적립액 계산 |

## 모델
- 데이터: `dataset/insurance.csv` (1,338명, 결측치 없음, 중복 1행 제거 → 1,337명)
- 파생 변수: 나이², 흡연×비만(BMI≥30), 흡연×BMI (`src/features.py`)
- 전처리: StandardScaler(수치형), OneHotEncoder(범주형)를 Pipeline으로 묶음
- 비교 알고리즘(5-겹 교차검증): 선형회귀, Ridge, 결정트리, 랜덤포레스트, 그레이디언트부스팅
- 최종 모델: **Ridge(alpha=3)**, 평가 데이터 **R² 0.910**, MAE 약 $2,258

## 실행 방법
```bash
pip install -r requirements.txt
cd src
python medical_cost_model.py   # 모델 학습 후 models/medical_cost_model.joblib 저장
python medical_cost_app.py     # 프로그램 실행
python make_figures.py         # (선택) 보고서 그림 3개를 figures/ 폴더에 저장
```

## 파일 구성
```
dataset/insurance.csv        학습 데이터
src/features.py              파생 변수 함수 (모델 코드와 앱이 함께 사용)
src/medical_cost_model.py    모델 생성 코드
src/medical_cost_app.py      응용 SW (CLI)
src/make_figures.py          보고서 그림 생성 코드
figures/                     보고서에 사용한 그림
models/                      학습된 모델 저장 위치 (실행 시 생성)
```

## 주의
- 미국 인구통계를 바탕으로 만든 의료비 모의(시뮬레이션) 데이터로 학습한 참고용 예측이며, 실제 의료비나 한국 의료비와는 다를 수 있습니다.
- 원화 환산은 1달러 = 1,400원으로 가정했습니다 (`USD_TO_KRW` 값으로 변경 가능).

## 출처
- 데이터: Brett Lantz, *Machine Learning with R* 예제 데이터 (Kaggle "Medical Cost Personal Datasets"),
  https://github.com/stedy/Machine-Learning-with-R-datasets
- 코드 구조 참고: 강의 예제 https://github.com/cgsong0730/ds_and_ai (assignment/ex_auto_logistic_model.py, ex_auto_logistic_app.py)
- GitHub Copilot 등 AI 코딩 도구의 도움을 받아 작성했습니다.
