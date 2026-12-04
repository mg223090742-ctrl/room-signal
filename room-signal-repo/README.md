# Room Signal (교실 공기 신호등)

PPSD 프로젝트 — 교실 온습도 센서 값을 보고 환기가 필요한지 한 화면의 신호(초록/노랑/빨강)로 보여주는 교사용 웹앱입니다.

- 배포 주소(Claude Artifact): https://claude.ai/artifact/CVNZG12ZKyu4fXpHHHgi8E

## 파일 구성

| 파일 | 설명 |
| --- | --- |
| `signal_app.html` | 웹앱 전체(HTML+CSS+JS 한 파일, 서버 없음). 브라우저에서 바로 열면 실행됩니다. |
| `occupancy_model.json` | ExtraTrees 3종(full / temp_time / time_only) 모델을 JSON으로 저장한 것. signal_app.html이 이 파일을 읽어 계산합니다. |
| `train_occupancy_model.py` | occupancy_model.json을 만든 재학습 스크립트. |
| `microbit5_time_added.csv` | 같은 분대 DS팀이 측정한 원본 센서 자료(온도·습도·기압·먼지·사람 움직임, 1,125행). |
| `report.md`, `rules.json`, `ventilation_rules.json`, `decision_tree_ventilate.joblib` | 같은 분대 HAIP팀에서 인수받은 자료(진단 리포트, 임계값 규칙, 의사결정트리 모델). ExtraTrees 재학습의 출발점이 된 자료입니다. |

## 실행 방법

설치 없이 `signal_app.html`을 브라우저로 열기만 하면 됩니다(별도 서버 불필요).

## 참고

자세한 개발 과정·테스트 결과·한계는 PPSD 결과보고서를 참고하세요.
