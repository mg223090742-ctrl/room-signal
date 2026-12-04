# -*- coding: utf-8 -*-
"""
교실 공기 신호등 — 8-1 AI 모델 학습 스크립트
입력: 최근 1시간(=12행, 5분 간격) 온도·습도·조도의 변화량 + 시각(sin/cos)
출력: 그 5분의 '사용 중' 확률 (정답 = motion > 0)
모델: ExtraTreesClassifier (나무 50개, 깊이 8) — 전체 / 온도+시각 / 시각만, 3개를 내보낸다.
검증: 구간(run) 하나씩 빼고 나머지로 학습 (leave-one-session-out, run0<->run1)

실행: python train_occupancy_model.py  (같은 폴더에 microbit5_time_added.csv 필요)
출력: occupancy_model.json (브라우저에서 바로 불러와 쓰는 모델 파일)
"""
import json
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import roc_auc_score, recall_score, precision_score, accuracy_score
from sklearn.isotonic import IsotonicRegression

FILE = 'microbit5_time_added.csv'
LAG = 12          # 12 * 5분 = 1시간
N_EST, DEPTH = 50, 8

FEATURE_SETS = {
    'full':      ['d_temp_C', 'd_humid_pct', 'd_light', 'hour_sin', 'hour_cos'],
    'temp_time': ['d_temp_C', 'hour_sin', 'hour_cos'],
    'time_only': ['hour_sin', 'hour_cos'],
}


def tree_to_json(t):
    tt = t.tree_
    return {
        'feature': tt.feature.tolist(), 'threshold': tt.threshold.tolist(),
        'children_left': tt.children_left.tolist(), 'children_right': tt.children_right.tolist(),
        'value': [v[0].tolist() for v in tt.value],
    }


def main():
    df = pd.read_csv(FILE, encoding='utf-8-sig')
    df['run'] = (df['Time (seconds)'].diff() < 0).cumsum()
    df['occupied'] = (df['motion'] > 0).astype(int)
    df['hour_sin'] = np.sin(2 * np.pi * (df['hour'] + df['min'] / 60) / 24)
    df['hour_cos'] = np.cos(2 * np.pi * (df['hour'] + df['min'] / 60) / 24)
    for col in ['temp_C', 'humid_pct', 'light']:
        df[f'd_{col}'] = df.groupby('run')[col].transform(lambda s: s - s.shift(LAG))

    models_out = {}
    for name, feats in FEATURE_SETS.items():
        data = df.dropna(subset=feats).reset_index(drop=True)

        # 구간 교차검증 (run0<->run1) : AUC / 재현율 / 정밀도 + 보정용 out-of-fold 확률
        oof = np.zeros(len(data))
        aucs, recs, precs, accs = [], [], [], []
        for test_run in [0, 1]:
            tr, te = data[data['run'] != test_run], data[data['run'] == test_run]
            m = ExtraTreesClassifier(n_estimators=N_EST, max_depth=DEPTH, class_weight='balanced', random_state=42)
            m.fit(tr[feats], tr['occupied'])
            p = m.predict_proba(te[feats])[:, 1]
            oof[data['run'].values == test_run] = p
            pred = (p >= 0.5).astype(int)
            aucs.append(roc_auc_score(te['occupied'], p))
            recs.append(recall_score(te['occupied'], pred))
            precs.append(precision_score(te['occupied'], pred, zero_division=0))
            accs.append(accuracy_score(te['occupied'], pred))
        auc, rec, prec, acc = float(np.mean(aucs)), float(np.mean(recs)), float(np.mean(precs)), float(np.mean(accs))

        # 보정(isotonic) — out-of-fold 확률 기준으로 적합
        iso = IsotonicRegression(out_of_bounds='clip', y_min=0, y_max=1)
        iso.fit(oof, data['occupied'])
        data['_calib_oof'] = iso.predict(oof)

        # 성공기준2: 수업시간대(8~18시) 빈 교실 비율 오차 — 확률 '평균'으로 추정 (임계값 아님!)
        empty_errs = []
        for r in [0, 1]:
            sub = data[(data['run'] == r) & (data['hour'] >= 8) & (data['hour'] <= 18)]
            if len(sub) == 0:
                continue
            actual_empty = (sub['occupied'] == 0).mean()
            est_empty = (1 - sub['_calib_oof']).mean()
            empty_errs.append(abs(actual_empty - est_empty) * 100)

        # 배포용 최종 모델: 전체 데이터로 재학습
        final_model = ExtraTreesClassifier(n_estimators=N_EST, max_depth=DEPTH, class_weight='balanced', random_state=42)
        final_model.fit(data[feats], data['occupied'])
        raw_all = final_model.predict_proba(data[feats])[:, 1]
        data['_calib_all'] = iso.predict(raw_all)
        hourly_rate = data.groupby('hour')['_calib_all'].mean()
        hourly_full = {str(h): float(hourly_rate.get(h, 0.0)) for h in range(24)}

        models_out[name] = {
            'features': feats,
            'forest': [tree_to_json(est) for est in final_model.estimators_],
            'calibration': {'x': iso.X_thresholds_.tolist(), 'y': iso.y_thresholds_.tolist()},
            'hourly_baseline': hourly_full,
            'validation': {
                'auc': round(auc, 3), 'recall': round(rec, 3), 'precision': round(prec, 3),
                'accuracy': round(acc, 3), 'empty_room_error_pp': [round(e, 1) for e in empty_errs],
            },
        }
        print(f'[{name:10s}] AUC={auc:.3f}  recall={rec:.3f}  precision={prec:.3f}  '
              f'빈교실오차={[round(e,1) for e in empty_errs]}%p')

    out = {
        'lag_steps': LAG,
        'models': models_out,
        'rules': {'occupied_threshold': 0.5, 'empty_threshold': 0.2},
        'fallback_order': ['full', 'temp_time', 'time_only'],
        'note': '센서 경고(조도 고착 등)가 있으면 temp_time으로, 온도까지 못 믿으면 time_only로 전환',
    }
    with open('occupancy_model.json', 'w', encoding='utf-8') as f:
        json.dump(out, f, separators=(',', ':'))
    print('\n저장 완료: occupancy_model.json')


if __name__ == '__main__':
    main()
