# 실물용 정책

- 실물 노드는 `policy_best.npz`(NumPy Actor)와 `policy_best.json`(환경 버전, 체크섬)을 한 쌍으로 읽는다.
- 들어 있는 파일은 최종 정책이다: 현재 환경(`advanced_pick_place_topcam20_loadgrasp_levelgrasp_openonce_realservo_sb3_v5`, 20차원 관측 / 5차원 행동), 171만 step. 다시 학습하면 `tools/export_actor.py`로 같은 이름에 덮어쓴다(루트 `practice.md` 2.2절).
