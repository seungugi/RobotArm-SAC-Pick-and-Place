# 임베디드 시스템 텀프로젝트 최종 보고서
## SO-101 6축 로봇팔과 상단 비전 기반 SAC 강화학습 단일 큐브 Pick-and-Place (Advanced)

| 항목 | 내용 |
| :--- | :--- |
| **분반·조** | 화요일 분반 12조 (`TermProject_12_Tue_Advanced`, `ROS_DOMAIN_ID=12`) |
| **선택 Task 및 등급** | **Advanced** — 단일 큐브 무작위 배치 Pick-and-place |
| **팀원 구성** | `202155582 이승욱`, `202455302 김가연`, `202055648 이상훈` |
| **개발 플랫폼** | MuJoCo 3.11.0 · ROS 2 · NVIDIA Jetson · SO-101 (`STS3215`) |
| **최종 배포 모델** | 정책: `TermProject_12_SAC/policies/policy_best.npz` (`1,710,000 steps`, `20-128-ReLU-128-ReLU-5-tanh`)<br>비전: `TermProject_12_YOLO/source_code/week07_vision_control/models/vision_obb_best.pt` (`YOLO11n-OBB`, `mAP50=0.995`) |
| **환경 버전 계약** | `advanced_pick_place_topcam20_loadgrasp_levelgrasp_openonce_realservo_sb3_v5` |

---

## 목차

1. [Task 정의 및 시스템 아키텍처](#1-task-정의-및-시스템-아키텍처)
   - 1.1 선택 과제(Advanced) 명세 및 공통 조건 준수 설계
   - 1.2 디렉터리 구조 및 모듈별 책임
   - 1.3 전체 시스템 아키텍처 (학습–배포–실물 런타임)
2. [구현 방법: 관측·행동·보상·제어 및 Sim-to-Real 대응](#2-구현-방법-관측행동보상제어-및-sim-to-real-대응)
   - 2.1 에피소드 데이터 및 제어 흐름 (6단계 실행 파이프라인)
   - 2.2 20차원 관측 공간(Observation) 및 비전·추적 전처리 설계
   - 2.3 5차원 행동 공간(Action) 및 경계 조건부 DLS 역기구학 제어기
   - 2.4 잠재함수 기반 V5 보상(Reward) 및 하이브리드 커리큘럼 설계
   - 2.5 Sim-to-Real 대응: 서보·카메라 도메인 랜덤화 및 실물 미세 보정
3. [시뮬레이션 실험 결과 및 종료 원인 분석](#3-시뮬레이션-실험-결과-및-종료-원인-분석)
   - 3.1 시뮬레이션 평가 체계 및 로그 기록 구조
   - 3.2 단계별 종료 원인(`timeout_<phase>`) 분류 및 보조 정량 검증
4. [비교실험: 기본 방법 vs 개선 방법](#4-비교실험-기본-방법-vs-개선-방법)
   - 4.1 파지 기울기 제어 및 보상 비교 (상단 수직 접근 vs 20°~30° 저각도 파지)
   - 4.2 탐색 커리큘럼 및 리플레이 버퍼 크기 비교 (정책 붕괴 방지 검증)
   - 4.3 이상적 시뮬레이터 vs 실물 서보 피팅(`realism`) 및 보간 프로파일 비교
   - 4.4 상단 비전 YOLO11n-OBB 파인튜닝 비교 (`cube_obb` vs `cube_obb2`)
5. [문제 해결 및 심층 분석 (Troubleshooting)](#5-문제-해결-및-심층-분석-troubleshooting)
   - 5.1 [핵심 사례] 손목 하향 꺾임에 의한 상단 카메라 큐브 가림(Self-Occlusion) 해결
   - 5.2 추가 트러블슈팅 사례 종합 (채터링, 그리퍼 플래핑, 오프셋, Z축 제한, 통신 지연)
   - 5.3 트러블슈팅 전후 비교 요약표
   - 5.4 남은 한계 및 향후 개선 방향
6. [재현성 가이드: 의존성, 설정 경로 및 실행 커맨드](#6-재현성-가이드-의존성-설정-경로-및-실행-커맨드)
7. [팀원별 기여 및 협업 내역](#7-팀원별-기여-및-협업-내역)
8. [부록: PDF 변환 및 최종 제출물 점검 체크리스트](#8-부록-pdf-변환-및-최종-제출물-점검-체크리스트)

---

## 1. Task 정의 및 시스템 아키텍처

### 1.1 선택 과제(Advanced) 명세 및 공통 조건 준수 설계

우리 12조는 세 가지 방식 **Advanced**, 단일 큐브 Pick-and-place 과제를 선택하였다. 과제 안내서의 공통 시작·성공 조건을 시뮬레이션(`week12_sac/env.py`, `reward.py`)과 실물 제어 노드(`term_robot_control/policy_node.py`, `arm_driver.py`) 양쪽에 하드코딩된 스크립트(`task_contract.py`)로 강제 고정하여 원하는 기준을 맞출 수 있도록 설정했다.

| 평가 기준 항목 | 과제 안내서 요구 조건 | 본 프로젝트 구현 및 검증 근거 (파일·함수·수치) |
| :--- | :--- | :--- |
| **조작 물체 및 작업판** | 한 변 `25 mm` 배정 색상 큐브, `60×60 mm` 체커 작업판, 빨간 기준점 `(0.270, 0.000) m` | `advanced_scene.xml` 내 `object_cube_geom` 반변 `0.0125 m`(`CUBE_SIDE=0.025`), 질량 `0.011 kg`, 초록색 큐브 적용. `physicai_arm.xml` 작업판 표면 `SURFACE = -0.0048495945 m`, 기준점 사이트 `(0.270, 0.000)` 일치. |
| **무작위 시작 배치** | `base_link` 기준 중심 `X ∈ [0.270, 0.330] m`, `Y ∈ [-0.060, 0.060] m`, `yaw ∈ [-π, π]` | `Env.reset()`에서 `rng.uniform(0.270, 0.330)`, `rng.uniform(-0.060, 0.060)`, `rng.uniform(-np.pi, np.pi)`로 매 회차 샘플링. 평가 시 인위적 위치 고정이나 시나리오 기각 미사용(`evaluate_official`). |
| **초기 로봇 자세** | 빈 그리퍼로 물체와 비접촉 준비 자세에서 시작 | `task_contract.py`의 접힌 자세 `FOLDED = [0.042951, -1.498699, 1.478757, 0.898913, 1.616816, 0.003068] rad`에서 시작. 리셋 직후 `if self.touch: raise RuntimeError('initial contact')`로 비접촉 검증. 실물은 `PolicyNode.home_step()`이 동일 `READY` 자세로 자동 복귀·안정화(`0.5 s`) 후 시작. |
| **수행 시간 제한** | 시작 신호 후 `30초` 이내 유지 조건까지 완료 | 정책 주기 `DT = 0.1 s`(`10 Hz`), 물리 스텝 `0.002 s`(`SUBSTEPS = 50`). 시뮬레이션 `e.n >= 15000`(`30.0 s`) 및 실물 `now - self.start >= 30` 또는 `self.n >= 300` 도달 시 즉시 종료(`stop('trial limit')`). |
| **집기·리프트·운반** | 작업면에서 들어 올린 뒤 목표 영역으로 운반 (밀기/끌기 불인정) | `RewardState.sample()`에서 양측 손가락 접촉(`e.dual`, 접촉력 `> 0.005 N`)과 그리퍼 서보 조임 부하(`true >= 0.50`)가 `0.04 s` 지속되어야 파지 인정. 목표 상공에서 바닥 비접촉 공중 상태(`h > 2 mm`, `not e.support`)를 거친 `carried_in == True` 이력이 없으면 해제·성공 판정 불가. |
| **목표 영역 및 해제·유지** | `(0.390, 0.000) m` 중심 `50×50 mm` 내부에 밑면 전체 포함 + 그리퍼 완전 해제 후 2초 유지 | `inside_goal()` 및 `Env.measure()`가 큐브 중심이 아닌 **8개 3D 꼭짓점 전체의 XY 투영**이 `|x - 0.390| <= 0.025 m`, `|y| <= 0.025 m` 안에 있는지 검사(기울어진 돌출 배제). 해제(`jaw >= 0.50 rad`, 로봇 비접촉, 해제 후 이동 `<= 10 mm`) 후 바닥 지지·정지(`linear_speed < 0.02 m/s`, `angular_speed < 0.5 rad/s`) 상태로 `SUCCESS_STABLE_S = 2.0 s` 연속 유지 시에만 최종 성공 인정. |

### 1.2 디렉터리 구조 및 모듈별 책임

프로젝트 구조는 다음의 3계층으로 분리되어 있다.
* PC/Jetson 겸용 RL 학습·시뮬레이션 영역(`TermProject_12_SAC/sac_lab`)
* Jetson 실물 ROS 2 제어 패키지(`term_robot_control`)
* 상단 카메라 YOLO11n-OBB 비전 패키지(`week07_vision_control`)

기구학·관측·카메라 투영 코드는 학습과 실물 노드가 동일한 수식과 상수를 공유한다.

```text
RobotArm-SAC-Pick-and-Place/
├── pyproject.toml, uv.lock, Makefile      # SAC 학습/시뮬레이션 Python 3.10 의존성 잠금 및 단축 타깃
├── scripts/                               # setup_sac.{ps1,sh}, check_sac_env.py, local_ros.sh (Jetson 런타임 환경)
├── TermProject_12_SAC/
│   ├── policies/
│   │   ├── policy_best.npz                # 최종 배포용 순수 NumPy Actor 가중치 (w0..w2, b0..b2)
│   │   └── policy_best.json               # 학습 스텝(1.71M), 아키텍처, 환경 버전 및 SHA-256 체크섬
│   ├── sac_lab/
│   │   ├── config.yaml                    # Task, SAC 하이퍼파라미터, Realism(서보/지연), Curriculum 설정
│   │   ├── models/                        # advanced_scene.xml, physicai_arm.xml, robot.xml 및 STL 충돌 메시
│   │   └── week12_sac/                    # Gymnasium 환경(env.py), 보상(reward.py), 제어(control.py), 학습/평가
│   ├── source_code/term_robot_control/    # Jetson 실물 ROS 2 제어 패키지
│   │   ├── config/                        # joints.yaml (서보/안전 한계), real_arm_calibration.yaml (실측 보정)
│   │   └── term_robot_control/            # policy_node.py (10Hz 추론), arm_driver.py (100Hz 서보 제어) 등
│   └── tools/                             # export_actor.py, cube_pose.py, sim_twin.py, sim_compare.py
└── TermProject_12_YOLO/
    ├── calibration/camera.yaml            # 640x480 픽셀 -> base_link 보드 평면 3x3 호모그래피 행렬
    ├── training_results/                  # cube_obb(1차), cube_obb2(2차 최종) YOLO 학습 로그(results.csv)
    └── source_code/
        ├── yolo_dataset_tool.py, yolo_finetune.py, yolo_obb_live.py
        └── week07_vision_control/         # top_camera_publisher.py, yolo_object_detector.py, vision.yaml
```

| 구분 | 핵심 파일 경로 | 주요 클래스 / 함수 | 모듈 책임 및 역할 |
| :--- | :--- | :--- | :--- |
| **공통 계약·기구학** | `week12_sac/task_contract.py`<br>`week12_sac/chain_data.py`<br>`week12_sac/clearance_data.py` | `FOLDED`, `WORK_LOW`, `WORK_HIGH`<br>`CHAIN`, `LIMITS`, `HULLS` | 환경 버전 문자열, 초기 관절각, 작업공간 경계, `robot.xml`에서 추출한 정밀 FK 체인 및 링크별 충돌 메시 컨벡스 헐 정점 정의 (실물 패키지와 동일 사본 공유) |
| **역기구학·안전제어** | `week12_sac/control.py`<br>`term_robot_control/control.py`<br>`term_robot_control/guards.py` | `frame()`, `clearance()`, `bounded_dls()`<br>`motor_target()`, `guarded_target()`<br>`pitch_goal()`, `backstop_safe()` | MuJoCo 의존성 없는 순수 NumPy FK/야코비안 계산, 박스 제약 감쇠 최소제곱(DLS) IK, 스텝 축소 백트래킹, 보드 관통 방지 및 실물 Pitch 이탈 복구 |
| **관측·상단카메라** | `week12_sac/observation.py`<br>`week12_sac/top_camera.py`<br>`term_robot_control/vision_adapter.py` | `encode_observation()`<br>`detection_from_corners()`, `CubeTracker`<br>`Camera.detection()` | 20차원 정규화 관측 벡터 생성, 4개 OBB 픽셀 꼭짓점의 보드 평면 호모그래피 역투영, 가림 시 파지 추정(`holding_cube`) 또는 직전 좌표 유지 |
| **물리환경·현실화** | `week12_sac/env.py`<br>`week12_sac/realism.py`<br>`week12_sac/gripper_load.py` | `Env`, `MovingJawContactEnv`<br>`Realism.sample()`<br>`GripperLoad`, `SimGripper` | 2 ms 물리 시뮬레이션, 8꼭짓점 목표 포함 검사, 실물 로그 기반 서보 강성(`kp`)·마찰·지연 도메인 랜덤화, 오프스크린 세그멘테이션 가림 모사, 그리퍼 조임 부하 모델링 |
| **보상·커리큘럼** | `week12_sac/reward.py`<br>`week12_sac/curriculum.py`<br>`week12_sac/motion_history.py` | `RewardState`, `transition_reward()`<br>`hand_potential()`, `pitch_potential()`<br>`SuccessStateReplay`, `ready_start()` | 25개 세부 보상 항 계산, 20°~30° 수평 파지 품질 가중, 리워드 해킹 차단, 개방 접근 시작(30%) 및 중간 단계 스냅샷 복원(48%) 커리큘럼 래퍼 |
| **학습·평가·변환** | `week12_sac/train.py`<br>`week12_sac/evaluate.py`<br>`tools/export_actor.py` | `ValidationCallback`, `RewardBreakdownCallback`<br>`evaluate_model()`, `evaluate_official()`<br>`export()` | SB3 SAC 학습/재개(`--resume`), 보상 분해 CSV 로깅, Seed 0~9 공식 평가 및 `1280×480` 통합 MP4 녹화, PyTorch MLP → NumPy `.npz` 무손실 추출 |
| **비전 인식(ROS 2)** | `week07_vision_control/top_camera_publisher.py`<br>`week07_vision_control/yolo_object_detector.py`<br>`week07_vision_control/vision_common.py` | `TopCameraPublisher`<br>`YoloObjectDetector`<br>`BoardMapper`, `extract_detections()` | Jetson CSI 카메라 GStreamer 캡처(`1920×1080@30fps` → `640×480@20Hz` `/top_cam`), CUDA YOLO11n-OBB 추론 및 `/vision/cube/corners` 발행(`depth=1` 최신 유지) |
| **실물 추론·드라이버** | `term_robot_control/policy_node.py`<br>`term_robot_control/arm_driver.py`<br>`term_robot_control/hardware_interface.py` | `PolicyNode`, `Actor`, `GraspXY`<br>`CubeXYDeadband`, `ArmDriver`<br>`FeetechBus`, `soft_fraction()` | 10 Hz NumPy 정책 추론, 자동 호밍, 서보 부하 기반 파지 위치 추적, 100 Hz S-커브(`95 ms`) 보간, `SimGripper` 성형, `STS3215` 단일 패킷 `groupSyncWrite` 구동 |

### 1.3 전체 시스템 아키텍처 (학습–배포–실물 런타임)

실물 로봇 구동 시 Jetson의 GPU 자원은 오직 YOLO11n-OBB 비전 추론에만 할당하고, 제어 정책은 PyTorch나 MuJoCo 없이 `actor.py`의 22줄 순수 NumPy 행렬 연산(`float32`)으로 실행하도록 분리하여 임베디드 환경에서의 의존성 충돌과 추론 지연 지터(jitter)를 제거하였다.

```mermaid
flowchart LR
    subgraph Train["오프라인 학습 및 추출 (PC / Jetson, uv Python 3.10)"]
        MJ["MuJoCo 3.11 물리 엔진 (env.py, realism.py, top_camera.py)"]
        CUR["커리큘럼 및 V5 보상 (curriculum.py, reward.py)"]
        SB3["Stable-Baselines3 SAC (train.py, 1.71M steps)"]
        EXP["가중치 추출기 (export_actor.py)"]
        MJ --> CUR --> SB3 --> EXP
    end

    subgraph Artifact["배포 아티팩트"]
        NPZ["policy_best.npz + .json (20-128-128-5 MLP, SHA-256)"]
        PT["vision_obb_best.pt (YOLO11n-OBB + camera.yaml)"]
    end

    EXP --> NPZ

    subgraph Jetson["실물 런타임 파이프라인 (NVIDIA Jetson, ROS 2 Domain 12)"]
        CAM["top_camera_publisher (CSI 1920x1080 -> 640x480, 20Hz)"]
        YOLO["yolo_object_detector (CUDA 추론, QoS depth=1)"]
        POL["policy_node.py (10Hz: GraspXY + Actor + Bounded DLS IK)"]
        DRV["arm_driver.py (100Hz: 95ms S-Curve + SimGripper + Safety)"]
        BUS["FeetechBus (/dev/ttyACM0, 1Mbps: STS3215 ID 1~6 SyncWrite)"]

        CAM -->|"/top_cam"| YOLO
        YOLO -->|"/vision/cube/corners"| POL
        POL -->|"/v5_measured/joint_targets"| DRV
        POL -->|"/safety/hold"| DRV
        DRV -->|"/v5_measured/joint_states (50Hz + present_load)"| POL
        DRV <-->|"UART 4096 ticks/rev"| BUS
    end

    NPZ --> POL
    PT --> YOLO
```

---

## 2. 구현 방법: 관측·행동·보상·제어 및 Sim-to-Real 대응

### 2.1 에피소드 데이터 및 제어 흐름 (6단계 실행 파이프라인)

실물 로봇과 시뮬레이션에서 한 에피소드(최대 30초, 300스텝)가 시작되어 종료될 때까지의 데이터 및 제어 신호 흐름은 아래 6단계로 작동한다.

```mermaid
sequenceDiagram
    participant C as CSI Camera & YOLO (20Hz)
    participant P as PolicyNode (10Hz, DT=0.1s)
    participant D as ArmDriver (100Hz / State 50Hz)
    participant S as Feetech STS3215 (ID 1~6)

    Note over P,S: [1단계] 에피소드 초기화 및 안전 호밍
    P->>D: /safety/hold (False) - 이전 회차 Hold 해제
    D->>P: /v5_measured/joint_states (실측 영점 보정 q, gripper effort)
    P->>D: frame_id="home" 목표 발행 (바닥 여유 <20mm 시 수직 상승 후 0.3 rad/s 이동)
    Note over C,P: READY 도달 후 0.5s 안정화 및 최신 큐브 검출(<=0.3s) 확인 시 타이머 시작

    loop 매 0.1s 정책 틱 (n = 0 .. 299)
        Note over C,P: [2단계] 관측 수집 및 비전/파지 추적 전처리
        C->>P: /vision/cube/corners (640x480 OBB 4꼭짓점, 타임스탬프)
        P->>P: 호모그래피 역투영 -> CubeXYDeadband(1mm) -> GraspXY 가림/지연 보상
        P->>P: FK(tip, pitch) 계산 및 실물 관측 오프셋(tip_dx, jaw_bias, goal_dx) 반영

        Note over P: [3단계] 20D 관측 인코딩 및 NumPy Actor 추론
        P->>P: obs = encode_observation(...) -> a = Actor.predict(obs) in [-1, 1]^5

        Note over P: [4단계] 기준 자세 보간, 액션 스케일링 및 경계 DLS IK
        P->>P: reference = q + clip_line(command - q, 0.10 rad)
        P->>P: guarded_target(reference, a) -> 5행 야코비안 DLS + 바닥 여유(>=0.5mm) 백트래킹

        Note over P,S: [5단계] ROS 2 명령 발행 및 100Hz 서보 구동
        P->>D: /v5_measured/joint_targets (TARGET_JUMP_LIMIT <= 0.24 rad)
        D->>D: 독립 안전 검증(ARM_TARGET_JUMP <= 0.25, backstop_safe >= -1mm)
        D->>S: 100Hz 95ms S-커브 보간(5축) + SimGripper 성형(6축) -> groupSyncWrite(acc=254)
        S-->>D: 엔코더 위치(6축) 및 그리퍼 부하(주소 60, 2-byte) 피드백
    end

    Note over P,D: [6단계] 완료 또는 30초 도달 시 /safety/hold (True) 발행 및 자세 고정
```

1. **에피소드 시작 및 안전 호밍 (`Env.reset` / `PolicyNode.before_policy`, `home_step`)**:
   - 시뮬레이션은 관절을 `FOLDED`로 즉시 리셋하고 도메인 랜덤화 파라미터(`Realism.sample`)와 큐브 초기 위치·회전을 샘플링한다.
   - 실물 `policy_node.py --execute`는 먼저 이전 회차가 남긴 드라이버 홀드를 해제(`/safety/hold: false`)한 뒤, 이동 링크들의 보드 여유 높이 `clearance(q)[1:].min()`이 `HOME_LIFT_CLEARANCE = 20 mm` 미만이면 작업판 긁힘을 막기 위해 수직 상승 액션(`[0, 0, 1, 0, 0]`, 스텝당 `4 mm`)을 먼저 수행한다. 이후 `HOME_SPEED = 0.3 rad/s`로 `READY`(`FOLDED`)까지 직선 보간 이동하고, `READY_JOINT_TOL = 0.12 rad` 및 `READY_TIP_TOL = 15 mm` 이내에서 `HOME_SETTLE_S = 0.5 s` 동안 정지한 뒤 `VISION_FRESH_S = 0.3 s` 이내의 유효 큐브 검출이 들어오면 30초 카운트다운을 시작한다.
2. **관측 수집 및 전처리 (`on_joints`, `on_vision`, `CubeTracker` / `GraspXY`)**:
   - `arm_driver`가 `50 Hz`로 발행하는 `/v5_measured/joint_states`에는 `real_arm_calibration.yaml`의 6축 실측 영점(`OFFSET`)이 이미 더해진 모델 좌표계 라디안 각도 `q[0..5]`와 그리퍼 서보의 부호 있는 현재 부하율(`effort[5]`, `-1.0~+1.0`)이 담긴다.
   - `yolo_object_detector`가 발행한 `/vision/cube/corners`의 4개 픽셀 꼭짓점은 `detection_from_corners()`를 통해 작업판 평면 호모그래피(`H`)로 역투영된 후 `cv2.minAreaRect`로 중심 `xy`와 겉보기 크기(`sqrt(면적)/0.025`)로 변환된다.
   - 실물에서는 첫 파지 전 YOLO 바운딩 박스의 미세 떨림이 접근 제어를 흔드는 것을 막기 위해 `CubeXYDeadband(1.0 mm)` 필터를 거친다. 접근·운반 중 로봇팔이나 그리퍼가 큐브를 가려 검출이 끊기면, 시뮬레이션의 `CubeTracker`와 실물의 `GraspXY`가 파지 상태 여부를 판별하여 **파지 중이면 이미지 촬영 시각 동기 엔코더 변위(`cube + tip_now - tip_at_grasp`)로 큐브 좌표를 추적(`grip_xy`)**하고, 미파지 상태면 최대 `3.0 s`(`VISION_HOLD_S`) 동안 직전 검출 좌표(`last_xy`)를 유지한다.
3. **정책 추론 (`encode_observation` → `Actor.predict`)**:
   - 정규화된 `float32` 20차원 관측 벡터 `obs`가 `Actor.predict(obs)`에 입력되어 `Linear(20→128) → ReLU → Linear(128→128) → ReLU → Linear(128→5) → tanh` 순전파를 통해 결정론적 행동 `a ∈ [-1, 1]^5`를 산출한다. BLAS 스레드 수를 `1`로 고정(`OPENBLAS/OMP/MKL_NUM_THREADS=1`)하여 `10 Hz` 타이머 지연을 수 밀리초 이내로 억제한다.
4. **액션 스케일링, 기준 자세 클리핑 및 안전 역기구학 (`motor_target`, `guarded_target`)**:
   - 연성 서보의 중력 정상상태 오차(sag)가 매 스텝 재계획되며 팔이 아래로 처지는 현상과, 명령/측정 자세 스위칭 진동을 동시에 막기 위해 계획 기준 자세를 `reference[:5] = q[:5] + (command[:5] - q[:5]) * min(1, 0.10 / max_lag)`로 설정한다.
   - 기준 자세의 FK 위치 `p`와 기울기 `current`에 상대 증분(`ΔXYZ = a[:3] × 8 mm`, `Δpitch = a[4] × 5°`)을 더하고 작업공간 박스(`WORK_LOW`~`WORK_HIGH`) 및 기울기 한계(`[-60°, 75°]`)로 클리핑한 뒤, `bounded_dls()`로 관절 속도·각도 한계 내부에서 5축 관절 증분 `Δq`를 푼다. 그리퍼 목표는 `command[5] + 0.22 × a[3]`로 누적 갱신하여 파지 후 `a[3] <= 0`을 유지하면 닫힘 예압(preload)이 유지되도록 설계하였다.
   - 산출된 목표는 `guarded_target()`에서 스텝 비율 `(1.0, 0.5, 0.25, 0.125, 0.0625)` 순으로 줄여가며 목적함수 단조 감소 여부와 6개 충돌 바디의 보드 여유(`path_safe`, `FLOOR_MARGIN = 0.5 mm`)를 모두 통과하는 최대 스텝만 채택한다. 전체 기각(`scale == 0`) 시 팔은 `reference`에 고정하되 그리퍼 명령은 유지해 파지 중인 큐브를 놓치지 않는다.
5. **ROS 2 토픽 발행 및 100 Hz 서보 제어 (`publish_target` → `ArmDriver._control_step`)**:
   - `policy_node`는 측정 자세 대비 점프량을 `TARGET_JUMP_LIMIT = 0.24 rad`로 제한하여 `/v5_measured/joint_targets`에 발행한다.
   - `arm_driver`는 독립적으로 타임스탬프 신선도(`<= 0.20 s`), 단일 퍼블리셔 여부, 점프 한계(`ARM_TARGET_JUMP = 0.25 rad`), 하드웨어 백스톱(`backstop_safe`: 보드 아래 `-1 mm`, 작업공간 외곽 `2 mm`)을 재검증한 뒤, `100 Hz` 루프에서 팔 5축에 `95 ms` 대칭 S-커브(`soft_fraction`)와 전 관절 공통 속도 비율 제한을 적용하고, 그리퍼에는 `SimGripper` 동역학 모델을 적용해 단일 Sync-Write 패킷으로 6개 서보를 구동한다.
6. **접근 → 파지 → 리프트 → 운반 → 하강 → 릴리즈 및 후퇴의 물리적 동작 흐름**:
   - **접근(Approach)**: 접힌 자세에서 출발하며 그리퍼를 `OPEN_JAW >= 1.40 rad`(실물 상한 `~1.60 rad`)까지 완전히 열고, 기울기를 `20°~30°` 저각도로 맞추면서 고정 핑거 안쪽 면 기준 큐브와 `10 mm` 여유 간격을 둔 개방 웨이포인트에 진입한다.
   - **파지(Grasp)**: 큐브가 양 손가락 사이에 정렬되면 그리퍼를 닫는다(`a[3] < 0`). 큐브 폭(`25 mm`)에 의해 실측 그리퍼 각도가 `~0.12 rad` 부근에서 멈추는 동안 명령 각도는 음수 하한(`-0.175 rad`)까지 내려가며, `SimGripper`가 `BLOCK_GAP(0.08 rad)` 지연을 감지해 최대 닫힘 명령을 인가함으로써 서보 조임 부하(`load >= 0.50`)가 형성된다. 정책은 직전 그리퍼 명령(`obs[19] < 0`)과 멈춘 그리퍼 각도(`obs[7]`)의 조합으로 파지 성공을 스스로 인지한다.
   - **리프트 및 운반(Lift & Carry)**: 큐브 밑면 높이를 `10 mm`(`LIFT_HEIGHT`) 이상 들어 올린 상태로 목표 중심 `(0.390, 0.000) m` 상공(`ARRIVE_XY <= 8 mm`)까지 수평 운반한다.
   - **하강·릴리즈·후퇴(Lower, Release & Retreat)**: 목표 영역 내부에서 큐브 밑면 높이가 `5 mm`(`PLACED_HEIGHT`) 이하가 될 때까지 수직 하강한다(`25°` 기울기 파지 특성상 하단 핑거가 먼저 보드에 닿아 큐브가 `0.1~0.3 mm` 떠 있는 상태에서 정지). 이후 그리퍼를 `0.50 rad` 이상 완전히 열어 큐브를 보드에 안착시키고, 큐브를 건드리지 않도록 손끝을 `20 mm`(`RETREAT_GAP`) 이상 뒤/위로 후퇴시킨 채 2초 정지 조건을 충족하여 회차를 마친다.

---

### 2.2 20차원 관측 공간(Observation) 및 비전·추적 전처리 설계

모든 관측 채널은 시뮬레이터의 특권 정보(실제 접촉력, 큐브 3D 자세, 서보 토크)를 배제하고 **실물 로봇의 엔코더, 상단 RGB 카메라, 정책 자신의 직전 명령 이력만으로 100% 동일하게 구성 가능한 20차원 벡터**(`observation.py`의 `encode_observation`)로 설계하였다.

| 인덱스 | 관측 변수명 | 정규화 수식 (`observation.py`) | 데이터 출처 (시뮬레이션 / 실물) | 설계 의도 및 역할 |
| :---: | :--- | :--- | :--- | :--- |
| `0~2` | 손끝 위치 `tip_xyz` | `(x - 0.300)/0.08`, `y/0.08`, `(z - SURFACE)/0.07` | 측정 관절 `q[:5]`의 FK (`TOOL=[-0.005, 0, 0.0145]`) | 작업판 중심 `(0.300, 0.000)` 및 보드 표면 기준 엔드이펙터 3D 위치 파악 |
| `3~4` | 큐브 위치 `cube_xy` | `(cube_x - 0.300)/0.08`, `cube_y/0.08` | 상단 카메라 호모그래피 검출 / 가림 시 `CubeTracker`·`GraspXY` | 파지 대상의 수평 위치 제공 (가림 시에도 파지 추정치로 연속성 유지) |
| `5~6` | 목표 상대 벡터 `goal - cube` | `(goal_x - cube_x)/0.08`, `(goal_y - cube_y)/0.08` | 목표 `(0.390, 0.000)`(실물 파지 후 `goal_dx` 반영) − `cube_xy` | 운반 방향 및 잔여 거리 직접 제공으로 가치함수·정책 수렴 가속 |
| `7` | 그리퍼 개방각 `jaw` | `jaw` (단위: `rad`, 무스케일링 `~0.0~1.6`) | `q[5]` 측정값 (실물 파지 중 `+0.038 rad` 보정) | 현재 그리퍼 개폐 폭 확인 및 `obs[19]`와의 비교를 통한 파지 상태 추론 |
| `8` | 큐브 겉보기 크기 `size` | `sqrt(a * b) / 0.025` (미검출 시 `0.0`) | 역투영된 OBB 최소면적 사각형 변 길이 `a, b` | 원근 투영에 의한 상승 높이 간접 단서 및 부분 가림 정도 반영 |
| `9` | 비전 검출 여부 `detected` | 검출 `1.0`, 미검출 `0.0` | 현재 프레임 유효 OBB 존재 여부 | `obs[3~6]`이 실시간 카메라 측정값인지 추적기 추정값인지 구분 |
| `10~12` | 직전 위치 행동 `prev_xyz` | `a_prev[0:3] ∈ [-1, 1]^3` | 직전 스텝 정책 출력 | `obs[13~15]`와 대조하여 명령 추종 지연·충돌·작업한계 도달 감지 |
| `13~15` | 직전 손끝 변위 `disp_xyz` | `(tip_now - tip_prev) / 0.008` | 연속 두 스텝 FK 손끝 위치 차분 | 서보 처짐, 바닥 접촉, IK 스케일 축소로 인한 실제 이동 달성률 피드백 |
| `16` | 그리퍼 기울기 `pitch` | `pitch / (π / 2)` | FK 회전행렬 `arctan2(-R[2,0], hypot(R[0,0], R[1,0]))` | 상단 카메라 시야 확보를 위한 `20°~30°` 목표 기울기 유지 상태 관측 |
| `17` | 직전 기울기 행동 `prev_pitch` | `a_prev[4] ∈ [-1, 1]` | 직전 스텝 5번째 정책 출력 | 기울기 제어 명령 이력 제공 |
| `18` | 직전 기울기 변화량 `pitch_delta` | `(pitch_now - pitch_prev) / 5°` | 연속 두 스텝 실측 기울기 차분 | 손목 관절 한계 도달 또는 보드 간섭에 의한 회전 차단 여부 인지 |
| `19` | 직전 그리퍼 행동 `prev_jaw` | `a_prev[3] ∈ [-1, 1]` | 직전 스텝 4번째 정책 출력 | **핵심 파지 추론 채널**: 닫힘 명령(`obs[19] < 0`) 지속 중 `obs[7] ≈ 0.12 rad` 정체 = 큐브 파지 완료 |

**설계 핵심 근거 — 큐브 회전(`yaw`) 채널 제거**: 초기 버전에서는 영상 기반 회전각 2채널(`cos 4θ, sin 4θ`)을 포함했으나, 정사각형 큐브가 상단 카메라 중심에서 벗어날 때 측면이 함께 투영되면서 OBB의 장축 방향이 실제 3D `yaw`와 어긋나는 현상이 발생하였다. 이를 제거하여 관측 차원을 20차원으로 단순화하는 대신, 그리퍼를 최대 개방(`>= 1.40 rad`, 실물 손가락 간격이 `25√2 ≈ 35.4 mm` 대각선 폭보다 충분히 넓음)한 뒤 진입하도록 보상으로 유도하여 임의의 초기 `yaw ∈ [-π, π]`에서도 닫힘 시 자연스럽게 큐브가 정렬되며 파지되도록 해결하였다.

---

### 2.3 5차원 행동 공간(Action) 및 경계 조건부 DLS 역기구학 제어기

정책의 출력 `a = [a_0, a_1, a_2, a_3, a_4]^T ∈ [-1, 1]^5`는 관절 각도를 직접 지정하는 대신 **작업 공간(Task-space) 상대 변위 + 그리퍼 누적 목표 + 그리퍼 피치 증분**으로 매핑된다(`control.py`).

| 행동 채널 | 제어 대상 | 스텝당 최대 변화량 (`SCALE`) | 목표 산출 방식 및 허용 범위 |
| :---: | :--- | :---: | :--- |
| `a[0], a[1], a[2]` | 손끝 카테시안 변위 `ΔX, ΔY, ΔZ` | 각 축 `±8.0 mm` (`XYZ_SCALE=0.008`) | `clip(p + a[:3]*0.008, WORK_LOW, WORK_HIGH)`<br>`X ∈ [0.180, 0.424] m`, `Y ∈ [-0.110, 0.110] m`, `Z ∈ [SURFACE+0.010, 0.135] m` |
| `a[3]` | 그리퍼 개폐 증분 `Δjaw` | `±0.22 rad / step` | **명령 누적식**: `clip(jaw_reference + 0.22 * a[3], -0.1745, 1.7453)` (실물 상한 `1.5957 rad`) |
| `a[4]` | 그리퍼 기울기 증분 `Δpitch` | `±5.0° / step` (`0.0873 rad`) | **측정값 상대식**: `clip(current + a[4]*5°, -60°, 75°)` (`양수 = 아래쪽 하향`) |

**경계 조건부 감쇠 최소제곱(Box-Constrained Damped Least-Squares) 역기구학 (`bounded_dls`)**:
5자유도 팔(`shoulder_pan`, `shoulder_lift`, `elbow_flex`, `wrist_flex`, `wrist_roll`)로 3차원 위치 `p`와 그리퍼 기울기 `pitch`, 그리고 양 손가락의 수평 정렬(`R[2,2] = 0`, 즉 그리퍼 개폐 축이 지면과 평행하도록 롤 고정)을 동시에 제어하기 위해 `5 × 5` 가중 작업 야코비안 `J`와 잔차 벡터 `Δx`를 구성한다(`control.py` L112-121):

$$J = \begin{bmatrix} J_p \\ 0.075 \, J_{\text{pitch}} \\ 0.10 \, ((R e_z \times e_z)^T J_r) \end{bmatrix} \in \mathbb{R}^{5 \times 5}, \quad \Delta x = \begin{bmatrix} p_{\text{des}} - p \\ 0.075 (\theta_{\text{des}} - \theta) \\ -0.10 \, R_{2,2} \end{bmatrix} \in \mathbb{R}^5$$

여기서 `cos(pitch)`가 수직에 가까워질 때의 특이점을 막기 위해 분모를 `max(0.12, hypot(R[0,0], R[1,0]))`로 정규화하였다. 일반 무제약 DLS 해 `(J^T J + λI)^{-1} J^T Δx`를 구한 뒤 관절 한계로 사후 클리핑(post-clipping)하면, 특히 초기 접힌 자세(`FOLDED`) 근처에서 한 관절이 한계에 걸릴 때 나머지 관절의 결합 오차가 보정되지 않아 엉뚱한 방향으로 손끝이 튀는 문제가 발생한다. 이를 해결하기 위해 `bounded_dls()`는 감쇠 계수 `λ = 2 × 10^{-5}`를 둔 엄밀 볼록 이차 계획 문제를 **박스 제약 `lo <= Δq <= hi` 내부에서 직접 풀이**한다:
- 관절별 물리 한계(`LIMITS`), 실측 보정 한계(`calibrated_limits`), 스텝당 최대 속도 한계(`0.095 × [1.0, 1.0, 1.0, 1.5, 2.0] rad`)의 교집합으로 `[lo, hi]`를 정의하고,
- 초기 투영 해에서 시작해 최대 30회의 좌표 하강(Coordinate Descent)과 비포화 자유 변수 부분공간(free-variable subspace) 선형 보정을 반복하여 수렴 오차 `10^{-6} rad` 이내의 정확한 제약 최적해를 실시간으로 도출한다.

---

### 2.4 잠재함수 기반 V5 보상(Reward) 및 하이브리드 커리큘럼 설계

다단계 조작 과제에서 흔히 발생하는 리워드 해킹(큐브 근처에서 그리퍼 여닫기 반복, 들어 올렸다 내려놓기 반복, 바닥으로 큐브 밀어 넣기, 높은 곳에서 투하하기)을 원천 차단하기 위해 `week12_sac/reward.py`에 **상태 잠재함수 차분(Potential Difference) + 최고 기록 갱신(High-Water Mark) + 1회성 마일스톤 + 파지 품질 계수 `q`** 구조를 결합한 25개 보상 항을 설계하였다.

| 단계 / 범주 | 보상 항 (`TERMS`) | 핵심 수식 및 작동 조건 (`reward.py`) | 가중치 / 보너스 | 리워드 해킹 방지 및 물리적 설계 근거 |
| :--- | :--- | :--- | :---: | :--- |
| **접근·개방** | `approach`, `ready`, `close`, `cube_push` | `hand_potential(s') - hand_potential(s)`: 고정 핑거 법선 간격 `10 mm` 개방 웨이포인트 접근(`-160 * reach`) + 원거리 개방 부족 감점(`-3 * deficit`) + 근접 닫힘 크레딧(`+6 * near * credit`). 준비 완료 시 `ready` 보너스, 조기 닫힘/재개방 감점, 파지 전 큐브 밀침 `-60 * Δxy` | 접근 `160/m`<br>`ready +2.0`<br>조기닫힘 `-0.5`<br>밀침 `-60/m` | `ready_open` 달성 전에는 닫힘 크레딧 상한을 고정해 접근 중 개폐 펌핑 이득을 제거하고, 준비 완료 후 그리퍼가 `1.35 → 0.21 rad`로 닫힘에 따라 목표점을 `10 mm` 간격에서 접촉면(`-1 mm`)으로 선형 이동 |
| **수평 기울기** | `pitch` | `pitch_potential(s') - pitch_potential(s)`: 접근 오차 `35 mm → 10 mm` 구간에서 `20°~30°`(`25° ± 5°`)일 때 최고점 `+2.0`, `55°` 이상 이탈 시 `0`으로 선형 감소 | 최대 `+2.0`<br>(잠재값 차분) | 상태 잠재함수 차분이므로 파지점 근처에서 손목을 위아래로 흔들어도 순보상 합계는 `0` |
| **파지 확인 및 유지** | `grasp`, `hold_open` | 양측 핑거 접촉(`dual`) + 그리퍼 부하 `>= 0.50`이 `0.04 s` 지속 시 파지 확정. 파지 품질 `q = q_open * q_pitch * q_vis` 계산 후 최초 1회 지급. 하강 전 열림 행동(`a[3] > 0`) 시 미세 감점 | `8.0 * q`<br>열림 `-0.05 * a[3]` | `q_open`(준비 충족 `1.0`, 미충족 `0.3`), `q_pitch`(`<=30°` `1.0` → `60°` `0.1`), `q_vis`(가시율 `>=90%` `1.0` → `50%` `0.1`)의 곱으로 **카메라를 가리지 않는 저각도 정석 파지**에 높은 보상 부여 |
| **상승(Lift)** | `lift`, `stage_bonus` | `450 * progress(min(h, 0.010))`: 에피소드 최고 높이 `best_lift` 갱신분만 양(+) 보상, 하강 시 감점. `h >= 10 mm` 최초 도달 시 마일스톤 | `450/m` (최대 `+4.5`)<br>달성 `+5.0` | 실물 서보 처짐과 보드 높이 오차(`±4 mm`)를 고려해 목표 높이를 `20~30 mm`에서 실물 달성 가능한 **`10 mm`**로 조정. 상하 진동 시 추가 보상 없음 |
| **운반(Carry)** | `carry`, `stage_bonus` | `120 * (d_prev - d_now)`: 목표 접근 보상은 `held` 및 `h >= 10 mm`일 때만 지급하되, 목표에서 멀어지는 이동(`d_now > d_prev`)은 파지 여부 무관 항상 감점. `d <= 8 mm` & `h >= 10 mm` 시 도착 보너스 | `120/m`<br>도착 `+5.0` | 공중 파지 운반만 보상하고 바닥 끌기를 배제. 놓친 뒤 뒤로 밀어 다시 운반하는 순환 해킹 시 후퇴 감점으로 순손실 발생 |
| **하강(Lower)** | `lower`, `stage_bonus`, `drop` | `lower_value(s') - lower_value(s)` (`-120*d - 120*min(h, 0.08)`). 목표 내부 공중 진입(`carried_in`) 후 `h <= 5 mm` 도달 시 `+4.0`. `h > 5 mm`에서 `0.05 s` 이상 파지 상실 시 낙하 감점 | 하강 `120/m`, `+4.0`<br>낙하 `-min(15, 5+200h)` | 목표 중심까지 중심 유도(`-120*d`)를 지속하여 실물 카메라 오차와 회전 큐브 꼭짓점 여유 확보. `4 cm` 상공 투하 시 `-13.0` 강감점으로 공중 투하 차단 |
| **해제·후퇴·성공** | `release`, `retreat`, `disturbance`, `exit`, `success` | 하강 후 목표 내부 `h <= 5 mm` 지지 상태에서 `4.0 * min(jaw, 1.6)` 잠재값 차분 + 완전 해제(`jaw >= 0.5 rad`, 표류 `<= 10 mm`) 시 `+5.0`. 해제 후 손끝 `20 mm` 후퇴까지 `150/m`(최대 `+3.0`). 해제 후 재접촉 `>3 mm` 이동 시 `-5`, 목표 이탈 시 `-10`. `2.0 s` 정지 유지 시 성공 보너스 | 해제 잠재 `+6.4` + `+5.0`<br>후퇴 최대 `+3.0`<br>성공 `50*(0.4+0.6q)` | 해제 직후 그리퍼가 물러나도록 `retreat` 항을 부여해 해제 과정에서 큐브를 건드려 2초 유지가 깨지는 현상 방지. 성공 보너스(`20~50점`)에도 파지 품질 `q`를 연동 |
| **제어·충돌 비용** | `step`, `action`, `jaw_rate`, `pitch_effort`, `blocked_motion`, `gripper_board`, `link_board`, `timeout` | 매 스텝 `-0.025`, 행동 크기 `-0.006*||a[:4]||^2`, 그리퍼 변화율 `-0.03*(Δa[3])^2`, 기울기 `-0.003*a[4]^2`. `1 mm` 이상 명령 대비 실제 FK 달성률 `<20%`가 동일 방향(`30°` 이내) 3회 연속 시 `-0.5/step`. 보드 접촉 시 그리퍼 `-0.5`(단, `lower` 달성 후 면제), 링크 `-1.0`. 30초 초과 `-5.0` | 스텝 `-0.025`<br>막힘 `-0.5/step`<br>링크보드 `-1.0/step` | 작업공간 경계나 바닥에 막힌 방향으로 계속 밀어붙이는 행동을 `MotionHistory`로 억제. `20°~30°` 파지에서는 큐브 착지 시 아래 손가락이 보드에 닿으므로 `lower` 이후 `gripper_board` 감점을 꺼서 재상승 부작용 제거 |

**하이브리드 커리큘럼 및 SAC 학습 구성 (`curriculum.py`, `config.yaml`, `train.py`)**:
- **SAC 하이퍼파라미터**: Stable-Baselines3 기본 `SAC("MlpPolicy")`를 변형 없이 사용하되, 은닉층 `[128, 128]`, 학습률 `3 × 10^{-4}`, 할인율 `γ = 0.99`, 타깃 소프트 업데이트 `τ = 0.005`, 배치 크기 `256`, 엔트로피 계수 자동 조정(`auto_0.1`), 초기 무작위 탐색 `5,000 steps`, 스텝당 `1회` 그래디언트 업데이트, **리플레이 버퍼 크기 `1,000,000`** 을 적용하였다.
- **3-모드 학습 리셋 래퍼 (`SuccessStateReplay`)**: 접힌 자세에서만 시작하면 무작위 탐색으로 좁은 그리퍼 사이에 큐브를 넣고 닫는 사건이 극히 드물어 초기 학습에서 `780,000 steps` 동안 파지 성공이 **0회**에 머무는 병목이 발생했다. 이를 해결하기 위해 학습 시에만 세 가지 리셋 분포를 혼합하였다(공식 평가 및 시드 지정 리셋에서는 100% 일반 접힌 자세 시작):
  1. **개방 준비 자세 시작 (`ready_probability = 0.30`)**: `ready_start()`가 에피소드 시작 전 내장 접근 제어로 그리퍼를 완전히 연 채(`>= 1.40 rad`) 무작위 기울기 `20°~30°`, 고정 핑거 간격 `>= 10 mm`, 보드 비접촉 위치에 손끝을 가져다 놓은 뒤 타이머와 보상 상태를 초기화해 새 에피소드를 시작한다(내장 접근 트랜지션은 리플레이 버퍼에 절대 기록하지 않음). 정책은 첫 스텝부터 닫기·파지 확인·상승을 직접 경험한다.
  2. **자력 도달 중간 단계 복원 (`restore_probability = 0.48`, 나머지 중 샘플링)**: 정책이 스스로 도달한 `phase 2`(리프트 완료·운반 시작), `phase 3`(목표 상공 도착·하강 시작), `phase 4`(보드 착지·해제 시작)의 MuJoCo 적분 상태(`mjSTATE_INTEGRATION`)와 보상 이력을 단계별 최대 `120개` 캐시에 저장하고 복원하여 후반 정밀 하강·해제·후퇴 학습 밀도를 높였다.
  3. **일반 접힌 자세 시작 (`normal`)**: `FOLDED` 자세에서 전 과정을 수행하여 전 구간 연결성을 학습한다.

---

### 2.5 Sim-to-Real 대응: 서보·카메라 도메인 랜덤화 및 실물 미세 보정

시뮬레이션에서 학습한 정책을 실물 재학습 없이 Jetson + SO-101에 직결하기 위해 **① 시뮬레이터를 실물 하드웨어에 맞추는 방향(`realism.py`, `top_camera.py`)** 과 **② 실물 구동기·관측기를 학습 계약에 맞추는 방향(`arm_driver.py`, `real_arm_calibration.yaml`)** 의 양방향 정합을 수행하였다.

1. **실물 주행 로그 피팅 기반 서보 동역학 랜덤화 (`realism.py`, `config.yaml`)**:
   - 기본 MuJoCo 모델(`robot.xml`)의 `sts3215` 액추에이터는 `kp = 998.22 N·m/rad`, 최대 토크 `2.94 N·m`로 사실상 강체 위치 추종을 수행한다. 그러나 실제 실험실 SO-101에서 5회 정책 주행 로그(각 초기 60스텝)의 명령 대 실측 궤적을 `sim_compare.py`로 피팅한 결과, 실물 서보는 **`kp ≈ 11.53 ~ 17.09 N·m/rad`의 연성 스프링-댐퍼 루프**처럼 동작하며 카메라·추론·시리얼 버스를 합쳐 약 **`74 ms`의 명령 반영 지연**과 중력 처짐(sag)이 존재함을 확인하였다.
   - 이를 반영하여 `config.yaml`에 관절별 피팅값(`shoulder_pan kp=12.8`, `shoulder_lift kp=17.09`, `elbow_flex kp=11.53`, `wrist_flex kp=12.21`, `kv=1.0`, 마찰 `0.089~0.398`, 최대 토크 `1.935~2.318 N·m`)을 입력하고, 매 에피소드마다 로그 균등 분포 `scale_range = [0.7, 1.4]` 배율과 명령 지연 `delay_s ∈ [0.05, 0.10] s`, `100 Hz` 드라이버 램프(`ramp_s = 0.05 s`) 및 속도 제한(`[1, 1, 1, 1.5, 2] rad/s`), 실물 그리퍼 최대 개방 한계(`jaw_max_rad = 1.5957 rad`)를 무작위 적용하였다.
2. **비정방 카메라 기하·가림·지연 일치 (`top_camera.py`, `camera.yaml`)**:
   - 실물 CSI 카메라는 `16:9` 비율인 `1920×1080` 영상을 캡처한 뒤 YOLO 입력 규격인 `4:3` 비율 `640×480`으로 스트레칭(`x/3`, `y/2.25`)하므로 픽셀이 정사각형이 아니다. 시뮬레이션도 `camera.yaml` 호모그래피로부터 역추정한 실제 카메라 위치 `(0.2889, 0.0885, 0.9781) m`, `fovy = 32.12°`에서 `640×360`으로 렌더링한 뒤 `640×480`으로 동일하게 스트레칭하여 기준점 재투영 오차를 **`0.5 px` 이내**로 일치시켰다.
   - 또한 MuJoCo 세그멘테이션 마스크로 로봇팔에 가려지지 않고 실제 보이는 큐브 픽셀만 추출해 OBB를 피팅하고, 비가림 면적 대비 가시 비율이 `MIN_VISIBLE_FRACTION = 40%` 미만이면 미검출(`None`)을 반환해 YOLO의 가림 탈락과 큐브 높이에 따른 원근 오차(바닥 `1~2 mm`, 공중 `5~7 mm`), 카메라 프레임 지연(`[0, 100, 200, 200, 300] ms` 샘플링, 200 ms 확률 40%), 가우시안 측정 노이즈(`σ = 0.5 mm`)를 학습 중 그대로 겪게 하였다.
3. **실물 하드웨어 캘리브레이션 및 관측 전용 보정 (`real_arm_calibration.yaml`)**:
   - `joints.yaml`의 기본 `zero_offset_rad`는 `0`으로 두어 중복 보정을 차단하고(`calibrated_limits` 검증), 기체별 실측 엔코더 영점 오프셋 `joint_offset_rad = [0.03005, -0.08240, 0.08902, 0.01489, 0.00586, -0.18005] rad`를 드라이버 초기화 시 단일 적용한다.
   - 실물 작업시 발생하는 미세 기하·처짐 편차를 보완하기 위해 **IK와 안전 가드용 실제 FK는 전혀 변형하지 않고 오직 Actor 신경망 입력 관측값에만** 세 가지 단계별 보정을 주입하였다(`policy_node.py` L686-697):
     - 첫 파지 전 접근 단계: `tip_dx_mm = -5.0 mm` (정책이 손끝 X를 실제보다 5 mm 뒤로 인식하여 큐브 쪽으로 5 mm 더 깊숙이 진입해 확실한 파지 유도) 및 `cube_deadband_mm = 1.0 mm` (YOLO 정지 노이즈 억제).
     - 파지 유지 중: `held_jaw_bias_rad = +0.038 rad` (실물 그리퍼 패드 압축 시 각도가 시뮬레이션보다 약간 더 작게 읽히는 편차를 보정해 정책이 파지 상실로 오판하지 않도록 유지).
     - 첫 파지 확정 이후 종료까지: `goal_dx_mm = -10.0 mm` (목표 중심 `(0.390, 0.000) m`로 팔을 길게 뻗을 때 중력 처짐과 원근 투영으로 인해 목표보다 앞쪽/바깥쪽에 놓이던 현상을 보정하여 정책 목표 X를 `380.0 mm`로 당김; 해제 도중 재파지를 막기 위해 해제 완료 시점까지 동일 오프셋 고정).

---

## 3. 시뮬레이션 실험 결과 및 종료 원인 분석

### 3.1 시뮬레이션 평가 체계 및 로그 기록 구조

시뮬레이션 성능 검증은 `week12_sac/evaluate.py`에 의해 두 가지 모드로 수행된다.
1. **시나리오 층화 평가 (`evaluate_model`)**: `config.yaml`의 `evaluation.seed = 12000`을 기준으로 시작 Y 좌표와 목표 Y 좌표(`0.000 m`)의 편차 `Δy = -cube_y`에 따라 **`straight` (`|Δy| <= 25 mm`, 34회)**, **`diagonal_left` (`Δy > 25 mm`, 즉 우측 `Y < -25 mm`에서 좌상향 운반, 33회)**, **`diagonal_right` (`Δy < -25 mm`, 즉 좌측 `Y > +25 mm`에서 우상향 운반, 33회)** 의 총 **100회** 결정론적(`deterministic=True`) 에피소드를 평가하여 방향별 편향을 검증한다.
2. **과제 공식 10회 시험 (`evaluate_official`, `--official --video`)**: 과제 안내서 1.4절 규정에 따라 **Seed `0`~`9` 고정 10회**를 시나리오 필터링이나 커리큘럼 중간 리셋 없이 순수 `FOLDED` 자세에서 30초(300스텝) 한도로 연속 시험한다.
   - **제출 영상 포맷**: 회차 내부 무편집·원배속(`10 fps`, `DT = 0.1 s`와 1:1 실시간 대응)으로 좌측에 `top_view` 검출·영역 오버레이 화면(`640×480`), 우측에 대각선 3D `evaluation` 카메라 화면(`640×480`)을 병합한 `1280×480` 단일 `simulation.mp4`를 생성한다. 상단에 `Trial k/10 | Seed s | t=...s`와 종료 판정을 실시간 표시하며, 영상 마지막 5초(50프레임)에 10회 각각의 성공 여부·경과 시간·종료 원인과 전체 성공률 요약 프레임을 자동 삽입한다.
   - **기록 컬럼 포맷 (`Env.result` → `evaluation_episodes.csv`)**: `seed`, `start_x`, `start_y`, `start_yaw`, `success`, `reason`, `seconds`, `grasp`, `lifted`, `carried`, `height_mm`, `final_x`, `final_y`, `inside`, `supported`, `released`, `hold_s`, `grasp_quality`, `stages`, `return`, `steps` 총 21개 지표를 회차별로 기록한다.

### 3.2 단계별 종료 원인(`timeout_<phase>`) 분류 및 보조 정량 검증

`reward.py`의 `phase_of(e)`와 `transition_reward()`는 에피소드가 `15,000` 물리 서브스텝(`30.0 s`) 내에 성공하지 못할 경우 마지막 물리 상태의 작업 단계에 따라 종료 원인을 6가지로 세분화하여 기록한다. 이를 통해 단순 성공/실패 이분법을 넘어 어느 물리 전이에서 병목이 발생했는지 정밀 진단할 수 있다.

| 종료 코드 (`reason`) | 최종 단계 (`phase`) | 물리적 판정 상태 (`reward.py`) | 주요 발생 메커니즘 및 원인 분석 |
| :--- | :---: | :--- | :--- |
| `success` | `6 (done)` | `released == True` 후 목표 내부 바닥 지지·비접촉·정지 `2.0 s` 도달 | 전 단계 정상 완수 (30초 이내 2초 안정 유지까지 완료하여 조기 종료) |
| `timeout_approach` | `0 (approach)` | `held == False` 및 `released == False` 상태에서 30초 경과 | 초기 파지 실패 후 재시도 지연, 대각선 회전 큐브 모서리 슬립으로 인한 반복 파지 탈락, 또는 하강 중 공중 낙하(`lost_time >= 0.05 s`)로 `held`가 풀려 접근 단계로 복귀한 뒤 시간 부족 |
| `timeout_lift` | `1 (lift)` | `held == True`이나 `lift` 마일스톤(`h >= 10 mm`) 미달성 | 큐브의 윗부분만 얕게 잡혀 리프트 중 미끄러지거나 연성 서보 스케일이 하한(`0.7×`)에 걸려 `10 mm` 상승 지연 |
| `timeout_carry` | `2 (carry)` | `lift` 달성 후 목표 상공 도착(`d <= 8 mm`, `h >= 10 mm`) 미달성 | 최대 신장 영역(`X = 0.390 m`) 부근에서 관절 한계/속도 제한 또는 높은 카메라 지연(`300 ms`)으로 목표 중심 수렴 지연 |
| `timeout_lower` | `3 (lower)` | `arrive` 달성 후 목표 내부 안착(`h <= 5 mm`, `inside`, `carried_in`) 미달성 | 목표 상공에는 도달했으나 큐브가 `45°` 근처로 회전되어 8개 꼭짓점 중 일부가 `50×50 mm` 경계를 살짝 벗어나(`inside == False`) 안착 판정이 보류됨 |
| `timeout_release` | `4 (release)` | `lower` 달성 후 완전 해제(`jaw >= 0.50 rad`, 비접촉, 표류 `<= 10 mm`) 미달성 | 보드에 내려놓았으나 그리퍼 개방 지연, 또는 개방 순간 손가락 끝이 큐브를 스쳐 `10 mm` 이상 밀어냄(`RELEASE_DRIFT` 초과) |
| `timeout_retreat` | `5 (retreat)` | `released == True` 도달 후 30초 종료 시점까지 `2.0 s` 정지 미완 | `28.0 s` 이후에 해제가 완료되어 물리 시간 상한 `30.0 s`까지 잔여 시간이 `2.0 s`에 못 미친 경우, 또는 후퇴 중 미세 재접촉으로 `stable_time`이 리셋된 경우 |

---

## 4. 비교실험: 기본 방법 vs 개선 방법

과제 평가 기준(2.3절 비교실험)에 따라 동일한 환경·시드 조건에서 **기본 방법(Baseline)** 과 **개선 방법(Proposed V5)** 을 대조하고 최종 채택 근거를 정리하였다.

### 4.1 파지 기울기 제어 및 보상 비교 (상단 수직 접근 vs 20°~30° 저각도 파지)

- **비교 조건**: `TermProject_12_SAC/practice.md` 7.2절에 기록된 동일 시뮬레이션 조건(`realism: enabled: true`, Seed `2~4`, 에피소드 상한 `300 steps`)에서 파지 기울기 및 접근 방식에 따른 에피소드 누적 보상과 상단 카메라 가시성을 비교하였다.
- **기본 방법**: 그리퍼 기울기 제어 없이 위에서 수직에 가깝게(`pitch ≈ 70°`) 내려찍어 잡거나, 개방 웨이포인트 없이 닫은 채 접근/대기하는 방식.
- **개선 방법 (V5)**: 5번째 행동 채널 `a[4]`(`±5°/step`)로 기울기를 직접 제어하고, `pitch_potential`(`20°~30°` 최고점)과 파지 품질 계수 `q = q_open × q_pitch × q_vis`, `10 mm` 고정 핑거 개방 접근(`ready_at_gap`)을 결합한 방식.

| 비교 프로파일 (동일 조건: `realism=True`, Seed 2~4, 300 steps) | 상단 카메라 큐브 가시율 (`visible_fraction`) | 에피소드 총보상 범위 (저장소 문서 기록치) | 성공 및 제어 특성 분석 |
| :--- | :---: | :---: | :--- |
| **수직 하향 파지 (`pitch ≈ 70°`, 기본 상단 접근)** | `< 40%` 빈번 (손목·그리퍼 가림으로 미검출 발생) | **`-129 ~ +50`** | 파지 직전 카메라 검출 상실(`detected=0`)로 미세 위치 오차 보정 불가, 파지 품질 `q_pitch=0.1`·`q_vis=0.1` 페널티 및 헛스윙 다발 |
| **중간 경사 파지 (`pitch ≈ 40°`)** | `~ 95%` (부분 노출 유지) | **`+74 ~ +78`** | 작업 성공은 가능하나 `30°` 초과 구간에서 `pitch_quality` 감쇠로 최적 자세 대비 보상 감소 |
| **접근 중 여닫기 5회 반복 후 `25°` 파지** | `>= 95%` | **`+81 ~ +99`** | 조기 닫힘·재개방 감점(`FAR_CLOSE_COST = -0.5`, `FAR_REOPEN_COST = -0.5`)에 의해 동일 시드 정석 동작 대비 약 **7점 감점** (개폐 순환 억제 확인) |
| **닫힌 그리퍼로 접근 / 근처에서 열린 채 대기** | `>= 95%` | **`-125 ~ -139` / `-5 ~ -119`** | 큐브 밀침 감점(`-60/m`) 및 시간·개방 부족 잠재값 손실로 로컬 미니멈 회피 확인 |
| **개선 방법: `25°` 저각도 개방 접근 파지 (최종 채택)** | **`>= 95%` (전 구간 상시 관측)** | **`+89 ~ +99`** | 바닥 간섭(`0°~10°`에서 발생) 없이 모든 배치 위치(`X ∈ [0.27, 0.33] m`)에서 도달 가능하며 카메라 시야와 최고 보상을 동시에 달성 |

### 4.2 탐색 커리큘럼 및 리플레이 버퍼 크기 비교 (정책 붕괴 방지 검증)

강화학습 훈련 과정에서 확인된 두 가지 결정적 학습 실패 현상(초기 파지 탐색 실패, 중반 이후 치명적 망각)에 대한 기본 설정 대 개선 설정 비교 결과는 다음과 같다(`config.yaml` L29-31, `TermProject_12_SAC/practice.md` 6절 근거).

| 비교 항목 | 기본 방법 (Baseline) | 개선 방법 (Proposed V5) | 동일 환경 학습 결과 비교 및 최종 선택 근거 |
| :--- | :--- | :--- | :--- |
| **초기 상태 분포 (Curriculum)** | `FOLDED` 접힌 자세 단독 리셋 (`ready_probability = 0.0`) | **`ready_probability = 0.30`** (`20°~30°` 개방 정렬 시작) + **`restore_probability = 0.48`** (자력 도달 단계 2·3·4 복원) | 기본 방법은 그리퍼를 연 채 큐브 근처에서 머무는 로컬 미니멈에 빠져 **`780,000 steps` 동안 파지 성공 0회**에 정체됨. 개선 방법은 첫 스텝부터 닫기·조임 부하 확정을 경험시켜 **`1,710,000 steps` 최종 정책 수렴** 달성 (공식 평가 시에는 래퍼를 제거하여 공정성 보장). |
| **리플레이 버퍼 용량 (`buffer_size`)** | 소형 버퍼 `100,000` 트랜지션 | **대형 버퍼 `1,000,000` 트랜지션** + `--resume` 시 **`20,000 steps` 무작위 웜업** | `buffer_size = 100,000`에서는 정책이 숙달된 후 최근 성공 에피소드만 버퍼를 덮어써 Critic이 초기 바닥 접촉·낙하 실패의 음(-)의 가치를 망각함. 그 결과 약 **`420,000 steps` 이후 검증 성공률이 `0.98 → 0.0`으로 완전 붕괴**함. 버퍼를 10배(`1,000,000`)로 확장해 초기 실패 경험을 보존함으로써 후반 붕괴를 해결함. |

### 4.3 이상적 시뮬레이터 vs 실물 서보 피팅(`realism`) 및 보간 프로파일 비교

| 비교 축 | 기본 방법 (초기 구현) | 개선 방법 (최종 배포 V5) | 비교 결과 및 최종 선택 근거 |
| :--- | :--- | :--- | :--- |
| **서보·센서 시뮬레이션 (`config.yaml` `realism`)** | `realism.enabled: false` (`kp=998.22`, 지연 `0 ms`, 그리퍼 무제한 개방) | **`realism.enabled: true`** (`kp=11.5~17.1 × [0.7, 1.4]`, 명령 지연 `50~100 ms`, 카메라 지연 `0~300 ms`, 노이즈 `0.5 mm`, `jaw_max=1.5957 rad`) | 이상적 시뮬레이터에서 학습한 정책은 실물 서보의 중력 처짐과 `~74 ms` 지연 앞에서 목표 높이에 못 미치거나 오버슈트 진동을 일으킴. 실물 로그 피팅 모델을 학습에 포함하고 리프트 기준을 `20~30 mm → 10 mm`로 현실화하여 실물 이식성 확보. |
| **실물 5축 궤적 보간 (`arm_driver.py` `V5_ARM_RAMP`)** | `classic` (`50 ms` 선형 램프 후 `50 ms` 정지 대기) 및 `smooth` (`80 ms` 사다리꼴 속도, `10/60/10 ms`) | **`soft` (`arm_ramp_ms: 95`, 대칭 S-커브 가감속 `25/45/25 ms`, 저크 엣지 `5 ms`)** | `classic 50 ms`는 매 `100 ms` 정책 스텝마다 가속·정지를 반복해 서보 기어 백래시 충격과 진동을 유발함. `soft 95 ms`는 `80 ms` 모드와 동일한 유효 최고 속도(등가 전속 구간 `70 ms`)를 유지하면서도 **속도와 가속도를 모두 연속화**하여 실물 주행 시 기계적 떨림을 최소화함. |

### 4.4 상단 비전 YOLO11n-OBB 파인튜닝 비교 (`cube_obb` vs `cube_obb2`)

저장소 내 `TermProject_12_YOLO/training_results/`에 보존된 두 차례의 실제 Jetson GPU 파인튜닝 실험(`yolo11n-obb.pt` 사전학습 가중치, `imgsz=640`, `batch=4`, `patience=20`, `seed=7`, `degrees=3.0`, `mosaic=0.25` 동일 하이퍼파라미터) 결과를 비교하여 최종 비전 모델을 선정하였다.

| 실험명 (로그 출처) | 학습 에폭 (조기종료) | 최고 성능 에폭 | Precision (B) | Recall (B) | mAP50 (B) | mAP50-95 (B) | Val Box / Cls Loss | 분석 및 선택 근거 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **1차 `cube_obb`**<br>(`cube_obb/results.csv`) | 48 epochs<br>(`487.9 s`) | Epoch 28 | `0.9947` | `0.9694` | `0.9923` | `0.6951` | `1.1898` / `0.8448` | 검출률은 높으나 회전 박스 정밀도를 나타내는 `mAP50-95`가 `0.695`에 머물러 호모그래피 역투영 시 수 mm의 중심 편차 발생 가능 |
| **2차 `cube_obb2` (최종)**<br>(`cube_obb2/results.csv`) | 34 epochs<br>(`545.7 s`) | **Epoch 14** | **`1.0000`** | **`1.0000`** | **`0.9950`** | **`0.7555`** | **`1.0770` / `0.7161`** | 전체 투영 범위 OBB 라벨 정제(`full_projected_cube_obb_v1`) 후 재학습하여 검증셋 **Precision·Recall 100%**, **`mAP50-95 +6.04%p` 향상** (`0.6951 → 0.7555`). 최고 체크포인트를 `vision_obb_best.pt`로 최종 채택 |

---

## 5. 문제 해결 및 심층 분석 (Troubleshooting)

### 5.1 [핵심 사례] 손목 하향 꺾임에 의한 상단 카메라 큐브 가림(Self-Occlusion) 해결

#### (1) 문제 현상 및 실패 메커니즘
프로젝트 초기 학습 및 Jetson 실물 적용 단계에서는 로봇팔이 큐브를 집기 위해 접근할 때 **팔꿈치를 완만하게 편 채 손목(`wrist_flex`)을 아래쪽으로 깊게 꺾어 큐브 바로 위에서 수직 하향으로 덮치는 자세(`pitch ≈ 60°~80°`)** 로 수렴하는 현상이 빈번하게 발생하였다.
- 상단 고정 카메라(`top_view`, 작업판 위 `0.983 m`, 위치 `(0.289, 0.089) m`)는 작업판을 거의 수직으로 내려다보므로, 손목이 아래로 꺾여 그리퍼 서보 하우징(`wrist_roll_pitch_so101_v2` 및 `STS3215` 모터 본체)이 큐브 상공에 진입하는 순간 **로봇 팔 자체가 큐브를 가리는 자기 가림(Self-Occlusion)** 이 발생하였다.
- 이로 인해 파지 직전 가장 정밀한 위치 정렬이 필요한 `10~35 mm` 근접 구간에서 YOLO OBB 검출이 탈락(`detected = 0`)하거나 부분 가림된 조각만 박스로 잡혀 역투영 좌표가 수 cm씩 튀었고, 결과적으로 그리퍼가 허공을 집거나 손가락 외측으로 큐브를 쳐서 밀어내는 실패가 반복되었다.

#### (2) 기구학적 원인 분석 (`chain_data.py` & `control.py`)
`chain_data.py`의 SO-101 정밀 기구학 체인에서 그리퍼 툴 축의 하향 기울기 각도 `pitch`(`pitch_from_rotation(R) = arctan2(-R[2,0], hypot(R[0,0], R[1,0]))`, 수평 `0°`, 수직 하향 `+90°`)는 평면 3관절의 합인 **`pitch ≈ shoulder_lift + elbow_flex + wrist_flex`** 로 결정된다.
- 초기 보상 설계가 손끝-큐브 간 유클리드 거리 감소만 보상하고 기울기 자유도를 제어하지 않거나 느슨하게 두었을 때, 접힌 초기 자세(`FOLDED`: `shoulder_lift = -85.9°`, `elbow_flex = +84.7°`, `wrist_flex = +51.5°` → 초기 `pitch = +50.4°`)에서 전방 낮은 곳의 큐브로 내려가는 가장 손쉬운 국소 경로는 어깨를 앞으로 숙이면서(`shoulder_lift > 0`) `wrist_flex`를 양(+)의 방향(하향, `+50°~+65°`)으로 유지해 위에서 찍어 누르는 자세(`pitch ≈ 70°~80°`)였다.
- 반대로 가림을 피하겠다고 완전 수평(`pitch = 0°~10°`) 자세를 요구하면, 하단 고정 핑거(`fixed_jaw`)가 큐브보다 먼저 작업판 바닥을 파고들고 근거리(`X = 0.270 m`)에서는 `wrist_flex`가 음(-)의 관절 한계(`-1.658 rad ≈ -95.0°`)에 걸려 물리적으로 도달 불가능함이 `--pitch-probe` 및 기구학 분석으로 확인되었다.
- 시뮬레이션 세그멘테이션 가시율 측정 결과, `pitch ∈ [15°, 40°]` 구간에서는 큐브 윗면의 **95% 이상이 상단 카메라에 노출**되는 반면 `60°`를 넘으면 급격히 가려졌다. 따라서 모든 시작 배치(`X ∈ [0.270, 0.330] m`)에서 바닥 충돌과 관절 한계 없이 달성 가능한 최적 해는 **어깨(`25°~50°`)와 팔꿈치(`elbow_flex = 45°~70°`)를 더 깊게 꺾어 아래팔을 세우고, 손목(`wrist_flex = -50° ~ -85°`, 음수 방향)을 아래팔 대비 위쪽(수평 방향)으로 들어 올려 그리퍼 기울기를 `20°~30°`(`TARGET_PITCH = 25°`)로 유지하는 전방 저각도 파지 자세**임을 규명하였다.

#### (3) 다계층 해결 과정 (자세·제어·보상·커리큘럼 통합 재설계)
1. **제어 타겟 및 행동 공간 개편 (`task_contract.py`, `control.py`, `observation.py`)**:
   - 인위적인 고정 `20°` 스냅을 제거하고 5번째 정책 행동 `a[4]`(`PITCH_STEP = ±5°/step`, `PITCH_MIN = -60°`, `PITCH_MAX = +75°`)를 추가하여 정책이 상황에 맞게 손목 각도를 능동 조율하도록 변경하였다.
   - `motor_target()`의 `bounded_dls` 야코비안에 1차 피치 야코비안 행(`0.075 * jpitch`)을 결합하고, `obs[16:19]`에 정규화 기울기·직전 기울기 명령·실측 기울기 변화량을 추가하여 관절 한계 근처에서의 응답성을 정책이 직접 관측하게 하였다.
2. **보상 함수 정밀 조율 (`reward.py`)**:
   - **기울기 잠재함수 (`pitch_potential`, L199-205)**: 파지 목표점 거리 `35 mm → 10 mm`(`NEAR_PITCH`) 진입 시 `TARGET_PITCH = 25°` 기준 `±5°` 대역(`20°~30°`)에서 최고 잠재값 `+2.0`(`PITCH_WEIGHT`)을 부여하고 대역 이탈 시 선형 감쇠시켰다.
   - **가시성·기울기 연동 파지 품질 계수 (`pitch_quality`, `visibility_quality`, L148-154, L394-397, L452)**: 최초 파지 확정 순간의 기울기 품질(`<=30°`에서 `1.0`, `60°`에서 `0.1`)과 MuJoCo 상단 카메라 실측 비가림 비율(`visible_fraction >= 0.90`에서 `1.0`, `0.50`에서 `0.1`)을 곱한 품질 계수 `q`를 산출하여 **파지 보너스(`8.0 * q`)와 최종 성공 보너스(`50.0 * (0.4 + 0.6 * q)`)를 차등 지급**하였다. 즉 카메라를 가리는 `70°` 자세로 우연히 성공하더라도 정석 `25°` 파지보다 보상이 대폭 깎이도록 설계하였다.
   - **부작용 제거 (근접 감점 삭제 및 착지 시 하단 핑거 접촉 면제)**: 초기 시도에서 큐브 근처 가림/기울기 불량에 매 스텝 음(-)의 페널티를 주었을 때는 정책이 감점을 피하려고 아예 큐브 접근을 포기하는 회피 현상이 나타났다. 이에 스텝당 근접 감점을 완전히 제거하고 양(+)의 잠재함수 차분과 품질 계수 `q`로만 유도하였다. 또한 `20°~30°` 파지에서는 큐브를 목표 판에 내려놓을 때 아래쪽 손가락이 보드에 살짝 닿는 기하학적 특성을 반영해 `lower` 마일스톤 달성 후에는 `t['gripper_board'] = 0.0`(L442-445)으로 감점을 면제하여 착지 직후 큐브를 다시 들어 올리는 부작용을 해결하였다.
3. **커리큘럼 초기 자세 정렬 (`curriculum.py`)**:
   - `ready_start()`가 샘플링하는 개방 준비 자세의 목표 기울기를 `READY_PITCH_DEG = (20.0°, 30.0°)`로 지정하여(L104, L113), 팔꿈치를 꺾고 손목을 위로 들어 올린 저각도 파지 자세에서의 닫기·리프트 성공 데이터가 학습 초기부터 리플레이 버퍼에 안정적으로 공급되도록 하였다.

#### (4) 재학습 후 개선 결과
재학습한 V5 정책(`1,710,000 steps`, `policy_best.npz`)은 전 작업 영역에서 팔꿈치를 깊게 굽히고 손목을 위로 편 `20°~30°` 저각도 자세로 일관되게 접근하며, 파지 순간까지 상단 카메라 가시율 `95%` 이상을 유지하여 YOLO 검출 끊김에 의한 접근 실패를 해결하였다(운반 중 일시적 가림이 발생하더라도 `GraspXY` 엔코더 변위 추적이 끊김 없이 좌표를 보완).

---

### 5.2 추가 트러블슈팅 사례 종합 (채터링, 그리퍼 플래핑, 오프셋, Z축 제한, 통신 지연)

1. **기준 자세(`reference`) 이진 스위칭에 의한 로봇팔 진동·채터링 해결 (`policy_node.py` L54-65, L700-711)**:
   - *원인*: 연성 서보(`kp ≈ 11~17`)는 중력 때문에 명령 각도보다 처지므로, 매 스텝 측정 각도 `q`에서 다음 스텝을 계획하면 처짐 오차가 누적되어 팔이 움직이지 못한다. 반대로 직전 명령 `command`에서만 계획하면 접촉 시 와인드업(wind-up)이 발생한다. 초기에는 오차 임계값 기준으로 `command`와 `q` 사이를 이진 전환(switch)했는데, 실물 주행 로그 분석 결과 **`299 steps` 중 `87회` 전환이 발생했고 전환 시점의 `75%`(4회 중 3회)에서 관절 목표 방향이 역전**되어 팔이 심하게 떨며 큐브를 쳤다. 또한 관절별로 개별 클리핑할 경우 지연 관절과 선행 관절이 섞여 그리퍼 `pitch`가 학습 범위를 이탈했다.
   - *해결*: 측정 자세 `q[:5]`에서 직전 명령 `command[:5]`로 향하는 **5차원 직선 위에서 전 관절을 동일 비율 `min(1.0, 0.10 / max_lag)`로 연속 클리핑**(`REFERENCE_LAG = 0.10 rad`)하고, `arm_driver`에 `95 ms` S-커브 보간(`soft_fraction`)을 결합하여 목표 역전 채터링을 완전히 제거하고 목표 지점(`X = 0.39 m`)에서의 팔 처짐 지지력을 동시에 확보하였다.
2. **실물 그리퍼 플래핑(Jaw Flapping) 및 파지 예압 손실 해결 (`gripper_model.py`, `arm_driver.py` L291-296)**:
   - *원인*: 학습 환경의 그리퍼는 토크 제한(`-0.6 ~ +0.8 N·m`)과 감쇠(`0.6`) 때문에 `0.1 s` 동안 최대 `0.048~0.065 rad`만 천천히 움직여 정책의 급격한 명령 진동을 저역통과 필터처럼 부드럽게 깎아준다. 반면 실물 `STS3215` 서보는 명령을 즉각 추종하므로 동일한 정책 출력을 직결하자 접근·운반 중 그리퍼가 파닥거리는(flapping) 현상이 발생했다.
   - *해결*: 시뮬레이터 그리퍼의 관성(`0.035`), 마찰(`0.052`), 감쇠(`0.6`), 토크 한계를 10서브스텝 암시적 적분으로 모사하는 `SimGripper`를 `arm_driver`의 `100 Hz` 루프에 삽입해 학습 때와 동일한 궤적으로 성형하고, 닫힘 중 큐브에 막혀 모델 위치가 실측보다 `BLOCK_GAP = 0.08 rad` 이상 앞서면 즉시 원래의 완전 닫힘 목표(`goal`)를 직송해 강한 파지 토크가 걸리도록 구현하였다.
3. **좌표계·원근 투영 오프셋 및 YOLO 미세 노이즈 해결 (`real_arm_calibration.yaml`, `policy_node.py` L150-171, L686-697)**:
   - *원인*: 보드 평면(`Z = SURFACE`) 기준 호모그래피는 큐브 윗면(`+25 mm`)의 방사형 원근 밀림과 팔 최대 신장 시의 기구적 처짐을 완벽히 상쇄하지 못해 파지점이 수 mm 얕아지고 목표 안착점이 `+X` 방향으로 밀리는 경향이 있었으며, 정지 큐브에서도 YOLO 꼭짓점이 `~1 mm` 내외로 흔들렸다.
   - *해결*: 6축 실측 영점(`joint_offset_rad`) 보정 위에 파지 전 `CubeXYDeadband(1.0 mm)` 필터를 적용하고, 안전 가드용 실제 FK는 보존한 채 정책 입력 관측에만 접근 시 `tip_dx_mm = -5.0 mm`, 파지 중 `held_jaw_bias_rad = +0.038 rad`, 파지 후 `goal_dx_mm = -10.0 mm`를 분리 주입하여 파지 깊이와 목표 중심 안착률을 개선하였다. 또한 `tools/cube_pose.py`와 `tools/sim_twin.py`로 실물 초기 큐브 위치를 MuJoCo 디지털 트윈에 동일 배치해 괴리 발생 스텝(`APART_M = 10 mm`)을 정량 추적하였다.
4. **Z축 보드 충돌 제한, 리프트 목표 현실화 및 실물 Pitch 이탈 동결 해결 (`control.py` L46-105, L132-207, `guards.py`)**:
   - *원인*: ① 초기 `20~30 mm` 리프트 기준은 실물 서보 처짐과 보드 높이 편차 때문에 도달하지 못해 운반 보상이 활성화되지 않는 문제가 있었고, ② 실물에서 외력이나 처짐으로 측정 `pitch`가 `[-60°, 75°]` 밖으로 살짝 벗어났을 때 기존 `guarded_target`이 모든 후보 스텝을 기각(`scale=0`)하여 에피소드 끝까지 로봇팔이 얼어붙는(freeze) 치명적 버그가 확인되었다.
   - *해결*: ① 리프트 인정 높이를 실물이 여유 있게 달성하는 `LIFT_HEIGHT = 10 mm`(안착 `<= 5 mm`)로 재설계하고, ② 6개 이동 바디의 STL 충돌 메시 컨벡스 헐(`HULLS`) 최저점을 경로 분할점마다 검사하는 2중 Z축 방어선(`path_safe` 여유 `+0.5 mm`, 하드웨어 `backstop_safe` 한계 `-1.0 mm` 및 비악화 탈출 허용)을 구축하였으며, ③ 측정 `pitch`가 범위 밖일 때 손끝 위치를 유지한 채 범위 안쪽으로 1스텝 회전 복귀시키는 `pitch_goal()` 및 `PITCH_RECOVERY_SCALE = 0.01` 분기(`control.py` L196-206)를 추가해 동결 현상을 해결하였다.
5. **Feetech 시리얼 버스 100 Hz 통신 병목 및 서보 가속도 제한 해결 (`hardware_interface.py` L92-95, L153-163, `arm_driver.py` L38-40)**:
   - *원인*: 외부 SDK(`vassar_feetech_servo_sdk`)의 `write_position()`이 매 쓰기마다 6개 서보의 모드와 토크 플래그를 개별 조회(**쓰기 1회당 12회의 추가 UART 왕복 패킷**)하여 `100 Hz` 제어 주기를 지연시켰고, 고정 가속도 레지스터 값 `50`(`~7.7 rad/s^2`) 때문에 `0.1 s` 정책 스텝 동안 계획된 변위의 일부만 이동하였다.
   - *해결*: 토크 활성화 직후 첫 쓰기에서만 SDK 검증을 수행하고 이후에는 `_prepared = True` 상태에서 `groupSyncWrite` 단일 브로드캐스트 패킷만 전송하도록 최적화하였으며, 서보 가속도 레지스터를 `DEFAULT_ACCELERATION = 254`(STS3215 최대 응답)로 상향하고 부드러운 가감속은 상위 `arm_driver`의 `95 ms` S-커브가 직접 담당하도록 역할을 분리하였다.

### 5.3 트러블슈팅 전후 비교 요약표

| 이슈 항목 | 근본 원인 | 수정 파일 및 핵심 파라미터 / 함수 | 수정 전 (Before) | 수정 후 (After) |
| :--- | :--- | :--- | :--- | :--- |
| **손목 하향 꺾임 큐브 가림** | 최단 거리 하강 시 `wrist_flex > 0` 수직 접근(`pitch 60°~80°`)으로 손목이 상단 카메라 시야 차단 | `control.py` (`a[4]`, `PITCH_STEP=5°`)<br>`reward.py` (`TARGET_PITCH=25°`, `q` 가중)<br>`curriculum.py` (`READY_PITCH_DEG=(20,30)`) | 가시율 `< 40%`로 파지 직전 YOLO 미검출 다발, `70°` 파지 총보상 `-129 ~ +50` | 팔꿈치 굽힘 + 손목 상향(`20°~30°`) 저각도 접근, 가시율 `>= 95%`, 총보상 `+89 ~ +99` |
| **기준 자세 전환 팔 채터링** | 명령/측정 자세 이진 스위칭 및 관절별 독립 클리핑으로 목표 역전·기울기 왜곡 | `policy_node.py` (`REFERENCE_LAG=0.10` 직선 동시 보간)<br>`arm_driver.py` (`arm_ramp_ms=95` S-커브) | `299 steps` 중 `87회` 전환, 전환 시 `75%` 관절 목표 역전으로 심한 진동 및 큐브 밀침 | 연속 비율 보간 + 가속도 연속 S-커브로 목표 역전 `0회`, 원거리(`0.39 m`) 처짐 지지 유지 |
| **그리퍼 플래핑 및 파지 슬립** | 느린 시뮬 그리퍼에 맞춰 학습된 큰 명령 진폭을 고속 실물 서보에 직결 | `gripper_model.py` (`SimGripper`, `BLOCK_GAP=0.08`)<br>`arm_driver.py` (`_rate_limited`) | 접근·운반 중 실물 그리퍼가 요동치며 파지 불안정 유발 | 학습 그리퍼 슬루율(`0.91~1.25 rad/s`) 재현 + 큐브 접촉 시 완전 닫힘 예압 자동 인가 |
| **실물 좌표·처짐 오프셋** | 평면 호모그래피 원근 오차, YOLO 미세 노이즈, 최대 신장 시 중력 처짐 | `real_arm_calibration.yaml` (`tip_dx=-5mm`, `goal_dx=-10mm`, `held_jaw_bias=0.038`, `deadband=1mm`) | 파지 위치가 얕거나 목표 사각형 뒤쪽 경계를 넘어 안착 실패 | 안전 FK 왜곡 없이 관측만 정밀 보정하여 파지 성공률 및 목표 `50×50 mm` 중앙 안착률 향상 |
| **Z축 충돌·리프트 미달·Pitch 동결** | `20~30 mm` 과대 리프트 기준, 실물 `pitch` 한계 이탈 시 IK 전 스텝 기각 | `reward.py` (`LIFT_HEIGHT=10mm`)<br>`control.py` (`clearance`, `PITCH_RECOVERY_SCALE`)<br>`guards.py` (`backstop_safe`) | 실물 리프트 높이 미달로 운반 미진행, `pitch` 이탈 시 팔 영구 정지 | `10 mm` 안정 리프트, 이중 메시 바닥 방어(`+0.5 mm` / `-1 mm`), 범위 이탈 시 자동 회전 복귀 |
| **100Hz 버스 지연 & 저가속** | 매 쓰기 시 12회 상태 읽기 왕복 패킷 + 낮은 가속도 레지스터(`50`) | `hardware_interface.py` (`groupSyncWrite`)<br>`arm_driver.py` (`DEFAULT_ACCELERATION=254`) | 시리얼 버스 병목 지연 및 `0.1 s` 내 계획 변위 미달 | 단일 SyncWrite 패킷으로 `100 Hz` 주기 엄수 및 스텝 추종성 확보 |
| **학습 후반 정책 붕괴** | 소형 버퍼(`100k`)가 성공 경험만 남겨 바닥 충돌 실패 가치를 망각 | `config.yaml` (`buffer_size=1000000`)<br>`train.py` (`resume_warmup_steps=20000`) | `~420k steps` 이후 검증 성공률 `0.98 → 0.0` 급락 | 전 학습 구간 경험 보존으로 `1.71M steps`까지 안정 수렴 |

### 5.4 남은 한계 및 향후 개선 방향

1. **단일 평면 호모그래피의 원근 투영 한계 (`camera.yaml`)**: 현재 비전 파이프라인은 렌즈 왜곡 보정이나 큐브 높이 보정 없이 작업판 바닥 평면(`Z = SURFACE`) 기준 4점 호모그래피만 사용한다. 큐브를 공중으로 들어 올리면 카메라 광선 기하에 의해 실제보다 방사형 바깥쪽으로 `5~7 mm` 밀려 관측되므로, 향후 카메라 내부 파라미터(`K, dist`) 보정과 손끝 FK 높이 `tip_z`를 결합한 동적 평면 역투영으로 확장할 여지가 있다.
2. **큐브 `yaw` 미관측에 따른 `45°` 회전 배치 여유 감소**: `yaw_observation: false` 설계로 회전 모호성을 피했으나, 큐브가 `45°`로 놓여 그대로 목표에 안착할 경우 축 정렬 외접 폭이 `25 mm`에서 `25√2 ≈ 35.36 mm`로 커져 `50×50 mm` 목표 사각형 내 중심 허용 오차가 `±12.5 mm`에서 `±7.3 mm`로 줄어든다. 또한 `wrist_roll`을 수평 유지(`R[2,2] = 0`)에만 사용하므로 비스듬한 큐브 파지 시 핑거 닫힘 과정에서 미세 회전 슬립이 발생할 수 있다.
3. **기체별 수동 오프셋 의존성**: `real_arm_calibration.yaml`의 `joint_offset_rad`, `tip_dx_mm(-5.0)`, `goal_dx_mm(-10.0)`는 본 조의 실습 장비에서 실측·튜닝한 값이므로 다른 SO-101 기체에 배포할 때는 재보정이 필요하다(`runtime_profiles.py`의 9점 그리드 보정 `cube_grid9.json` 및 부하 프로파일 `grip_load.json` 자동 피팅 절차를 활용하면 수동 오프셋 의존도를 줄일 수 있다).
4. **할인율(`γ = 0.99`) 하에서의 차분 보상 비대칭성**: `lecture.md` 5절에 분석된 바와 같이 잠재함수 차분 `Φ(s') - Φ(s)`는 비할인 합은 정확히 상쇄되나 `γ = 0.99`에서는 앞선 양(+)의 보상이 뒤따르는 감점보다 미세하게 크게 할인 반영된다(엄밀한 PBRS 형태인 `γ Φ(s') - Φ(s)`로 전환 시 이론적 불변성까지 완전 보장 가능).

---

## 6. 재현성 가이드: 의존성, 설정 경로 및 실행 커맨드

### 6.1 소프트웨어·하드웨어 의존성 명세

| 환경 구분 | 관리 방식 및 가상환경 경로 | 핵심 패키지 및 고정 버전 (저장소 실측 기준) |
| :--- | :--- | :--- |
| **SAC 학습 · MuJoCo 시뮬레이션**<br>(Windows / Linux / macOS / Jetson 공통) | `uv` 패키지 매니저 (`pyproject.toml` + `uv.lock`)<br>저장소 루트 `.venv/` | Python `3.10.x`, PyTorch `2.4.1` (CPU), MuJoCo `3.11.0`, Gymnasium `1.2.1`, Stable-Baselines3 `2.7.1`, NumPy `1.26.4`, SciPy `1.13.1`, OpenCV `4.10.0.84`, PyYAML `6.0.3`, TensorBoard `2.20.0`, cloudpickle `3.1.1` |
| **Jetson 실물 비전 · ROS 2 제어**<br>(NVIDIA Jetson 전용) | `--system-site-packages` venv<br>`TermProject_12_YOLO/.venv/` + `~/ros2_base` | CUDA `12.2`, NVIDIA PyTorch `2.4.0a0+3bcc3cddb5.nv24.07`, CUDA 소스 빌드 `torchvision 0.19.0`, `ultralytics 8.3.253` (`--no-deps`), 시스템 OpenCV `4.10.0` (GStreamer 지원), ROS 2 (`rclpy`, `cv_bridge`, `rmw_fastrtps_cpp`), `vassar-feetech-servo-sdk` |

### 6.2 주요 모델 체크포인트 및 설정 파일 경로

| 역할 | 저장소 상대 경로 | 비고 및 무결성 정보 |
| :--- | :--- | :--- |
| **최종 배포 NumPy 정책** | `TermProject_12_SAC/policies/policy_best.npz`<br>`TermProject_12_SAC/policies/policy_best.json` | `1,710,000 steps`, `actor_sha256: ae66afdd...4efc70`, PyTorch 대비 최대 오차 `8.61e-06` |
| **최종 배포 YOLO OBB 모델** | `TermProject_12_YOLO/source_code/week07_vision_control/models/vision_obb_best.pt` | `cube_obb2` best 모델 (`5.68 MB`), 계약 파일 `vision_obb_best.vision.json` 동반 |
| **RL 학습 및 현실화 설정** | `TermProject_12_SAC/sac_lab/config.yaml` | `buffer_size: 1000000`, `realism` 피팅 서보 파라미터 및 `curriculum` 확률 정의 |
| **서보 버스 및 보드 안전 설정** | `TermProject_12_SAC/source_code/term_robot_control/config/joints.yaml` | `/dev/ttyACM0`, `1 Mbps`, `publish_hz: 50`, `control_hz: 100`, `board_surface_z_m: -0.0049` |
| **실물 로봇 영점 및 관측 보정** | `TermProject_12_SAC/source_code/term_robot_control/config/real_arm_calibration.yaml` | 6축 실측 `joint_offset_rad`, `arm_ramp_ms: 95`, `tip_dx_mm: -5.0`, `goal_dx_mm: -10.0` |
| **카메라 호모그래피 및 비전 설정** | `TermProject_12_YOLO/calibration/camera.yaml`<br>`TermProject_12_YOLO/source_code/week07_vision_control/config/vision.yaml` | `board_homography_base_top_v2` (`640×480`), CSI `1920×1080@30fps → 20Hz`, `conf: 0.35`, `iou: 0.45` |

### 6.3 시뮬레이션 및 실물 실행 표준 커맨드 (저장소 루트 기준)

#### (1) 시뮬레이션 환경 설치, 동봉 정책 즉시 재생 및 공식 10회 평가
```bash
# [Linux / macOS / WSL] 1회 환경 설치 및 검증 (Windows PowerShell은 .\scripts\setup_sac.ps1 실행)
bash scripts/setup_sac.sh
uv run python scripts/check_sac_env.py

# 동봉된 최종 정책(policy_best.npz) MuJoCo 3D + Top/Front 카메라 실시간 재생
uv run python -m week12_sac.visualize --npz --seed 12
uv run python -m week12_sac.visualize --npz --seed 0 --count 10

# 환경·기구학 사전 점검 및 SAC 재학습 (150만~171만 스텝) -> 공식 Seed 0~9 평가·영상 녹화 -> NumPy 추출
uv run python -m week12_sac.inspect_environment --pitch-probe
uv run python -X faulthandler -u -m week12_sac.train --run-name topcam20_v5 --steps 1500000 --device cpu --threads 4
uv run python -m week12_sac.evaluate --run topcam20_v5 --model best --official --video
uv run python TermProject_12_SAC/tools/export_actor.py \
  TermProject_12_SAC/sac_lab/outputs/topcam20_v5/policy_best.zip \
  TermProject_12_SAC/policies/policy_best.npz
```

#### (2) Jetson 실물 ROS 2 빌드 및 3-터미널 구동 절차
```bash
# [초기 1회 빌드 - 터미널 C]
source scripts/local_ros.sh
colcon build --symlink-install \
  --base-paths "$SAC_DIR/source_code" "$YOLO_DIR/source_code/week07_vision_control" \
  --packages-select term_robot_control week07_vision_control
source install/setup.bash

# [터미널 A] 상단 CSI 카메라 + YOLO11n-OBB 검출 노드 상시 실행
source scripts/local_ros.sh
ros2 launch week07_vision_control object_detection.launch.py \
  python_executable:="$(command -v python3)" \
  config_path:="$YOLO_DIR/source_code/week07_vision_control/config/vision.yaml" \
  model_path:="$YOLO_MODEL" camera_path:="$CAMERA_CFG"

# [터미널 B] Feetech STS3215 로봇팔 드라이버 상시 실행 (시작 시 토크 자동 OFF)
source scripts/local_ros.sh
python3 -m term_robot_control.arm_driver

# [터미널 C] 서보 토크 ON -> 자동 호밍 및 30초(300스텝) 실물 정책 실행 -> 종료 시 홀드 및 토크 OFF
source scripts/local_ros.sh
ros2 topic pub --once /safety/torque_enable std_msgs/msg/Bool '{data: true}'
python3 -m term_robot_control.policy_node --execute
# 시험 완료 후 로봇팔을 손으로 받친 상태에서 토크 해제:
ros2 topic pub --once /safety/torque_enable std_msgs/msg/Bool '{data: false}'
```

#### (3) 실물–시뮬레이션 디지털 트윈 비교 진단 (선택)
```bash
# 실물 보드 위 큐브의 YOLO 관측 포즈 저장 후 동일 포즈에서 MuJoCo 트윈 실행 및 궤적 대조
source scripts/local_ros.sh && python3 TermProject_12_SAC/tools/cube_pose.py
uv run python TermProject_12_SAC/tools/sim_twin.py --view
uv run python TermProject_12_SAC/tools/sim_twin.py --compare
uv run python TermProject_12_SAC/tools/sim_compare.py TermProject_12_SAC/logs/<trial_csv_파일명>
```

---

## 7. 팀원별 기여 및 협업 내역

과제 안내서 2.4절(개인 평가 20점: 구현·실험 산출물 8점 / 문제 해결·협업 6점 / 시스템 이해·질의응답 6점) 기준에 맞춘 팀원별 역할 및 산출물 요약표이다. 저장소 Git 로그상 커밋 통합 계정은 `seungugi`로 확인되며, 각 팀원의 실명·학번 및 세부 확정 분담 내역은 제출 전 아래 `[확인 필요]` 란을 실제 정보로 기입한다.

| 팀원 (학번 / 성명) | 핵심 담당 역할 | 주요 구현·실험 산출물 (파일·모델·데이터 근거) | 문제 해결 및 팀 협업 기여 |
| :--- | :--- | :--- | :--- |
| **`202155582 이승욱`**<br>(저장소 계정: `seungugi` `[확인 필요]`) | 할당 역할 | - | - |
| **`202455302 김가연`** | - | - | - |
| **`202055648 이상훈`**<br>** | - | - | - |

---

## 8. 부록: PDF 변환 및 최종 제출물 점검 체크리스트

본 Markdown 문서를 최종 제출용 PDF로 변환(`pandoc`, VS Code Markdown PDF, Typora, 브라우저 인쇄 등)하고 제출물을 패키징할 때 아래 항목을 순서대로 점검한다.

- [ ] **표(Table) 폭 및 줄바꿈 깨짐 방지**: A4 세로(Portrait) 용지 여백 `15~20 mm` 기준 다열 표(특히 2.2절, 2.4절, 3.2절, 5.3절)의 우측 열이 잘리지 않는지 확인하였는가? (`pandoc` 사용 시 `--pdf-engine=xelatex -V geometry:margin=18mm -V mainfont="Noto Sans CJK KR" -V monofont="D2Coding"` 또는 HTML/Chrome 인쇄 시 `@page { size: A4; margin: 16mm; } table { table-layout: auto; word-break: keep-all; font-size: 9pt; }` 적용 권장)
- [ ] **Mermaid 다이어그램 및 수식 렌더링**: 1.3절 아키텍처(`flowchart LR`)와 2.1절 제어 시퀀스(`sequenceDiagram`), 2.3절 행렬 수식(`$$...$$`)이 코드 원문이 아닌 그래픽/수식으로 정상 렌더링되었는가? (`pandoc` 단독 변환 시 `mermaid-filter`를 쓰거나 VS Code `Markdown Preview Enhanced` / Typora의 PDF 내보내기 사용 권장)
- [ ] **페이지 넘김(Page Break) 가독성**: 주요 장 제목(`## 1.` ~ `## 7.`)이 페이지 최하단에 홀로 남거나(orphan heading), 핵심 요약표가 불필요하게 두 페이지로 쪼개지지 않았는가?
- [ ] **최종 제출물 3종 대조 (안내서 3절 기준)**:
  1. **소스코드 압축파일**: 소스코드, 최종 정책(`policy_best.npz` + `policy_best.json` 및/또는 `.zip`), 비전 가중치(`vision_obb_best.pt`), 실행 설정(`config.yaml`, `joints.yaml`, `real_arm_calibration.yaml`, `camera.yaml`), 의존성(`pyproject.toml`, `uv.lock`), 실행 안내(`practice.md`) 포함 및 시뮬레이션 재실행 가능 여부 확인.
