# dmc_ours

DeepMind Control Suite(cartpole swingup, walker walk, hopper stand)에서 "Ours"를 학습하고 평가하는 코드입니다.
RGB-D 카메라 한 대의 영상과 자기가 보낸 명령만 입력으로 쓰고, 학습 때 본 적 없는 시점에서도 같은 성능을 내는 것이 목표입니다.

## 구성

```
RGB-D 영상 ─ KP-D ─ keypoint(카메라 축) ─ GDMC ─ 걸러진 keypoint + 카메라 방향 ─ policy(MLP) ─ 이번 step의 명령
                                          └─ 직전 명령
```

| 파일 | 내용 |
|---|---|
| `config.py` | 경로, task, 시점 25개(학습 8, dev 2, unseen 15), 길이 기준, 평가 설정(모든 방법 공통). 방법별 hyperparameter는 각 파일 머리의 상수(표: DMC_SETUP_1218.txt [4] Ours, [5] 베이스라인) |
| `dmc_env.py` | dm_control 환경, keypoint 정의, RGB-D 렌더러 |
| `make_data.py` | 저장된 state에서 영상과 라벨을 생성(`render`), 이 서버의 렌더링이 학습 서버와 같은지 확인(`checkref`) |
| `kpd.py` | KP-D: 영상 한 장에서 keypoint의 픽셀 위치, depth, 보이는지 여부를 검출 |
| `detect.py` | 학습 시점 8개를 합쳐 기준 궤적을 만들고, dev 시점 2개에서 검출 오차를 모음 |
| `wm.py` | GDMC: GRU world model. 직전 명령으로 예측하고 검출값으로 보정하며 카메라 방향을 추정 |
| `policy.py` | 배포할 때와 같은 파이프라인으로 demo를 재생해 만든 feature로 policy(MLP, 모방학습) 학습. 비교하는 모든 방법이 같은 MLP 구조를 씁니다(정지 규칙: Ours = 검증 plateau, 베이스라인 = 공식 고정 횟수) |
| `rollout.py` | 닫힌 루프 평가(`dev`, `final`) |
| `report.py` | 진행 상황과 최종 결과 표 |
| `export_ckpt.py` | 평가 서버로 보낼 가벼운 checkpoint만 복사 |
| `scripts/` | `train.sh`(task 하나, seed 하나), `train_all.sh`(여러 GPU에 나눠 실행), `final.sh`(최종 평가); 베이스라인 `train_bl.sh`, `final_bl.sh` |
| `baselines/` | 베이스라인 4개(VILA, ReViWo, KYC, CLASS)의 DMC 포팅, 공유 증강, 공통 MLP 학습(`*_1218.py`). 설명 = DMC_SETUP_1218.txt [5] |

## 설치

Python 3.10, NVIDIA GPU(EGL 렌더링)가 필요합니다. 모든 방법(Ours와 베이스라인 4개)이 이 환경 하나를 씁니다.
RTX Pro 6000 같은 Blackwell GPU는 torch 2.7 이상(CUDA 12.8 빌드)이 필요하므로 torch를 먼저 설치합니다.

```bash
pip install --no-cache-dir torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
pip install --no-cache-dir -r requirements.txt
```

외부 서버에서 처음부터 끝까지 하는 순서와 각 방법의 설명은 `DMC_SETUP_1218.txt`(설정, 방법, 환경)와 `DMC_EXTERNAL_TODO_1218.txt`(작업 순서)에 있습니다.

## 데이터

git에는 demo의 state, 명령, keypoint(`data/<task>/demos.hdf5`)만 들어 있습니다. 학습용 영상은 용량이 커서 학습하는 서버에서 state로부터 만듭니다.
렌더링은 GPU마다 경계 pixel이 조금씩 다르므로, 학습과 평가는 영상을 만든 그 서버에서 합니다.

```bash
MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=0 python make_data.py cartpole-swingup render          # 학습 8 + dev 2 시점 (시점 번호를 주면 그 시점만; 끝난 시점은 건너뜀)
MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=0 python make_data.py cartpole-swingup check           # 다시 렌더해 저장 파일과 bit 단위 비교
MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=0 python make_data.py cartpole-swingup ref             # 이 서버의 기준 영상(render_ref.npz)
```

- 학습 영상과 rollout은 같은 경로(한 장씩 렌더, `Renderer.rgbd`)를 씁니다. 여러 장을 한 번에 그리는 `Renderer.batch`는 6배 빠르지만 tile 위치에 따라
  pixel이 달라서 쓰지 않습니다(`config.FAST_RENDER = False`; `make_data.py <task> pathcmp`로 차이를 볼 수 있음).

| task | demo | 200 step 평균 return | keypoint |
|---|---|---|---|
| cartpole-swingup | 1000개 | 277 | 2 |
| walker-walk | 1000개 | 330 | 12 |
| hopper-stand | 1000개 | 261 (넘어짐 없는 0-199번은 353) | 10 |
| cheetah-run (본 실험 제외) | 1000개 | 261 | 14 |

- 한 step은 명령 하나이고, 명령 하나를 시뮬레이터에서 2번 반복합니다. demo, dev rollout, 최종 평가 모두 200 step입니다.
- `action`은 실제로 실행한 명령(expert 명령 + noise), `action_label`은 policy가 따라 할 expert 명령입니다. walker와 hopper의 demo 200-999에는 넘어졌다 다시 일어서는 장면이 들어 있습니다.
- cheetah-run은 카메라가 몸 중심을 따라가서 keypoint에 몸의 속도가 드러나지 않으므로 본 실험에서 뺐습니다(데이터는 남겨 둠).
- policy 입력은 최근 8 step의 feature와 최근 7개 명령입니다(`config.HIST`).

## 학습

```bash
bash scripts/train.sh cartpole-swingup 1 0                                                   # task, seed, GPU
bash scripts/train_all.sh "cartpole-swingup walker-walk hopper-stand" "1 2 3" "0 1"          # 전체를 GPU 0, 1에 나눠 실행
python report.py                                                                             # 진행 상황
```

- 끝난 단계는 건너뛰므로, 중간에 멈추면 같은 명령을 다시 실행하면 됩니다. 실행 중이던 단계는 처음부터 다시 합니다.
- Ours의 모든 학습은 검증값이 더 좋아지지 않으면 학습률을 두 번 낮춘 뒤 멈춥니다. policy는 마지막에 dev 시점의 return으로 한 번 더 같은 방식으로 멈춥니다.
  베이스라인은 각 방법의 공식 고정 횟수로 학습하고 마지막 weight를 씁니다(DMC_SETUP_1218.txt [5] "공식 고정 횟수").
- 결과와 로그는 `runs/<task>/s<seed>/`에 저장됩니다. `policy_best.pt`는 dev return이 가장 높은 것, `policy_last.pt`는 학습이 끝난 시점의 것입니다.

## 최종 평가

학습한 그 서버에서 합니다(영상이 같은 GPU 종류에서 나와야 함).

```bash
bash scripts/final.sh "cartpole-swingup walker-walk hopper-stand" "1 2 3" "0 1" 4      # tasks, seeds, GPU, GPU당 프로세스 수; 종료 코드 = 실패 수
python report.py
```

- 평가 조건: seen 8개 + unseen 15개 시점 × 30 episode × 평가 seed 15, 16, 17, `policy_best.pt`와 `policy_last.pt` 둘 다. 다른 방법도 같은 초기 상태(`config.env_seed`)로 평가합니다.
- 끝난 파일은 건너뛰므로 중단되면 같은 명령으로 이어집니다.
- 결과만 다른 곳으로 옮길 때는 `runs/<task>/s<seed>/final_*/` 폴더(파일당 수십 KB)를 복사하면 됩니다. `export_ckpt.py`는 checkpoint만 가볍게 복사합니다.
