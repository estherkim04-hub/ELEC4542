# HKU CS GPU Farm에서 τ 스윕 돌리기 (단계별)

`<portal_id>` 자리에는 네 HKU Portal ID를 넣어. 비밀번호나 토큰은 어디에도 저장하지 마.
명령은 전부 이 브랜치(`claude/project-thread-9557as`) 기준이야.

| 단계 | 어디서 | 걸리는 시간(추정) |
|---|---|---|
| 0–3 접속, 코드, 데이터 | 노트북 → 게이트웨이 | 20–40분 (업로드 속도에 따라 다름) |
| 4 환경 설치 | GPU 노드 (`gpu-interactive`) | 20–30분 |
| 5 스모크 테스트 | GPU 노드 | 약 10분 |
| 6 본 실험 | `sbatch` (게이트웨이에서 제출) | 아래 표 참고 |
| 7–8 집계, 다운로드 | 게이트웨이 → 노트북 | 5분 |

---

## 0. VPN
HKU 네트워크 밖이면 **HKUVPN**부터 연결해.

## 1. 게이트웨이 접속
```bash
ssh <portal_id>@gpu2gate1.cs.hku.hk      # 안 되면 gpu2gate2
passwd                                     # 처음 한 번: 초기 비밀번호 변경
```
게이트웨이에는 GPU가 없어. 파일 정리, `sbatch` 제출, 집계만 여기서 해.

## 2. 코드 받기
저장소가 private이라서 인증이 필요해. 둘 중 하나를 골라.

**(A) 읽기 전용 deploy key (추천)**
```bash
ssh-keygen -t ed25519 -f ~/.ssh/elec4542 -N ""
cat ~/.ssh/elec4542.pub      # 출력된 한 줄을 복사
```
GitHub 저장소 → Settings → Deploy keys → Add deploy key 순서로 들어가서 붙여 넣어. "Allow write access"는 체크하지 마.
```bash
cat >> ~/.ssh/config <<'EOF'
Host github-elec4542
  HostName github.com
  IdentityFile ~/.ssh/elec4542
EOF
git clone -b claude/project-thread-9557as git@github-elec4542:estherkim04-hub/ELEC4542.git ~/ELEC4542
```

**(B) zip 업로드**
GitHub에서 브랜치를 Code → Download ZIP으로 받아. 노트북에서 `scp ELEC4542-*.zip <portal_id>@gpu2gate1.cs.hku.hk:~` 한 다음, 게이트웨이에서 `unzip`하고 폴더 이름을 `~/ELEC4542`로 바꿔.

## 3. RE10K 데이터 올리기 (Google Drive → 클러스터)
필요한 건 `re10k_<id>_d<band>/` 폴더 전부(5클립 × 3밴드)야. 폴더마다 아래가 있어야 해.
```
re10k_<id>_d0.1/
  A_warp/seed0/frame_XXXX.png  hole_XXXX.png  depth_XXXX.npy  poses.json
  gt/frame_XXXX.jpg
  meta.json
```
`depth_*.npy`가 빠져 있으면 안 돼. GitHub의 `runs_share`는 사진 시퀀스만 있고 depth도 일부라서, Drive에 있는 **export 원본 폴더**를 써.

1. Drive에서 re10k 폴더들을 선택하고 다운로드해. 자동으로 zip이 돼.
2. 노트북에서 올려.
   ```bash
   ssh <portal_id>@gpu2gate1.cs.hku.hk "mkdir -p ~/elec4542_data/runs"
   scp re10k*.zip <portal_id>@gpu2gate1.cs.hku.hk:~/elec4542_data/
   ```
3. 게이트웨이에서 풀어.
   ```bash
   cd ~/elec4542_data && for z in re10k*.zip; do unzip -q "$z" -d runs; done
   ls runs                                  # re10k_..._d0.05 / d0.1 / d0.2 가 보여야 함
   ls runs/*/A_warp/seed0/depth_0000.npy | wc -l   # 시퀀스 수와 같아야 함
   ```
   zip을 풀었더니 폴더가 한 단계 더 들어가 있으면 `mv runs/<중간폴더>/re10k_* runs/`로 꺼내.

## 4. 환경 설치 (처음 한 번)
```bash
gpu-interactive                       # GPU 노드로 이동 (hostname이 gpu2-comp-x)
cd ~/ELEC4542
bash scripts/cluster/setup_env.sh     # Miniconda를 ~/miniconda3에 설치, conda env 'dvid', 모델 다운로드
```
- 마지막에 `CUDA available: True <GPU 이름>`이 나오면 성공이야.
- GPU 노드에서 인터넷이 막혀 있으면 다운로드에서 실패해. 그럴 땐 같은 명령을 **게이트웨이에서** 한 번 더 실행해. 홈 디렉터리를 같이 쓰니까 모델 캐시는 공유돼.
- `nvidia-smi`의 Driver Version이 520 미만이면 알려줘. torch 버전을 바꿔야 해.

## 5. 스모크 테스트 (GPU 노드에서 바로 이어서)
```bash
source ~/miniconda3/etc/profile.d/conda.sh && conda activate dvid
python scripts/split_holes.py --runs ~/elec4542_data/runs   # border / disocclusion 분리 (CPU, 몇 분)
bash scripts/cluster/smoke_test.sh
exit                                  # GPU 노드에서 나가기 (나갈 때까지 GPU 시간이 계속 차감됨)
```
`measured: X s per inpainted frame`이 실제 속도야. 아래 표의 시간은 이 값으로 다시 계산하면 돼.
```bash
python scripts/run_tau_sweep.py --input ~/elec4542_data/runs --output /tmp/x --seeds 0 \
  --baselines C_selective D_reuse --modes proposed --list --sec-per-frame X | tail -1
```

## 6. 본 실험 (게이트웨이에서 제출)
한 사람당 GPU는 **동시에 최대 2장**이야. 스크립트가 작업을 4개로 나눠서 2개씩 돌려.
**클립 5개 × 밴드 3개(d0.2 포함)를 전부 `~/elec4542_data/runs`에 올린 뒤에** 제출해. 이미 끝난 run(1차 스윕의 주방 클립 C/D/E_proposed)은 건너뛰어.
```bash
cd ~/ELEC4542 && git pull                  # E-Outside가 들어간 최신 코드
sbatch scripts/cluster/sweep.slurm         # 1단계(기본값): C, D, E-Proposed×4, E-Outside×4, E-Random(Outside 개수 매칭)×4
MODES="random_region border_only" TAUS_OUTSIDE=1.0 sbatch scripts/cluster/sweep.slurm   # 2단계: E-Outside의 공정한 대조군 (픽셀 비율 매칭 랜덤 영역, border만 재사용)
MODES="boundary random" sbatch scripts/cluster/sweep.slurm   # (선택) Proposed 점수의 ablation
SEEDS="1 2" sbatch scripts/cluster/sweep.slurm               # 3단계: seed 1, 2 (시간 남으면)
```
세 개를 한꺼번에 제출해도 돼. 순서대로 대기열에 들어가.

1차 스윕 로그를 보면 인페인팅이 **프레임당 약 2.1초**, 렌더링이랑 장면 업데이트가 0.4~0.8초 걸렸어. 이 값으로 계산한 시간이야.

| 단계 | 조건 수 | 인페인팅 프레임(추정) | 실제 시간 (GPU 2장) |
|---|---|---|---|
| 1 | 14 | 약 5,000 | 약 2–3시간 |
| 2 | 8 | 약 2,900 | 약 1–1.5시간 |
| 3 | (1+2) × seed 2개 | 약 16,000 | 약 7–9시간 |

시퀀스 15개, 프레임은 시퀀스당 24개로 잡았어. LPIPS/RAFT 계산 시간은 따로 더해.

### 6-2. 마지막 실험 (12/14까지 끝내기)
게이트웨이에서 순서대로 실행해. conda env부터 켜고 시작해: `source ~/miniconda3/etc/profile.d/conda.sh && conda activate dvid`

```bash
cd ~/ELEC4542 && git pull        # safety checker 끔 + 검은 프레임 검사 + 영역별 지표

# (1) 검은 프레임 검사 → 문제 있는 run만 _quarantine_black/로 옮김 (CPU, 몇 분)
python scripts/check_black_frames.py --results ~/elec4542_data/sweep_results --quarantine

# (2) 옮겨진 run 다시 생성 (5클립 실험과 같은 설정; 끝난 run은 건너뜀)
MODES="proposed outside random_region border_only" TAUS=0.2 TAUS_OUTSIDE=1.0 SEEDS="0 1 2" \
  sbatch scripts/cluster/sweep.slurm

# (3) 재사용 비율 스윕 (seed 0 먼저, 약 40분. 시간 남으면 SEEDS="1 2"로 한 번 더)
MODES=fraction SEEDS=0 sbatch scripts/cluster/sweep.slurm
```
(2), (3)이 다 끝나면(`squeue -u $USER`가 비면):
```bash
python scripts/check_black_frames.py --results ~/elec4542_data/sweep_results   # 0개인지 확인
sbatch scripts/cluster/flow_posthoc.slurm      # RAFT flow + border/disocclusion temporal MAE (재인페인팅 없음)
FLOW_GT=1 sbatch scripts/cluster/flow_posthoc.slurm   # 공통 픽셀 RAFT: GT 쌍에서 flow/유효영역을 한 번 구해 모든 조건에 똑같이 적용 → posthoc_flowgt.csv
```
flow 작업까지 끝나면 `bash scripts/cluster/aggregate.sh`. `posthoc_flow*.csv`랑 `black_frames.csv`도 tgz에 같이 들어가.
RAFT 가중치 다운로드에 실패하면 게이트웨이에서 먼저 받아둬:
`python -c "from torchvision.models.optical_flow import raft_large, Raft_Large_Weights as W; raft_large(weights=W.DEFAULT)"`

진행 상황 보기:
```bash
squeue -u $USER                          # 대기/실행 중인 작업
tail -f slurm-*_0.out                    # 로그
ls ~/elec4542_data/sweep_results/*/*/seed*/frames.json | wc -l   # 끝난 run 수
scancel <jobid>                          # 취소
```
24시간 제한이나 오류로 끊기면 **같은 명령으로 다시 제출**하면 돼. 끝난 run은 건너뛰어.

### 6-3. 새 클립 추가 (held-out 검증용, 12/13~14)
목표: 새 RE10K 클립 5~10개. 기존 5클립에서 정한 규칙을 그대로 적용해서 검증하는 용도야.

**1) annotation 풀기 (게이트웨이, 가벼움)**
```bash
mkdir -p ~/elec4542_data/RealEstate10K
tar xzf <RealEstate10K.tar.gz 경로> -C ~/elec4542_data/RealEstate10K
ls ~/elec4542_data/RealEstate10K        # test/ 폴더(.txt 파일들)가 보여야 함. 한 단계 더 들어가 있으면 그 경로를 아래 TXT로 써
TXT=~/elec4542_data/RealEstate10K/test
```

**2) 후보 고르기**
```bash
cd ~/ELEC4542 && source scripts/cluster/config.sh && activate
python scripts/re10k_candidates.py --txt-dir $TXT --sample 500 --top 25 --seed 1
```
`lateral`이고 `targets`가 많은 걸 위에서부터 12~15개 골라 (영상이 삭제된 게 섞여 있어서 넉넉히). 기존 5개(7842…, 8a2f…, bb6d…, db53…, f8df…)는 빼.

**3) 다운로드 + depth + export (GPU 노드)**
```bash
gpu-interactive                         # GPU 노드로
cd ~/ELEC4542 && source scripts/cluster/config.sh && activate
pip install yt-dlp depth-anything-3     # 처음 한 번
bash scripts/cluster/prepare_clips.sh $TXT <id1> <id2> <id3> ...
```
- 다운로드가 안 되는 영상은 `skip`으로 표시되고 넘어가. 마지막 줄 숫자 = runs 안의 시퀀스 수 (기존 15 + 새 클립×3).
- GPU 노드에서 YouTube 접속 자체가 막혀 있으면 1~3번을 노트북/Colab에서 돌리고 `~/elec4542_data/runs/`로 scp해 (3번 섹션과 같은 방법).

**4) sweep (게이트웨이에서 제출)**
새 클립에는 C, D, fraction 전부, 기존 클립에는 τ0.9만 새로 돌아가 (끝난 run은 건너뜀).
```bash
MODES="fraction" BASELINES="C_selective D_reuse" SEEDS="0" \
TAUS_FRACTION="0.5 0.75 0.9" EXTRA="--lpips" sbatch scripts/cluster/sweep.slurm
# 끝나면
python scripts/check_black_frames.py --results ~/elec4542_data/sweep_results
FLOW_GT=1 sbatch scripts/cluster/flow_posthoc.slurm
bash scripts/cluster/aggregate.sh
```
예상 시간: 클립당 약 10~15분 (3밴드 × 5조건 × ~25프레임 × ~2초) → 10클립이면 GPU 2개로 1~2시간.

## 7. 집계 (모든 작업이 끝난 뒤, 게이트웨이에서)
```bash
cd ~/ELEC4542 && bash scripts/cluster/aggregate.sh
```
`~/elec4542_data/sweep_summary.tgz`가 만들어져. 안에는 CSV와 그림(PNG/PDF)만 들어 있어.
1단계만 끝난 상태에서도 돌려볼 수 있어.

## 8. 노트북으로 받기
```bash
scp <portal_id>@gpu2gate1.cs.hku.hk:~/elec4542_data/sweep_summary.tgz .
tar xzf sweep_summary.tgz -C sweep_summary
```
프레임 PNG가 필요하면(정성 비교 그림용) 해당 폴더만 골라서 `scp -r`로 받아.

## 결과 파일 ↔ RQ
| RQ | 파일 |
|---|---|
| RQ1 오차 분석 | `rq1_error_vs_outside`(원본 시야 밖 거리별 오차), `rq1_hole_mae_by_frame`, `rq1_error_vs_age`, `rq1_error_vs_count`, `rq1_error_vs_dist`, `rq1_error_vs_conf`, `rq1_spearman.csv` |
| RQ2 신뢰도 게이팅 | `pareto_hole_PSNR`, `pareto_hole_LPIPS`, `reuse_vs_hole_PSNR` (같은 재사용 비율에서 Outside vs Random-Outside, Proposed vs Boundary vs Random) |
| RQ3 τ 민감도 | `rq3_sensitivity`, `rq3_nondominated.csv`, `rq3_weight_sweep.csv`, `rq3_loco.csv` (τ를 다른 클립에서 고르고 남은 클립에서 평가) |

## 문제가 생기면
- `CUDA out of memory`: `DVID_CPU_OFFLOAD=1 sbatch ...` (느리지만 메모리를 적게 써).
- `No module named ...`: `source ~/miniconda3/etc/profile.d/conda.sh && conda activate dvid` 후 `pip install <모듈>`.
- RAFT 가중치 다운로드 실패: `EXTRA=--lpips sbatch ...` (flow 지표만 빠짐).
- 할당량 초과: https://intranet.cs.hku.hk/gpufarm_acct_cas 에서 추가 신청, 문의는 support@cs.hku.hk.
