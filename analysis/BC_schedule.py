"""추가 실험 B(margin)·C(prob)·D(lowprob) 정리 (박예림).

B: 망설임 토큰이 1등 후보일 때만 λ = min(1등 − 2등 + 0.5, 8)
C: 망설임 토큰 33개의 확률 합 P(t0.6 적용 후)가 0.1을 넘을 때만 P를 0.1로 낮추는 최소 λ = T·ln(P(1−τ)/(τ(1−P)))
D: 확률 0.3 미만인 망설임 토큰만 확률을 0으로 (반대 방향 대조)
무압축·H2O 128, seed 42, pilot 100. 규칙 셀을 고정 λ=0·2·4와 같은 문항끼리 짝 비교한다
(미종료 McNemar 단측, 정답률 차이의 95% 신뢰구간). A_schedule.py 와 같은 열 + 규칙 셀의 페널티 통계.

실행 (폴더 이름은 환경변수로 맞춘다. 기본값은 김나연 서버 구조):
  RES=<결과 루트> D0=<λ=0 폴더> DL=<고정 λ 폴더> python BC_schedule.py
  박예림 서버 예: RES=/data/debora1628/h2kv D0=base7 DL=results/nonterm \
                  DB=results/schedule_margin DC=results/schedule_prob DD=results/schedule_lowprob python BC_schedule.py
출력: ../results/B/schedule_margin.csv, ../results/C/schedule_prob.csv, ../results/D/schedule_lowprob.csv (셀이 있을 때만)
seed 43: SEED=43 D0=<seed43 λ=0 폴더> DL=<seed43 고정 λ 폴더> DC=<seed43 C 폴더> DB=none DD=none → ..._seed43.csv
"""
import csv, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from h6_excess_mh_pooled import RES, find  # noqa: E402
from h6_laminf import compare  # noqa: E402

SEED = int(os.environ.get("SEED", 42))
D0 = os.environ.get("D0", "nonterm")
DL = os.environ.get("DL", "lam")
SETS = [("B", "margin", os.environ.get("DB", "schedule_margin")),
        ("C", "prob", os.environ.get("DC", "schedule_prob")),
        ("D", "lowprob", os.environ.get("DD", "schedule_lowprob"))]


def split_stats(ds, cells):
    """schedule_stats.jsonl 에는 두 조건이 실행 순서대로(무압축 → H2O 128) 한 파일에 들어 있다.
    두 조건의 seed 가 같고 미종료 문항은 생성 길이가 8192 로 같아 (seed, 길이)만으로는 섞이므로,
    실행 순서를 따라가며 셀마다 나눈다. 재제출로 같은 문항이 두 번 기록된 줄은 건너뛴다."""
    p = os.path.join(RES, ds, "schedule_stats.jsonl")
    out = [[] for _ in cells]
    if not os.path.exists(p):
        return out
    keys = [[(SEED * 1000 + i, r["n_gen"]) for i, r in enumerate(RS.values())] for RS in cells]
    ci = j = 0
    for x in map(json.loads, open(p)):
        k = (x["seed_arg"], x["n_gen"])
        while ci < len(cells):
            if j < len(keys[ci]) and keys[ci][j] == k:
                out[ci].append(x); j += 1; break
            if j > 0 and keys[ci][j - 1] == k:
                break                      # 재제출로 생긴 중복 줄
            ci, j = ci + 1, 0
    return out


def stats_summary(m):
    if not m:
        return {}
    on = sum(x["pen_steps"] for x in m)
    return dict(stats_matched=len(m),
                mean_hesitation_tokens=round(sum(x["n_hesitation"] for x in m) / len(m), 1),
                mean_pen_steps=round(on / len(m), 1),
                mean_value_when_on=round(sum(x["lam_mean_when_on"] * x["pen_steps"] for x in m) / max(on, 1), 3),
                items_value_ge8=sum(x["lam_max"] >= 8 for x in m))


def main():
    for tag, sched, ds in SETS:
        rows = []
        conds = [c for c in ("full", "h2o_b128") if find(ds, c, 0, SEED)]
        for c in ("full", "h2o_b128"):
            if c not in conds:
                print(f"[{tag}] {c}: 셀 없음 ({RES}/{ds})")
        if conds != ["full", "h2o_b128"][:len(conds)]:
            print(f"[{tag}] 무압축 셀 없이 H2O 셀만 있어 통계를 나눌 수 없음")
        cells = [find(ds, c, 0, SEED) for c in conds]
        st = split_stats(ds, cells)
        for cond, RS, m in zip(conds, cells, st):
            if len(m) != len(RS):
                print(f"[{tag}] {cond}: 통계 {len(m)}개만 짝지음 (문항 {len(RS)}개)")
            extra = dict(mean_len=round(sum(r["n_gen"] for r in RS.values()) / len(RS)), **stats_summary(m))
            for ref in (0, 2, 4):
                R0 = find(D0, cond, 0, SEED) if ref == 0 else find(DL, cond, ref, SEED)
                if not R0:
                    print(f"[{tag}] {cond} λ={ref}: 비교 셀 없음"); continue
                r = dict(cond=cond, sched=sched, ref_lam=ref, seed=SEED, **compare(R0, RS, list(RS)), **extra)
                rows.append(r); print(r)
        if rows:
            out = os.path.join(HERE, "..", "results", tag)
            os.makedirs(out, exist_ok=True)
            name = f"schedule_{sched}.csv" if SEED == 42 else f"schedule_{sched}__seed{SEED}.csv"
            with open(os.path.join(out, name), "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
            print(f"→ results/{tag}/{name}")
        # D 의 mean_value_when_on 은 λ 가 아니라 '지운 망설임 확률 합'이다


if __name__ == "__main__":
    main()