#!/usr/bin/env python
"""
h4_penalty_compare.py — H4 짝 비교: λ 셀 vs λ=0 기준선 (같은 문항끼리)

조건(기법×예산)과 λ마다
  미종료율 (상한 8192와 4096 두 기준), b/c, McNemar 단측 p
  정답률(correct_mv) 짝 비교와 Δ
  평균 생성 토큰과 λ=0 대비 변화율 (CoT 길이 — 선행 연구 비교용)
  재추론 진입 median (classified 폴더가 있으면)

사용 (환경변수, 전부 기본값 있음)
  BASE=/data/debora1628/h2kv/base7                # λ=0 jsonl 폴더
  LAMS=/data/debora1628/h2kv/results/nonterm      # λ 셀 jsonl 폴더 (__lam 붙은 것만 읽음)
  CLS0=/data/debora1628/h2kv/classified_base7     # λ=0 classified (없으면 진입 열 생략)
  CLSL=/data/debora1628/h2kv/classified_lam       # λ 셀 classified (없으면 진입 열 생략)
  python h4_penalty_compare.py
"""
import os, glob, json, math
from collections import defaultdict

BASE = os.environ.get("BASE", "/data/debora1628/h2kv/base7")
LAMS = os.environ.get("LAMS", "/data/debora1628/h2kv/results/nonterm")
CLS0 = os.environ.get("CLS0", "/data/debora1628/h2kv/classified_base7")
CLSL = os.environ.get("CLSL", "/data/debora1628/h2kv/classified_lam")


def rows_of(path):
    out = []
    for line in open(path):
        line = line.strip()
        if line:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


def load_dir(d, lam_only=False):
    """(method, budget, lam) -> {uid: row}"""
    cells = defaultdict(dict)
    for p in sorted(glob.glob(os.path.join(d, "*.jsonl"))):
        if p.endswith(".partial.jsonl"):
            continue
        if lam_only and "__lam" not in os.path.basename(p):
            continue
        for r in rows_of(p):
            key = (str(r.get("method")), int(r.get("budget", -1)),
                   float(r.get("penalty_lambda", 0) or 0))
            cells[key][r["unique_id"]] = r
    return cells


def load_entries(d):
    """(method, budget, lam) -> {uid: n_entries}"""
    ent = defaultdict(dict)
    if not os.path.isdir(d):
        return ent
    for p in sorted(glob.glob(os.path.join(d, "classified_*.jsonl"))):
        for r in rows_of(p):
            key = (str(r.get("method")), int(r.get("budget", -1)),
                   float(r.get("penalty_lambda", 0) or 0))
            ent[key][r["unique_id"]] = r.get("n_entries")
    return ent


def nonterm(r, cutoff=None):
    fin = r.get("finished") is True
    if cutoff:
        fin = fin and r.get("n_gen", 0) <= cutoff
    return not fin


def mcnemar_1s(b, c):
    n = b + c
    if n == 0:
        return None
    return sum(math.comb(n, k) for k in range(b, n + 1)) / 2 ** n


def med(xs):
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return float("nan")
    m = len(xs) // 2
    return xs[m] if len(xs) % 2 else (xs[m - 1] + xs[m]) / 2


def main():
    base = load_dir(BASE)
    lams = load_dir(LAMS, lam_only=True)
    e0, el = load_entries(CLS0), load_entries(CLSL)
    if not lams:
        print("λ 셀 없음:", LAMS); return

    hdr = (f"{'기법':>8} {'예산':>5} {'λ':>4} {'쌍':>4} "
           f"{'미종료 0→λ':>11} {'b/c':>7} {'p(1s)':>7} "
           f"{'미종료4k 0→λ':>13} "
           f"{'acc_mv 0→λ':>12} {'Δacc':>6} "
           f"{'토큰 0→λ':>13} {'Δ%':>6} {'진입med 0→λ':>12}")
    for cutoff, label in ((None, "상한 8192"), (4096, "4096 절단")):
        pass  # 두 기준을 열로 함께 출력 (아래 한 표)

    print("=" * 128)
    print("H4 짝 비교  (같은 seed·같은 문항, b = λ=0 종료인데 λ는 미종료, c = 반대)")
    print("=" * 128)
    print(hdr)
    out_rows = []
    for key in sorted(lams, key=lambda k: (k[0] != "full", k[0], k[1], k[2])):
        m, bgt, lam = key
        base_key = (m, bgt, 0.0)
        if base_key not in base:
            print(f"{m:>8} {bgt:>5} {lam:>4g}  — λ=0 기준 셀 없음, 건너뜀")
            continue
        a, b_ = base[base_key], lams[key]
        common = sorted(set(a) & set(b_))
        n = len(common)
        # 미종료 (8192)
        nt0 = sum(nonterm(a[u]) for u in common)
        ntl = sum(nonterm(b_[u]) for u in common)
        bb = sum((not nonterm(a[u])) and nonterm(b_[u]) for u in common)
        cc = sum(nonterm(a[u]) and (not nonterm(b_[u])) for u in common)
        p = mcnemar_1s(cc, bb)  # H4 방향: λ가 미종료를 줄인다 → c(λ만 종료) 쪽이 커야 함
        # 미종료 (4096 절단)
        nt0c = sum(nonterm(a[u], 4096) for u in common)
        ntlc = sum(nonterm(b_[u], 4096) for u in common)
        # 정답률 (mv가 양쪽 다 None 아님인 문항만)
        if os.environ.get("ACC_DEF", "all") == "graded":  # 양쪽 다 채점된 문항만, % 로
            mvp = [u for u in common if a[u].get("correct_mv") is not None and b_[u].get("correct_mv") is not None]
            acc0 = round(100 * sum(bool(a[u]["correct_mv"]) for u in mvp) / max(len(mvp), 1))
            accl = round(100 * sum(bool(b_[u]["correct_mv"]) for u in mvp) / max(len(mvp), 1))
        else:  # 기본: 전체 문항, 답 없음 = 오답
            mvp = common
            acc0 = sum(bool(a[u].get("correct_mv")) for u in mvp)
            accl = sum(bool(b_[u].get("correct_mv")) for u in mvp)
        # 길이
        t0 = sum(a[u].get("n_gen", 0) for u in common) / max(n, 1)
        tl = sum(b_[u].get("n_gen", 0) for u in common) / max(n, 1)
        dpct = (tl - t0) / t0 * 100 if t0 else float("nan")
        # 진입
        m0 = med([e0.get(base_key, {}).get(u) for u in common]) if e0 else float("nan")
        ml = med([el.get(key, {}).get(u) for u in common]) if el else float("nan")
        ent_s = f"{m0:>5.0f}→{ml:<5.0f}" if not (math.isnan(m0) or math.isnan(ml)) else "      —"
        ps = f"{p:7.4f}" if p is not None else "      —"
        print(f"{m:>8} {bgt:>5} {lam:>4g} {n:>4} "
              f"{nt0:>5}→{ntl:<5} {cc:>3}/{bb:<3} {ps} "
              f"{nt0c:>6}→{ntlc:<6} "
              f"{acc0:>5}→{accl:<5} {accl - acc0:>+5} "
              f"{t0:>6.0f}→{tl:<6.0f} {dpct:>+5.0f}% {ent_s}")
        out_rows.append(dict(method=m, budget=bgt, penalty_lambda=lam, n_pairs=n,
                             nonterm0=nt0, nonterm_l=ntl, c_only_lam_ok=cc, b_only_base_ok=bb,
                             p_mcnemar_1s=p, nonterm0_cut4096=nt0c, nonterm_l_cut4096=ntlc,
                             n_mv_pairs=len(mvp), acc0=acc0, acc_l=accl,
                             mean_tok0=round(t0), mean_tok_l=round(tl),
                             dtok_pct=round(dpct, 1),
                             entries_med0=None if math.isnan(m0) else m0,
                             entries_med_l=None if math.isnan(ml) else ml))
    out = os.environ.get("OUT", "/data/debora1628/h2kv/h4_table.json")
    json.dump(out_rows, open(out, "w"), ensure_ascii=False, indent=1)
    print(f"\n저장: {out}")
    print("[읽는 법] H4 지지 = 미종료↓(p<0.05) + 진입med↓ + Δacc ≥ -5 (100문항 기준 -5점).")
    print("          c/b: c = λ에서만 종료(개선), b = λ=0에서만 종료(악화). full 행은 C4 대조.")


if __name__ == "__main__":
    main()