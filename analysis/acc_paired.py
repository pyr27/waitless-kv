"""정답률 주장 보완: (1) λ=0 대비 정답률 차이의 95% 신뢰구간과 비열등성, (2) 둘 다 끝낸 문항만의 짝 비교,
(3) 답을 낸 문항 기준 정답률이 떨어질 때 원인 분해(분모 변화 vs 같은 문항에서 정답률 하락).

(1) 차이 = 정답률(λ) − 정답률(λ=0), 같은 100문항 짝 비교. 신뢰구간은 Newcombe(1998) 방법 10(짝 비율 차이의 hybrid score).
    비열등성: 신뢰구간 아래 끝 > −δ 이면 "δ점보다 크게 떨어지지 않는다". δ = 5, 10 두 값을 본다.
(2) λ=0과 λ에서 모두 끝낸 문항만 골라 정답률을 짝 비교(McNemar 양측 정확검정).
(3) 답 낸 문항 기준 정답률 = 정답 수 / 끝낸 문항 수. λ에서 새로 끝난 문항(λ=0 미종료 → λ 종료)의 정답률과
    둘 다 끝낸 문항의 정답률을 따로 낸다.

실행: RES=<결과 폴더> python acc_paired.py     출력: ../results/h4/acc_paired.csv
"""
import csv, math, os, sys
from math import comb
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from h6_excess_mh_pooled import find  # noqa: E402
from math_verify import parse as mvp, verify as mvv  # noqa: E402


def ok(r):
    if r.get("correct_mv") is not None:
        return bool(r["correct_mv"])
    if not r.get("extracted_answer"):
        return False
    try:
        return bool(mvv(mvp(f"${r['gt_answer']}$"), mvp(f"${r['extracted_answer']}$")))
    except Exception:
        return False


def wilson(x, n, z=1.959964):
    if n == 0:
        return 0.0, 1.0
    p = x / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def newcombe_paired(a, b, c, d, z=1.959964):
    """a: 둘 다 정답, b: λ0만 정답, c: λ만 정답, d: 둘 다 오답. 차이 = (c-b)/n 의 95% CI."""
    n = a + b + c + d
    p1, p2 = (a + c) / n, (a + b) / n          # λ, λ0
    l1, u1 = wilson(a + c, n); l2, u2 = wilson(a + b, n)
    diff = p1 - p2
    num = (a * d - b * c)
    den = math.sqrt((a + b) * (c + d) * (a + c) * (b + d))
    phi = 0.0 if den == 0 else (num - n / 2 if num > n / 2 else (0.0 if num >= 0 else num)) / den
    dl = math.sqrt(max(0.0, (p1 - l1) ** 2 - 2 * phi * (p1 - l1) * (u2 - p2) + (u2 - p2) ** 2))
    du = math.sqrt(max(0.0, (u1 - p1) ** 2 - 2 * phi * (u1 - p1) * (p2 - l2) + (p2 - l2) ** 2))
    return diff, diff - dl, diff + du


def mcnemar2(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


CELLS = [("full", l) for l in (0.5, 1, 2, 4, 8, 16)] + \
        [(c, l) for c in ("h2o_b128", "random_b128") for l in (0.5, 1, 2, 4, 8, 16)] + \
        [(c, l) for c in ("h2o_b256", "h2o_b512", "random_b256", "random_b512") for l in (1, 2)]


def main():
    rows = []
    for cond, lam in CELLS:
        R0, RL = find("nonterm", cond, 0, 42), find("lam", cond, lam, 42)
        if not (R0 and RL):
            print("없음:", cond, lam); continue
        ids = [u for u in R0 if u in RL]
        o0 = {u: ok(R0[u]) for u in ids}; ol = {u: ok(RL[u]) for u in ids}
        a = sum(o0[u] and ol[u] for u in ids); b = sum(o0[u] and not ol[u] for u in ids)
        c = sum(ol[u] and not o0[u] for u in ids); d = len(ids) - a - b - c
        diff, lo, hi = newcombe_paired(a, b, c, d)
        f0 = {u: R0[u]["finished"] for u in ids}; fl = {u: RL[u]["finished"] for u in ids}
        both = [u for u in ids if f0[u] and fl[u]]
        bb = sum(o0[u] and not ol[u] for u in both); bc = sum(ol[u] and not o0[u] for u in both)
        new = [u for u in ids if fl[u] and not f0[u]]
        lost = [u for u in ids if f0[u] and not fl[u]]
        ans0, ansl = sum(f0.values()), sum(fl.values())
        rows.append(dict(
            cond=cond, lam=lam, n=len(ids),
            acc0=a + b, accl=a + c, acc_diff=round(100 * diff, 1), ci_lo=round(100 * lo, 1), ci_hi=round(100 * hi, 1),
            noninf_5=lo > -0.05, noninf_10=lo > -0.10, p_acc=round(mcnemar2(b, c), 3),
            finished0=ans0, finishedl=ansl,
            answered_acc0=round(100 * sum(o0[u] for u in ids if f0[u]) / max(ans0, 1), 1),
            answered_accl=round(100 * sum(ol[u] for u in ids if fl[u]) / max(ansl, 1), 1),
            both_n=len(both), both_acc0=sum(o0[u] for u in both), both_accl=sum(ol[u] for u in both),
            both_lam0_only=bb, both_lam_only=bc, p_both=round(mcnemar2(bb, bc), 3),
            new_n=len(new), new_correct=sum(ol[u] for u in new),
            new_level_mean=round(sum(RL[u]["level"] for u in new) / max(len(new), 1), 2),
            both_level_mean=round(sum(RL[u]["level"] for u in both) / max(len(both), 1), 2),
            lost_n=len(lost)))
        r = rows[-1]
        print(f"{cond:<12}{lam:>5g} acc {r['acc0']}→{r['accl']} Δ{r['acc_diff']:+} [{r['ci_lo']}, {r['ci_hi']}] "
              f"| ans {r['answered_acc0']}→{r['answered_accl']} | both n{r['both_n']} {r['both_acc0']}→{r['both_accl']} "
              f"({r['both_lam0_only']}/{r['both_lam_only']}, p {r['p_both']}) | new {r['new_n']} 정답 {r['new_correct']} "
              f"L{r['new_level_mean']} vs both L{r['both_level_mean']} | lost {r['lost_n']}")
    out = os.path.join(HERE, "..", "results", "h4", "acc_paired.csv")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print("저장:", os.path.normpath(out))


if __name__ == "__main__":
    main()
