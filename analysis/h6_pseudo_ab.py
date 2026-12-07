"""표 15(A/B 회복률)의 선택 편향 검증: eviction 없이 seed만 바꿔 만든 '가짜 A 집단'.

A 집단(eviction이 만든 미종료)은 'Full은 끝냈다'는 조건으로 고르므로, 원래 끝날 뻔한 쉬운 문항이 몰린다.
그러면 eviction과 상관없이 페널티로 더 잘 회복될 수 있다. 이를 확인하려고 eviction 자리에 Full의 다른 seed를 넣는다.

  가짜 A: 기준 seed의 Full은 끝냈는데, 대상 seed의 Full(λ=0)은 못 끝낸 문항   (eviction 없음, 샘플링 운만 다름)
  가짜 B: 두 seed의 Full 모두 못 끝낸 문항
  회복:   대상 seed의 Full λ=2가 끝냄
방향 두 개(기준 42 → 대상 43, 기준 43 → 대상 42)를 따로, 그리고 합쳐서(층 = 방향 × Level) Mantel-Haenszel 검정.
가짜 A의 회복률과 오즈비가 표 15의 eviction A와 비슷하면 "eviction이 만든 실패를 특히 회복시킨다"는 주장은 선택 편향으로 설명된다.

실행: RES=<결과 폴더> python h6_pseudo_ab.py
출력: ../results/h6/pseudo_ab.csv
"""
import csv, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from h6_excess_mh_pooled import find, mh  # noqa: E402


def groups(ref, tgt, tgt_lam):
    A = [u for u in ref if ref[u]["finished"] and not tgt[u]["finished"]]
    B = [u for u in ref if not ref[u]["finished"] and not tgt[u]["finished"]]
    strata = []
    for L in range(1, 6):
        a_ = [u for u in A if ref[u]["level"] == L]; b_ = [u for u in B if ref[u]["level"] == L]
        x = sum(tgt_lam[u]["finished"] for u in a_); y = sum(tgt_lam[u]["finished"] for u in b_)
        strata.append((x, len(a_) - x, y, len(b_) - y))
    return A, B, strata


def main():
    f42, f42l = find("nonterm", "full", 0, 42), find("lam", "full", 2, 42)
    f43, f43l = find("lam_seed43", "full", 0, 43), find("lam_seed43", "full", 2, 43)
    rows, allst = [], []
    for name, ref, tgt, tl in (("ref42_tgt43", f42, f43, f43l), ("ref43_tgt42", f43, f42, f42l)):
        A, B, st = groups(ref, tgt, tl)
        allst += st
        orr, p = mh(st)
        rows.append(dict(direction=name, A_finished=sum(s[0] for s in st), A_n=len(A),
                         B_finished=sum(s[2] for s in st), B_n=len(B), odds_ratio=round(orr, 3), p_one_sided=round(p, 4)))
    orr, p = mh(allst)
    rows.append(dict(direction="pooled", A_finished=sum(r["A_finished"] for r in rows), A_n=sum(r["A_n"] for r in rows),
                     B_finished=sum(r["B_finished"] for r in rows), B_n=sum(r["B_n"] for r in rows),
                     odds_ratio=round(orr, 3), p_one_sided=round(p, 4)))
    for r in rows:
        print(r)
    out = os.path.join(HERE, "..", "results", "h6", "pseudo_ab.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print("저장:", os.path.normpath(out))


if __name__ == "__main__":
    main()
