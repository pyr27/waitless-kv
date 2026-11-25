#!/usr/bin/env python
"""
placebo_ids.py — 위약 대조용 토큰 33개 고르기 (A2), v3: 영어 기능어(stopword) 짝짓기

페널티 토큰 33 id마다, 기준선 7셀(base7) 생성 토큰에서 빈도가 가장 비슷한 '영어 기능어' 토큰을 하나씩 짝짓는다.
  - 후보: NLTK 영어 stopword 목록(고정)에 드는 단어의 토큰 (the·of·is·with … 대소문자·앞 공백 변형 포함)
          → 수학 내용 없음, 망설임 어휘 아님, 빈도 범위가 Wait급까지 충분
  - 제외: 페널티 단어와 겹치는 것(but·or), 담화 접속사(so·then·now·again), 부정어(no·nor·not), 2글자 미만
  - 앞 공백 여부를 우선 맞추되, 빈도가 1.5배 안쪽인 후보가 없으면 그 조건을 푼다
  - 빈도: log 빈도가 가장 가까운 후보 5개 중 무작위 1개 (seed 0 고정)
결과: /data/debora1628/h2kv/placebo_ids.json  (run_placebo.py 가 읽는다)

실행: CPU srun 세션, laat153 env.  python /data/debora1628/h2kv/placebo_ids.py
"""
import glob
import json
import math
import random
import sys
from collections import Counter
from pathlib import Path

H = Path("/data/debora1628/h2kv")
MODEL = "/data/debora1628/models/R1-Distill-Qwen-1.5B"
sys.path.insert(0, str(H / "run"))

from transformers import AutoTokenizer  # noqa: E402
from run_nonterm import PENALTY_WORDS, build_penalty_ids  # noqa: E402  (실제 실험과 같은 함수)

# NLTK english stopwords (고정 목록)
STOPWORDS = set("""
i me my myself we our ours ourselves you your yours yourself yourselves he him his himself she her hers herself
it its itself they them their theirs themselves what which who whom this that these those am is are was were be
been being have has had having do does did doing a an the and but if or because as until while of at by for with
about against between into through during before after above below to from up down in out on off over under again
further then once here there when where why how all any both each few more most other some such no nor not only own
same so than too very s t can will just don should now
""".split())
EXCLUDE = {w.lower() for w in PENALTY_WORDS} | {"but", "or", "so", "then", "now", "again", "no", "nor", "not"}
POOL = {w for w in STOPWORDS if len(w) >= 2} - EXCLUDE


def main():
    tok = AutoTokenizer.from_pretrained(MODEL)
    pen = build_penalty_ids(tok)
    assert len(pen) == 33, f"페널티 id가 33개가 아님: {len(pen)}"
    pen_set = set(pen)
    special = set(tok.all_special_ids) | {tok.convert_tokens_to_ids("</think>")}

    cnt = Counter()
    files = sorted(glob.glob(str(H / "base7" / "*.jsonl")))
    for p in files:
        for line in open(p):
            if line.strip():
                cnt.update(json.loads(line)["gen_ids"])
    print(f"말뭉치: base7 {len(files)}개 파일, 토큰 {sum(cnt.values()):,}개")

    cand = {}  # id -> 앞 공백 여부
    for i, c in cnt.items():
        if i in pen_set or i in special or c < 1:
            continue
        s = tok.decode([i])
        w = s.strip()
        if w.isascii() and w.isalpha() and w.lower() in POOL:
            cand[i] = s.startswith(" ")
    print(f"기능어 후보 토큰 {len(cand)}개 (단어 {len(POOL)}종의 변형)")

    def dist(i, f):
        return abs(math.log(cnt[i] + 1) - math.log(f + 1))

    rng = random.Random(0)
    chosen, pairs, fallback = set(), [], 0
    for pid in sorted(pen, key=lambda i: -cnt[i]):
        f = cnt[pid]
        sp = tok.decode([pid]).startswith(" ")
        pool = sorted((i for i, k in cand.items() if k == sp and i not in chosen), key=lambda i: dist(i, f))
        if not pool or dist(pool[0], f) > math.log(1.5):
            pool = sorted((i for i in cand if i not in chosen), key=lambda i: dist(i, f))
            fallback += 1
        pick = rng.choice(pool[:5])
        chosen.add(pick)
        pairs.append(dict(penalty=tok.convert_ids_to_tokens(pid), penalty_id=pid, penalty_count=f,
                          placebo=tok.convert_ids_to_tokens(pick), placebo_id=pick, placebo_count=cnt[pick]))

    print(f"\n{'페널티':<18}{'빈도':>8}   {'위약':<18}{'빈도':>8}")
    for p in pairs:
        print(f"{p['penalty']:<18}{p['penalty_count']:>8}   {p['placebo']:<18}{p['placebo_count']:>8}")
    mp, mq = sum(p["penalty_count"] for p in pairs), sum(p["placebo_count"] for p in pairs)
    print(f"\n총 빈도: 페널티 {mp:,} / 위약 {mq:,}  (비율 {mq / max(mp, 1):.2f}, 1에 가까울수록 잘 맞춤)")
    print(f"앞 공백 조건을 푼 짝: {fallback}개")

    out = H / "placebo_ids.json"
    json.dump(dict(seed=0, corpus="base7 gen_ids",
                   rule="NLTK English stopwords (minus but/or/so/then/now/again/no/nor/not), "
                        "same leading-space (relaxed if none within 1.5x), nearest log-frequency (top5 random)",
                   placebo_ids=sorted(p["placebo_id"] for p in pairs), pairs=pairs),
              open(out, "w"), ensure_ascii=False, indent=1)
    print(f"저장: {out}")


if __name__ == "__main__":
    main()