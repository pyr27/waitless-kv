import json, glob, os, random
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("/data/debora1628/models/R1-Distill-Qwen-1.5B")
BASE="/data/debora1628/h2kv"
rows=[]
for p in sorted(glob.glob(BASE+"/classified_base7/classified_*.jsonl")):
    cls={json.loads(l)["unique_id"]: json.loads(l) for l in open(p)}
    raw={json.loads(l)["unique_id"]: json.loads(l) for l in open(BASE+"/base7/"+os.path.basename(p).replace("classified_",""))}
    for u,c in cls.items():
        if c["type"] in ("collapse","rereason"):
            c["_text_ids"]=raw[u]["gen_ids"]; c["_cell"]=os.path.basename(p)[32:60]; rows.append(c)
random.seed(7)
pick = random.sample([r for r in rows if r["type"]=="rereason"],18) + \
       random.sample([r for r in rows if r["type"]=="collapse"],12)
random.shuffle(pick)
with open(BASE+"/label_sheet.md","w") as f:
    for i,r in enumerate(pick,1):
        ids=r["_text_ids"]
        fe=r.get("first_entry"); ls=r.get("loop_start")
        f.write(f"\n---\n## {i}. {r['_cell']}  {r['unique_id']}\n")
        f.write(f"(분류기 판정은 비공개 — 라벨 후 대조)\n\n")
        if fe is not None:
            s=max(0,fe-80); f.write("**[발췌 A: 중반부]**\n```\n"+tok.decode(ids[s:fe+120])+"\n```\n")
        f.write("**[발췌 B: 끝부분]**\n```\n"+tok.decode(ids[-400:])+"\n```\n")
        f.write("사람 판정:  재추론형 / 붕괴형 / 기타  → \n")
key=[(i,r["type"],r["unique_id"]) for i,r in enumerate(pick,1)]
json.dump(key, open(BASE+"/label_key.json","w"), ensure_ascii=False, indent=1)
print("label_sheet.md 30건, 정답키는 label_key.json (라벨 끝날 때까지 열지 말 것)")
