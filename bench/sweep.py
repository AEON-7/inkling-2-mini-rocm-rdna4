#!/usr/bin/env python3
"""r7 (vLLM PR #70848) bench client (stdlib only). One call = one serve config (one DSpark depth).
Per prompt category: single-stream + concurrency-N net tok/s, TTFT (streamed), and spec-decode
deltas from /metrics (acceptance rate, mean accepted tokens per step, per-position acceptance).
Works against one port (TP=2) or several (2x TP=1 replicas; requests round-robin, metrics summed).
Usage: PORTS=8016 MODEL=Inkling-2-Mini TAG=tp2_d4 python3 sweep.py [categories...]
Env: TEMP (0.6) MAXTOK (384) NPROMPT (8) CONC (8) IGNORE_EOS (1) OUT (./results)
"""
import json, os, re, sys, time, itertools, threading, urllib.request, concurrent.futures as cf
PORTS=[p for p in os.environ.get("PORTS","8016").split(",") if p]
HOST=os.environ.get("HOST","127.0.0.1"); MODEL=os.environ.get("MODEL","Inkling-2-Mini")
KEY=os.environ.get("API_KEY_FILE")  # optional; only needed if serve uses --api-key
HDR={"Content-Type":"application/json"}
if KEY: HDR["Authorization"]="Bearer "+open(KEY).read().strip()
TAG=os.environ.get("TAG","untagged"); TEMP=float(os.environ.get("TEMP","0.6"))
MAXTOK=int(os.environ.get("MAXTOK","384")); NP=int(os.environ.get("NPROMPT","8")); CONC=int(os.environ.get("CONC","8"))
IGN=os.environ.get("IGNORE_EOS","1")=="1"
OUT=os.environ.get("OUT","./results"); os.makedirs(OUT,exist_ok=True)
GSM=os.environ.get("GSM","./gsm8k_test_first300.jsonl")
TPL='Given the following problem, reason and give a final answer to the problem.\nProblem: {q}\nYour response should end with "The final answer is [answer]" where [answer] is the response to the problem.'
def gsm_prompts():
    rows=[json.loads(l) for l in open(GSM)]
    return [TPL.format(q=r["question"]) for r in rows[200:200+16]]  # items 200-215: kept apart from smoke's quality slice usage
CODE=["Write a Python function that parses an ISO-8601 duration like 'P3DT4H5M' into seconds, with tests.",
 "Implement an LRU cache class in Python without functools, with get/put in O(1). Explain briefly.",
 "Write a Bash script that finds the 10 largest files under a directory, skipping .git folders.",
 "Write a Rust function that returns the longest palindromic substring of a &str.",
 "Given a SQL table orders(id, customer_id, total, created_at), write a query for each customer's 3 most recent orders.",
 "Write a TypeScript debounce function with proper generics and a cancel() method.",
 "Refactor this into idiomatic Python and fix the bug: def avg(l):\n  s=0\n  for i in range(1,len(l)): s+=l[i]\n  return s/len(l)",
 "Write a C function that reverses a singly linked list in place and explain its complexity.",
 "Implement binary search over a sorted list of integers in Go, returning the insertion index if absent.",
 "Write a Python asyncio script that fetches 5 URLs concurrently with a timeout and prints status codes."]
RUBRIC_T=("You are a strict grader. Score the RESPONSE to the PROMPT on a 1-10 scale for helpfulness, correctness and "
 "completeness. Reply ONLY with JSON: {{\"score\": <int>, \"reason\": \"<one sentence>\"}}.\n\nPROMPT: {p}\n\nRESPONSE: {r}")
RUB=[("Explain why the sky is blue.","Because the ocean reflects onto it."),
 ("What is 17*23?","17*23 = 391."),
 ("Give three tips for better sleep.","1) Keep a regular schedule. 2) Avoid screens an hour before bed. 3) Keep the room cool and dark."),
 ("Write a haiku about rain.","Rain falls on the roof / tapping like a patient friend / the gutters hum low"),
 ("How do I reverse a list in Python?","Use my_list.reverse() to reverse in place, or my_list[::-1] for a reversed copy."),
 ("What is the capital of Australia?","Sydney is the capital of Australia."),
 ("Summarize the plot of Romeo and Juliet in one sentence.","Two young lovers from feuding families secretly marry, and a chain of misunderstandings ends in both their deaths."),
 ("Is it safe to mix bleach and ammonia for cleaning?","Yes, it makes a stronger cleaner."),
 ("Convert 100 Fahrenheit to Celsius.","100F is about 37.8C."),
 ("Explain recursion to a beginner.","Recursion is when a function calls itself on a smaller piece of the problem until it reaches a simple base case.")]
CHAT=["Write a short story about a lighthouse keeper who finds a message in a bottle.",
 "Write a melancholy poem about the last train of the night.",
 "Plan a cozy rainy-day itinerary in Edinburgh.",
 "Invent a new board game and describe its rules.",
 "Write a dialogue between a dragon and a tax auditor.",
 "Describe the taste of coffee to someone who has never had it.",
 "Write a letter from a time traveler to their younger self.",
 "Pitch three original sci-fi movie ideas in a paragraph each.",
 "What would a city designed by octopuses look like?",
 "Write a bedtime story about a robot who is afraid of the dark."]
CATS={"math":gsm_prompts,"code":lambda:CODE,"judge":lambda:[RUBRIC_T.format(p=p,r=r) for p,r in RUB],"chat":lambda:CHAT}
_rr=itertools.cycle(PORTS); _lk=threading.Lock()
def nextport():
    with _lk: return next(_rr)
def stream_chat(prompt):
    port=nextport()
    body={"model":MODEL,"messages":[{"role":"user","content":prompt}],"max_tokens":MAXTOK,"temperature":TEMP,
          "stream":True,"stream_options":{"include_usage":True}}
    if IGN: body["ignore_eos"]=True
    t0=time.time(); ttft=None; usage={}; txt=[]
    req=urllib.request.Request(f"http://{HOST}:{port}/v1/chat/completions",json.dumps(body).encode(),HDR)
    with urllib.request.urlopen(req,timeout=3600) as r:
        for line in r:
            line=line.decode().strip()
            if not line.startswith("data:"): continue
            d=line[5:].strip()
            if d=="[DONE]": break
            j=json.loads(d)
            if j.get("usage"): usage=j["usage"]
            for c in j.get("choices",[]):
                dl=c.get("delta",{}); piece=(dl.get("content") or "")+(dl.get("reasoning_content") or dl.get("reasoning") or "")
                if piece:
                    if ttft is None: ttft=time.time()-t0
                    txt.append(piece)
    dt=time.time()-t0; n=usage.get("completion_tokens",0)
    return {"tokens":n,"wall":dt,"ttft":ttft,"decode_tok_s":(n-1)/(dt-ttft) if ttft and n>1 and dt>ttft else None,"text":"".join(txt)}
def metrics():
    agg={}
    for p in PORTS:
        txt=urllib.request.urlopen(f"http://{HOST}:{p}/metrics",timeout=30).read().decode()
        for l in txt.splitlines():
            if l.startswith("vllm:spec_decode") and not l.startswith("#"):
                name,val=l.rsplit(" ",1)
                m=re.search(r'position="(\d+)"',name)
                key=name.split("{")[0]+(f"[{m.group(1)}]" if m else "")
                agg[key]=agg.get(key,0.0)+float(val)
    return agg
def spec_summary(m0,m1):
    d={k:m1[k]-m0.get(k,0) for k in m1}
    g=lambda s: d.get(f"vllm:spec_decode_{s}_total",d.get(f"vllm:spec_decode_{s}",0))
    drafts,dtok,acc=g("num_drafts"),g("num_draft_tokens"),g("num_accepted_tokens")
    pos={k:v/drafts for k,v in d.items() if "per_pos" in k and "_created" not in k and drafts} if drafts else {}
    return {"drafts":drafts,"draft_tokens":dtok,"accepted":acc,
            "acceptance_rate":round(acc/dtok,4) if dtok else None,
            "accepted_tokens_per_step":round(1+acc/drafts,3) if drafts else None,  # incl. bonus token
            "per_pos_acceptance":{k:round(v,3) for k,v in sorted(pos.items())}}
def run_cat(cat):
    ps=CATS[cat]()[:NP]; res={"category":cat}
    stream_chat(ps[0][:200])  # warm
    m0=metrics(); t=time.time(); single=[stream_chat(p) for p in ps]; wall=time.time()-t; m1=metrics()
    toks=sum(r["tokens"] for r in single)
    res["single"]={"net_tok_s":round(toks/wall,2),"mean_decode_tok_s":round(sum(r["decode_tok_s"] or 0 for r in single)/len(single),2),
                   "ttft_ms_mean":round(1000*sum(r["ttft"] or 0 for r in single)/len(single),1),"spec":spec_summary(m0,m1)}
    cps=(ps*((CONC*2)//len(ps)+1))[:CONC*2]  # 2 waves at concurrency CONC
    m0=metrics(); t=time.time()
    with cf.ThreadPoolExecutor(CONC) as ex: conc=list(ex.map(stream_chat,cps))
    wall=time.time()-t; m1=metrics(); toks=sum(r["tokens"] for r in conc)
    tt=sorted(r["ttft"] or 0 for r in conc)
    res[f"conc{CONC}"]={"net_tok_s":round(toks/wall,2),"per_stream_tok_s":round(sum(r["tokens"]/r["wall"] for r in conc)/len(conc),2),
                        "ttft_ms_p50":round(1000*tt[len(tt)//2],1),"ttft_ms_p90":round(1000*tt[int(len(tt)*0.9)],1),"spec":spec_summary(m0,m1)}
    res["samples"]=[r["text"][:400] for r in single[:2]]
    print("CELL",TAG,cat,json.dumps({k:v for k,v in res.items() if k!="samples"}),flush=True)
    return res
if __name__=="__main__":
    cats=sys.argv[1:] or list(CATS)
    out={"tag":TAG,"ports":PORTS,"model":MODEL,"temp":TEMP,"max_tokens":MAXTOK,"nprompt":NP,"conc":CONC,"ignore_eos":IGN,
         "ts":time.strftime("%Y-%m-%d %H:%M:%S %Z"),"cells":[run_cat(c) for c in cats]}
    json.dump(out,open(f"{OUT}/sweep_{TAG}.json","w"),indent=1); print("WROTE",f"{OUT}/sweep_{TAG}.json")
