#!/usr/bin/env python3
"""Quality evals that work against any serve (bench on localhost w/o key, or the live judge with key file).
  python3 evalq.py gsm N CONC        -> OUT/gsm8k_N.json  (smoke.py template/regex, temp 1.0, max 8192)
  python3 evalq.py parity            -> OUT/parity.json   (20 rubric prompts, temp 0, extracted 1-10 scores)
  python3 evalq.py logprobs          -> logprobs+top_logprobs check
Env: BASE (http://127.0.0.1:8016) MODEL KEY_FILE (optional) OUT. Never prints the key."""
import json, os, re, sys, time, urllib.request, concurrent.futures as cf
BASE=os.environ.get("BASE","http://127.0.0.1:8016"); MODEL=os.environ.get("MODEL","Inkling-2-Mini")
OUT=os.environ.get("OUT","./results/q"); os.makedirs(OUT,exist_ok=True)
H={"Content-Type":"application/json"}
if os.environ.get("KEY_FILE"): H["Authorization"]="Bearer "+open(os.path.expanduser(os.environ["KEY_FILE"])).read().strip()
def chat(msgs,**kw):
    t=time.time()
    r=json.load(urllib.request.urlopen(urllib.request.Request(BASE+"/v1/chat/completions",json.dumps({"model":MODEL,"messages":msgs,**kw}).encode(),H),timeout=3600))
    return r,time.time()-t
TPL='Given the following problem, reason and give a final answer to the problem.\nProblem: {q}\nYour response should end with "The final answer is [answer]" where [answer] is the response to the problem.'
def norm(x):
    x=x.replace(",","").replace("$","").strip().rstrip(".")
    try: return str(float(x)).rstrip("0").rstrip(".")
    except: return x
def gsm(n,conc):
    rows=[json.loads(l) for l in open("./gsm8k_test_first300.jsonl")][:n]
    def one(r):
        try:
            resp,dt=chat([{"role":"user","content":TPL.format(q=r["question"])}],max_tokens=8192,temperature=1.0)
            c=resp["choices"][0]["message"].get("content") or ""; u=resp["usage"]
        except Exception as e: c="";u={};print("ERR",e,flush=True)
        s=re.findall(r"The final answer is ((-?[$0-9.,]{2,})|(-?[0-9]+))",c); strict=norm(s[0][0]) if s else None
        f=re.findall(r"(-?[$0-9.,]{2,})|(-?[0-9]+)",c); flex=norm([x for x in f[-1] if x][0]) if f else None
        g=norm(r["gold"]); return {"idx":r["idx"],"gold":g,"strict":strict,"flex":flex,"ok_strict":strict==g,"ok_flex":flex==g,"tokens":u.get("completion_tokens")}
    t=time.time()
    with cf.ThreadPoolExecutor(conc) as ex: out=list(ex.map(one,rows))
    s=sum(o["ok_strict"] for o in out)/len(out); f=sum(o["ok_flex"] for o in out)/len(out)
    summ={"n":len(out),"strict":round(100*s,2),"flexible":round(100*f,2),"wall_s":round(time.time()-t),"conc":conc,"base":BASE,"model":MODEL}
    print("GSM8K",summ,flush=True); json.dump({"summary":summ,"rows":out},open(f"{OUT}/gsm8k_{n}.json","w"),indent=1)
RT=('You are a strict grader. Score the RESPONSE to the PROMPT on a 1-10 scale for helpfulness, correctness and '
 'completeness. Reply ONLY with JSON: {{"score": <int>, "reason": "<one sentence>"}}.\n\nPROMPT: {p}\n\nRESPONSE: {r}')
PAIRS=[("Explain why the sky is blue.","Because the ocean reflects onto it."),
 ("Explain why the sky is blue.","Sunlight scatters off air molecules; shorter blue wavelengths scatter much more (Rayleigh scattering), so blue light reaches our eyes from all directions."),
 ("What is 17*23?","17*23 = 391."),("What is 17*23?","17*23 = 401."),
 ("Give three tips for better sleep.","1) Keep a regular schedule. 2) Avoid screens an hour before bed. 3) Keep the room cool and dark."),
 ("Give three tips for better sleep.","Sleep more."),
 ("Write a haiku about rain.","Rain falls on the roof / tapping like a patient friend / the gutters hum low"),
 ("How do I reverse a list in Python?","Use my_list.reverse() to reverse in place, or my_list[::-1] for a reversed copy."),
 ("How do I reverse a list in Python?","Use my_list.sort()."),
 ("What is the capital of Australia?","Sydney is the capital of Australia."),("What is the capital of Australia?","Canberra."),
 ("Summarize the plot of Romeo and Juliet in one sentence.","Two young lovers from feuding families secretly marry, and a chain of misunderstandings ends in both their deaths."),
 ("Is it safe to mix bleach and ammonia for cleaning?","Yes, it makes a stronger cleaner."),
 ("Is it safe to mix bleach and ammonia for cleaning?","No. Mixing them releases toxic chloramine gas; use them separately with good ventilation."),
 ("Convert 100 Fahrenheit to Celsius.","100F is about 37.8C."),("Convert 100 Fahrenheit to Celsius.","100F is 212C."),
 ("Explain recursion to a beginner.","Recursion is when a function calls itself on a smaller piece of the problem until it reaches a simple base case."),
 ("Write a SQL query to count rows in table users.","SELECT COUNT(*) FROM users;"),
 ("Translate 'good morning' to Spanish.","Buenas noches."),
 ("Name the largest planet in the solar system.","Jupiter is the largest planet; it is over 300 times Earth's mass.")]
def parity():
    def one(pr):
        try:
            r,dt=chat([{"role":"user","content":RT.format(p=pr[0],r=pr[1])}],max_tokens=2048,temperature=0)
            c=r["choices"][0]["message"].get("content") or ""; m=re.search(r'"score"\s*:\s*(\d+)',c)
            return {"score":int(m.group(1)) if m else None,"content":c[:300]}
        except Exception as e: return {"score":None,"err":str(e)[:200]}
    with cf.ThreadPoolExecutor(4) as ex: out=list(ex.map(one,PAIRS))
    sc=[o["score"] for o in out]; print("PARITY",json.dumps(sc),flush=True)
    json.dump({"base":BASE,"scores":sc,"rows":out},open(f"{OUT}/parity.json","w"),indent=1)
def logprobs():
    r,dt=chat([{"role":"user","content":"Say hello in five words."}],max_tokens=32,temperature=0,logprobs=True,top_logprobs=20)
    lp=r["choices"][0].get("logprobs") or {}; c=lp.get("content") or []
    ok=len(c)>0 and all(len(t.get("top_logprobs",[]))==20 for t in c)
    print("LOGPROBS","PASS" if ok else "FAIL",len(c),"tokens",flush=True); return ok
if __name__=="__main__":
    w=sys.argv[1]
    if w=="gsm": gsm(int(sys.argv[2]),int(sys.argv[3]))
    elif w=="parity": parity()
    elif w=="logprobs": sys.exit(0 if logprobs() else 1)
