"""Evaluate frozen, provisional headline and pair references against local outputs."""
import csv
import hashlib
import json
import math
import re
import statistics as st
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from scipy.optimize import linear_sum_assignment
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
WORK = ROOT / "scratch/entity_run"
DOCS = ROOT / "docs"
models = ["en_core_web_sm","en_core_web_md","gliner"]
def load(name):
    return json.loads((WORK / (name+".json")).read_text(encoding="utf8"))

articles, sample, pairs = map(load, ["articles","sample","pairs"])
refs = json.loads((HERE/"headline_reference.json").read_text(encoding="utf8"))
with (HERE/"pair_reference.csv").open() as f:
    judgments = {(r["source"],r["candidate"]):r["relationship"] for r in csv.DictReader(f)}
metrics, review, failures = [], [], []
def record(test,model,group,metric,value,n):
    metrics.append(dict(test=test,model=model,group=group,metric=metric,value=value,n=n))
def write(name, rows):
    fields = dict.fromkeys(k for r in rows for k in r)
    with (DOCS/f"event_entity_{name}.csv").open("w",newline="",encoding="utf-8-sig") as f:
        w = csv.DictWriter(f,fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

def norm(s):
    return " ".join(re.findall(r"\w+",unicodedata.normalize("NFKC",s).casefold()))
native = {"PERSON":"person","ORG":"organization","GPE":"location","LOC":"location",
          "FAC":"location","DATE":"date","PRODUCT":"product","EVENT":"event","WORK_OF_ART":"work"}
families = {"political party":"organization","company":"organization","sports team":"organization",
            "tournament":"event"}
def family(t):
    t = native.get(t,t)
    return families.get(t,t)
def unique(ents):
    seen = set()
    result = []
    for e in ents:
        if norm(e[3]) not in seen:
            seen.add(norm(e[3]))
            result.append(e)
    return result
def match(gold,pred,partial=False):
    if not gold or not pred:
        return []
    weights = np.zeros((len(gold),len(pred)))
    for i,(a,b,*_) in enumerate(gold):
        for j,(c,d,*_) in enumerate(pred):
            if (a,b)==(c,d):
                weights[i,j]=1000.01
            elif partial and min(b,d)>max(a,c):
                weights[i,j]=1000+(min(b,d)-max(a,c))/(max(b,d)-min(a,c))/100
    x,y=linear_sum_assignment(weights,maximize=True)
    return [(i,j) for i,j in zip(x,y) if weights[i,j]>0]

indian_people = set("Goyal|Ramniwas Rawat|Nirmala Sitharaman|Morarji Desai|Salman Khan|Niranjan Hiranandani|Nitin Jairam Gadkari|Vikas Thakre|Ram Madhvani|Richie Mehta|Karishma Trehan|Bishen Singh Bedi|Bhanu Chopra|Diya Kumari|Modi|Atlee".split("|"))
indian_places = set("Delhi|Nagpur|Ayodhya|Dharamshala|Andhra Pradesh|Osian|Rajasthan|Srinagar|Gujarat".split("|"))
baseline = load("baseline_headline")["pred"]
for model in ["identifier_terms",*models]:
    predictions = {} if model=="identifier_terms" else load(model+"_headline")
    totals = defaultdict(Counter)
    for key,ref in refs.items():
        title = articles[key]["title"]
        gold = ref["entities"]
        if model=="identifier_terms":
            pred=[]
            for word in baseline[key]["terms"]+baseline[key]["identifiers"]:
                m=re.search(r"(?<!\w)"+re.escape(word)+r"(?!\w)",title,re.I)
                if m: pred.append([*m.span(),"term",m[0]])
        else:
            pred=predictions[key]["entities"]
        review.append(dict(kind="headline",source=key,headline=title,section=articles[key]["section"],
                      model=model,reference=json.dumps(gold,ensure_ascii=False),event=ref["event"],
                      extracted=json.dumps(pred,ensure_ascii=False),status="provisional"))
        pred=unique(pred)
        aligned=match(gold,pred)
        if model!="identifier_terms":
            for i,j in aligned:
                if family(gold[i][2])!=family(pred[j][2]):
                    failures.append(dict(source=key,headline=title,model=model,issue="type differs on exact span",
                                         reference=gold[i][3]+" / "+gold[i][2],actual=pred[j][3]+" / "+pred[j][2]))
        covered={i for i,j in aligned}
        for i,e in enumerate(gold):
            bucket="reference type/"+e[2]
            totals[bucket]["gold"]+=1
            totals[bucket]["exact"]+=int(i in covered)
            if i not in covered:
                failures.append(dict(source=key,headline=title,model=model,issue="missing exact salient span",
                                     reference=e[3],actual=" | ".join(p[3] for p in pred)))
            for bucket,yes in [("Indian personal names",e[3] in indian_people),
                               ("Indian subnational locations",e[3] in indian_places),
                               ("acronyms",e[2]=="acronym" or e[3].isupper())]:
                if yes:
                    totals[bucket]["gold"]+=1
                    totals[bucket]["exact"]+=int(i in covered)
        for j,p in enumerate(pred):
            if not any(b==j for _,b in aligned):
                failures.append(dict(source=key,headline=title,model=model,issue="outside salient exact reference",
                                     reference=" | ".join(e[3] for e in gold),actual=p[3]))
        for group in ["all salient", "shared native", "section/"+articles[key]["section"]]:
            g,p=gold,pred
            if group=="shared native":
                if model=="identifier_terms":continue
                allowed={"person","organization","location","date","event","product"}
                g=[e for e in gold if family(e[2]) in allowed]
                p=[e for e in pred if family(e[2]) in allowed]
            t=totals[group]
            hits=match(g,p)
            t.update(gold=len(g),pred=len(p),exact=len(hits),partial=len(match(g,p,True)),
                     typed=sum(family(g[i][2])==family(p[j][2]) for i,j in hits))
    for group,t in totals.items():
        g,p=t["gold"],t["pred"]
        if g: record("entities",model,group,"exact_recall",t["exact"]/g,g)
        if "pred" in t:
            for scope in ["exact","partial"]:
                hits=t[scope]
                if p:record("entities",model,group,scope+"_precision",hits/p,p)
                if g+p:record("entities",model,group,scope+"_f1",2*hits/(g+p),g+p)
                if scope=="partial" and g:record("entities",model,group,"partial_recall",hits/g,g)
            if model!="identifier_terms" and t["exact"]:
                record("entities",model,group,"type_accuracy_on_exact",t["typed"]/t["exact"],t["exact"])

features = {}
for model in models:
    features[model] = load(model+"_lead") | load(model+"_candidate")
    short=load(model+"_headline")
    for scope,features_by_id in [("headline",short),("lead",features[model])]:
        hits=0
        count=0
        for key,ref in refs.items():
            # Only annotated mentions inside the headline can contribute.
            pred=[e for e in features_by_id[key]["entities"] if e[1]<=len(articles[key]["title"])]
            hits+=len(match(ref["entities"],unique(pred)))
            count+=len(ref["entities"])
        record("context",model,scope,"headline_exact_recall",hits/count,count)
    full=load(model+"_full")
    record("cost",model,"full_body","articles_per_second",full["n"]/full["seconds"],full["n"])
    record("cost",model,"full_body","peak_rss",full["peak_rss"],full["n"])
    stats=load(model+"_stats")
    for scope in ["headline","lead","body","candidate"]:
        s=stats[scope]
        record("cost",model,scope,"articles_per_second",s["n"]/s["seconds"],s["n"])
        record("cost",model,scope,"ms_per_article",1000*s["seconds"]/s["n"],s["n"])
        record("cost",model,scope,"json_bytes_per_article",s["json_bytes"]/s["n"],s["n"])
    for k in ["load_s","peak_rss","bytes"]:
        record("cost",model,"process",k,stats[k],1)
for model in ["identifier_terms",*models]:
    specialty=load("challenge")
    outputs={} if model=="identifier_terms" else load(model+"_challenge")
    for key,row in specialty.items():
        ents=outputs[key]["entities"] if outputs else [[None,None,"term",w] for w in row["baseline"]["terms"]]
        review.append(dict(kind="challenge",source=key,headline=row["title"],model=model,
                           reference=json.dumps(row["reference"]),extracted=json.dumps(ents),status="provisional"))
        for span,typ in row["reference"]:
            hits=[e for e in ents if norm(e[3])==norm(span)]
            record("challenge",model,key,typ+"/"+span,int(bool(hits)),1)
            if not hits:
                failures.append(dict(source=key,headline=row["title"],model=model,issue="missing challenge anchor",
                                     reference=span,actual=" | ".join(e[3] for e in ents)))
for scope in ["headline","lead","body"]:
    s=load("baseline_"+scope)
    record("cost","identifier_terms",scope,"articles_per_second",len(sample)/s["seconds"],len(sample))

grades={"development":3,"same_event":3,"related_background":2,"possible_near_duplicate":0}
def pack(key,model):
    doc=features[model][key]
    ling=features["en_core_web_sm"][key] if model=="gliner" else doc
    roles=defaultdict(set)
    for _,_,typ,word in doc["entities"]:
        roles[family(typ)].add(norm(word))
    actors=roles["person"]|roles["organization"]|roles["product"]|roles["event"]
    actions={norm(x) for x in ling["actions"]}-{"be","do","have","say","get"}
    phrases={norm(x) for x in ling["phrases"] if len(norm(x).split())>=2}
    return actors,roles["location"],actions,roles["date"],phrases
def signal(left,right):
    # Require two independent kinds of evidence. Publication recency, identifiers
    # and lexical retrieval scores already contribute to the production baseline.
    actor,place,verb,date,phrase=[bool(a&b) for a,b in zip(left,right)]
    anchor=actor or place
    return (0.55*verb+0.25*date+0.20*phrase)*anchor
groups=defaultdict(list)
lookup={}
for r in pairs:
    key,c=r["source"],r["candidate"]
    rel=judgments.get((key,c),"unjudged")
    split="dev" if int(hashlib.sha256(key.encode()).hexdigest(),16)%3==0 else "held"
    item=dict(kind="pair",source=key,headline=articles[key]["title"],section=articles[key]["section"],
              candidate=c,candidate_headline=articles[c]["title"],reference=rel,grade=grades.get(rel,0),
              status="provisional" if rel!="unjudged" else rel,split=split,**{k:r[k] for k in ("rank","score","tier")})
    if rel in {"uncertain","unjudged"}:item["grade"]=None
    review.append(item)
    lookup[key,c]=item
    if r["rank"]:groups[key].append(item)
for model in models:
    cache={k:pack(k,model) for k in articles}
    start=time.perf_counter()
    for _ in range(100):
        for (key,c),r in lookup.items():
            r[model+"_signal"]=signal(cache[key],cache[c])
    record("cost",model,"stored","microseconds_per_pair",(time.perf_counter()-start)*1e6/(100*len(pairs)),100*len(pairs))

def dcg(rows):
    return sum((2**r["grade"]-1)/math.log2(i+2) for i,r in enumerate(rows[:2]))
for model in ["A_live","B_identifier",*models]:
    for w in ([0] if model in {"A_live","B_identifier"} else [.1,.2,.3]):
        results=defaultdict(lambda:defaultdict(list))
        for key,rows in groups.items():
            if len(rows)<2 or any(r["grade"] is None for r in rows):continue
            def score(r):
                return r["score"]*(1+w*r.get(model+"_signal",0))
            ordered=sorted(rows,key=lambda r:(r["tier"]=="broader_topic",-score(r),r["rank"]))
            for idx,r in enumerate(ordered):
                r[f"{model}_{w}_rank"]=idx+1
                if model not in {"A_live","B_identifier"}:
                    r[f"{model}_{w}_score"]=round(score(r),6)
            if model=="gliner" and w==.1 and rows[0]["split"]=="held" and dcg(ordered)<dcg(rows):
                for rank,(before,after) in enumerate(zip(rows[:2],ordered[:2]),1):
                    if before["candidate"]!=after["candidate"]:
                        failures.append(dict(source=key,headline=articles[key]["title"],model="gliner_0.1",
                                             issue=f"held source DCG loss, changed rank {rank}",
                                             reference=before["candidate"]+" / "+before["reference"],
                                             actual=after["candidate"]+" / "+after["reference"]))
            ideal=dcg(sorted(rows,key=lambda r:-r["grade"]))
            for group in [rows[0]["split"],rows[0]["split"]+"/"+articles[key]["section"]]:
                out=results[group]
                out["P@2"].append(sum(r["grade"]>=2 for r in ordered[:2])/2)
                if ideal:out["NDCG@2"].append(dcg(ordered)/ideal)
                out["wrong_event@2"].append(sum(r["grade"]==0 for r in ordered[:2])/2)
                for label in ["same_event","development","related_background"]:
                    out[label+"@2"].append(sum(r["reference"]==label for r in ordered[:2]))
                out["regressed_sources"].append(int(dcg(ordered)<dcg(rows)))
                out["improved_sources"].append(int(dcg(ordered)>dcg(rows)))
        for group,out in results.items():
            for measure,values in out.items():
                record("ranking",model+"_"+str(w),group,measure,st.mean(values),len(values))
write("metrics",metrics)
write("manual_review",review+load("copy_controls"))
write("failure_examples",failures)
