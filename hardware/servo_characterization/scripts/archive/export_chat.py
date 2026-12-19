import sys, json, datetime, collections

def iso(ms):
    return datetime.datetime.fromtimestamp(ms/1000, tz=datetime.timezone(datetime.timedelta(hours=8))).isoformat()

events=[]
for line in sys.stdin:
    line=line.strip()
    if not line: continue
    try: events.append(json.loads(line))
    except Exception: pass

sess=None; title=""; model=""; turn=0
messages=[]; tool_counts=collections.Counter()
qa_calls={}; qa_results={}; artifacts={}
first=None; last=None

for e in events:
    t=e.get("type"); tm=e.get("time")
    if tm:
        first = tm if first is None else min(first,tm)
        last = tm if last is None else max(last,tm)
    if t=="session": sess=e
    elif t=="session/title": title=e.get("data",{}).get("title",title)
    elif t=="request/header":
        cfg=e.get("data",{}).get("header",{}).get("config",{})
        model=f'{cfg.get("provider","")}/{cfg.get("model","")}'
    elif t=="turn/start": turn=e.get("data",{}).get("turn",turn)
    elif t=="user/message":
        if e.get("data",{}).get("source",{}).get("kind")=="user":
            txt="".join(p.get("text","") for p in e["data"].get("content",[]) if p.get("type")=="text").strip()
            if txt:
                messages.append({"role":"user","time":iso(tm),"turn":turn,"content":txt})
    elif t=="assistant/message":
        parts=e.get("data",{}).get("message",{}).get("content",[])
        txt="".join(p.get("text","") for p in parts if p.get("type")=="text").strip()
        if txt:
            messages.append({"role":"assistant","time":iso(tm),"turn":e["data"].get("turn"),
                             "step":e["data"].get("step"),"content":txt})
    elif t=="tool/call":
        name=e.get("data",{}).get("name","")
        tool_counts[name]+=1
        if name=="ask_user_question":
            qa_calls[e["data"]["callId"]]={"time":iso(tm),"turn":e["data"].get("turn"),
                                           "step":e["data"].get("step"),"args":e["data"].get("arguments","{}")}
    elif t=="tool/result":
        cid=e.get("data",{}).get("message",{}).get("toolCallId")
        if cid in qa_calls:
            qa_results[cid]="".join(p.get("text","") for p in e["data"]["message"].get("content",[]))
    elif t=="deliverables/presented":
        for f in e.get("data",{}).get("files",[]):
            artifacts[f.get("path","")]=f.get("description","")

clarifications=[]
for cid,info in qa_calls.items():
    try: args=json.loads(info["args"])
    except Exception: args={}
    ans=[]
    if cid in qa_results:
        try: ans=json.loads(qa_results[cid]).get("answers",[])
        except Exception: pass
    qs=[]
    for q in args.get("questions",[]):
        a=next((x for x in ans if x.get("id")==q.get("id")),{})
        qs.append({"id":q.get("id"),"header":q.get("header",""),"question":q.get("question",""),
                   "options":[o.get("label","") for o in q.get("options",[])],
                   "answer":a.get("selected",[]),"custom":a.get("custom","")})
    clarifications.append({"time":info["time"],"turn":info["turn"],"step":info["step"],"questions":qs})

payload={
  "meta":{
    "sessionId": sess.get("id") if sess else "",
    "title": title,
    "createdAt": iso(sess.get("createdAt",0)) if sess and sess.get("createdAt") else "",
    "exportedAt": iso(datetime.datetime.now().timestamp()*1000),
    "cwd": sess.get("cwd") if sess else "",
    "model": model,
    "messageCount": len(messages),
    "userMessages": sum(1 for m in messages if m["role"]=="user"),
    "assistantMessages": sum(1 for m in messages if m["role"]=="assistant"),
    "turns": max((m.get("turn",0) for m in messages), default=0),
    "durationMinutes": round((last-first)/60000,1) if first and last else None,
    "toolActivity": dict(tool_counts.most_common()),
    "note": "由 DSH 会话原始 transcript 导出；包含用户/助手文本、澄清问答和工具调用统计，不含内部推理与工具输出正文。"
  },
  "messages": messages,
  "clarifications": clarifications,
  "artifacts": [{"path":k,"description":v} for k,v in artifacts.items() if k]
}
out="chat_远程机械臂舵机实验_20261213.json"
with open(out,"w",encoding="utf-8") as f:
    json.dump(payload,f,ensure_ascii=False,indent=2)
print("wrote",out,"messages",len(messages),"clarifications",len(clarifications),"artifacts",len(artifacts))
