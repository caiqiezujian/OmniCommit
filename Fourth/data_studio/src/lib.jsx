import React, {useEffect, useRef, useState} from "react";
import {Check, ChevronDown, CircleAlert, Inbox, LoaderCircle, X} from "lucide-react";

const token = new URLSearchParams(location.hash.slice(1)).get("key");
if (token) {
  sessionStorage.setItem("studio-key", token);
  history.replaceState(null, "", location.pathname + location.search);
}

export async function request(url, opts={}, binary=false) {
  const res = await fetch("/api/" + url, {
    ...opts,
    headers: {"X-Studio-Key": sessionStorage.getItem("studio-key") || "", "X-Studio": "1",
              ...(opts.body ? {"Content-Type":"application/json"} : {})},
  });
  if (!res.ok) {
    if (res.status === 403) throw new Error("请使用服务器启动日志中包含访问密钥的完整链接打开。");
    const body = await res.json().catch(()=>({}));
    throw new Error(typeof body.detail === "string" ? body.detail : "请求失败 · " + res.status);
  }
  return binary ? res : res.json();
}

export async function download(src, errorList=false) {
  const response = await request(src + "/export?errors=" + errorList, {}, true);
  await saveDownload(response, src + (errorList ? "_invalid" : "_reviews") + ".jsonl");
}

export async function saveDownload(response, filename) {
  const anchor = document.createElement("a");
  anchor.href = URL.createObjectURL(await response.blob());
  anchor.download = filename;
  anchor.click();
  setTimeout(()=>URL.revokeObjectURL(anchor.href), 3000);
}

export const emptyFilters = {q:"", grade:"", flags:"", lang:"", status:"", audit:"", edge:"", zero:""};
export const outcomes = {new:"全部重标", partial:"局部回退", recovered_cuts:"旧区间重建",
  original:"保留原标注", pending:"待复核", file:"时间戳清单"};
export const events = {switch_deferred:"换语种等待", short_deferred:"短语等待",
  speaker_change:"切换标记", annotation_end:"标注结束", audio_end:"音频结束"};
export const origins = {qwen_new:"Qwen 新时间", ctc_new:"MMS 新时间", original_span:"旧 span",
  original_segment:"旧父段"};
export const modes = {clip:"拼接帧", donor:"分轨", hint:"标注扩窗", bounded:"收窄",
  sequential:"顺序补位", whole:"整条", joint:"整条补救"};
export const labels = {ok:"正常",early:"过早",late:"过晚",split:"切分问题",text:"正文有误",
  punct:"标点有误",cut:"语音截断",extra:"多出文字",language:"语种有误",speaker:"说话人有误",
  overlap:"交叠问题",noise:"噪音干扰",uncertain:"无法判断",other:"其他问题"};
export const issueFilters = {multi:"多语种", mono:"单语种", speaker:"多说话人",overlap:"交叠线索",
  brief:"切换段 ≤ 1 秒",gap:"语种间隔 > 1 秒",long:"短语 > 3 秒",tiny:"短语 < 240 ms",
  ctc:"MMS / CTC", crossed:"校正跨秒",unseen:"未标记",reviewed:"已标记",problem:"有问题"};
export const fmt = n=>(n||0).toLocaleString("en-US");
export const nameOf = path=>(path||"").split(/[\\/]/).pop();
export const s = (n,digits=2)=>((n||0)/1000).toFixed(digits);
export function time(ms, digits=2) {
  let value = Math.max(0,Math.round((ms||0) * 10 ** digits / 1000));
  const seconds = Math.floor(value / (10 ** digits));
  return String(Math.floor(seconds/60)).padStart(2,"0") + ":" + String(seconds%60).padStart(2,"0")
    + (digits ? "."+String(value%(10**digits)).padStart(digits,"0") : "");
}
export const range = p=>time(p.start,3)+" – "+time(p.end,3);
export const clamp = (n,a,b)=>Math.max(a,Math.min(b,n));
export const activeAt = (items,pos)=>items.findLast?.(t=>t.start<=pos && t.end>pos)
  ?? items.filter(t=>t.start<=pos && t.end>pos).pop();
const colors={zh:"purple",en:"teal",ja:"pink",ko:"blue",es:"amber",de:"pink",ru:"blue",
  ar:"amber",th:"teal",fr:"blue",pt:"amber",it:"teal","?":"grey"};
export const tint=lang=>colors[lang]||"purple";
export const routeOf = str=>str.split(">").filter((_,i,arr)=>i<3);
export const labelAt=(key)=>key==="record"?"整条录音":key==="edge:head"?"录音开头":key==="edge:tail"?"录音末尾":
  ({current:"当前短语",before:"原短语",turn:"第",audit:"审听点",zero:"零间隔切点"}[key.split(":")[0]]
  +" "+key.split(":")[1]+(key.startsWith("turn:")?" 轮":""));

export function Lang({lang}) {
  return <span className={"lang tint "+tint(lang)}>{lang?.toUpperCase()||"—"}</span>;
}
export function Icon({icon:Glyph,label,active=false,className="",size=17,...props}) {
  return <button type="button" aria-label={label} title={label}
    className={`icon ${active?"on":""} ${className}`} {...props}><Glyph size={size}/></button>;
}
export function Select({value,onChange,items,label,className="",icon:Glyph}) {
  return <label className={"select " + className}>
    {Glyph&&<Glyph size={15}/>}
    <select aria-label={label} value={value} onChange={e=>onChange(e.target.value)}>
      {Object.entries(items).map(([key, title])=><option key={key} value={key}>{title}</option>)}
    </select><ChevronDown size={13}/>
  </label>;
}
export function Notice({error,loading,children,action}) {
  const Glyph=error?CircleAlert:loading?LoaderCircle:Inbox;
  return <div className={"notice"+(error?" danger":"")} role="status">
    <Glyph className={loading&&!error?"spin":""} size={24}/><div>{error||children}</div>{action}
  </div>;
}
export function Dialog({title,close,children,className=""}) {
  const ref = useRef(null);
  useEffect(()=>{
    const el=ref.current;
    el.showModal();
    return ()=>el.close();
  },[]);
  return <dialog className={"dialog "+className} ref={ref} onCancel={e=>{e.preventDefault();close()}}
    onClick={e=>e.target===ref.current&&close()} aria-label={title}>
    <div>
      <header><h2>{title}</h2><Icon icon={X} label="关闭" onClick={close}/></header>
      {children}
    </div>
  </dialog>;
}
export function useResource(path, revision=0) {
  const [data,setData]=useState({});
  useEffect(()=>{
    if (!path) return;
    const c = new AbortController();
    request(path,{signal:c.signal}).then(result=>{if(!c.signal.aborted)setData({path,result})})
      .catch(e=>{if(!c.signal.aborted)setData({path,error:e.message})});
    return ()=>c.abort();
  },[path,revision]);
  return data.path===path ? data : {};
}
export function Tag({label}) {
  return <span className={"tag "+(label==="ok"?"green":"orange")}>
    {label==="ok"?<Check size={12}/>:<CircleAlert size={12}/>}{labels[label]}
  </span>;
}
