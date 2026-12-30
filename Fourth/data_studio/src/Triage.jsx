import React, {useEffect, useRef, useState} from "react";
import {ArrowLeft, ArrowRight, AudioLines, CheckCircle2, ChevronLeft, ChevronRight,
  CircleHelp, CircleMinus, Headphones, List, Pause, Play, Scissors, Search, Shuffle, X} from "lucide-react";
import {fmt, Icon, Lang, nameOf, Notice, range, s, Select, time, useResource} from "./lib";
import {useAudio} from "./audio";
import {Wave} from "./Timeline";

const categories = {
  usable:["可用",CheckCircle2],
  filtered:["已过滤",CircleMinus],
  review:["待复核",CircleHelp],
};

function Reasons({decision,listen,ready}){
  const {head,tail,second,zero,explanation,trim}=decision;
  const segment=zero?.cut_ms!=null ? ["切换处",zero.cut_ms-2000,zero.cut_ms+2000] :
    head?.end_ms>head?.start_ms ? ["开头",head.start_ms,head.end_ms] :
      tail?.end_ms>tail?.start_ms ? ["末尾",tail.start_ms,tail.end_ms] : null;
  return <>
    <div className="tr-reason">
      <b>{trim?"去尾后可用":categories[decision.bucket][0]}</b>
      <span>{explanation}</span>
      {segment&&<button disabled={!ready} onClick={()=>listen(segment[1],segment[2])}>
        <Headphones size={14}/>听{segment[0]}</button>}
    </div>
    {(head||tail||second?.blocks)&&<details className="tr-evidence">
      <summary>查看识别文本</summary>
      {[["开头",head],["末尾",tail],["末尾复跑",second]].map(([name,edge])=>
        edge&&(edge.ref||edge.blocks)&&<section key={name}>
          <button className="textbutton" disabled={!ready||!(edge.end_ms>edge.start_ms)}
            onClick={()=>listen(edge.start_ms,edge.end_ms)}><Play size={13}/>{name}</button>
          <span>原标注</span><p dir="auto">{edge.ref||edge.blocks.join("")}</p>
          <span>识别</span><p dir="auto">{edge.text||"无转录"}</p>
        </section>)}
    </details>}
  </>;
}

function Listening({rec,src,speed,setSpeed}){
  const {triage:decision,current,length:ms}=rec;
  const {trim}=decision;
  const end=trim?.keep_audio_ms[1]??ms;
  const track=rec.tracks.find(t=>t.key===rec.primary)||rec.tracks[0];
  const audio=useAudio(src+"/item/"+rec.id,track,ms,speed,1);
  const {buffer,playing,pos,error,play,stop}=audio;
  const [selected,setSelected]=useState(null);
  const scroll=useRef();
  const focus=playing?current.find(p=>p.start<=pos&&p.end>pos)?.id:selected;
  useEffect(()=>{
    const node=scroll.current?.querySelector('[data-row="'+focus+'"]');
    if(!node)return;
    const view=scroll.current.getBoundingClientRect(), line=node.getBoundingClientRect();
    if(line.top<view.top||line.bottom>view.bottom)
      node.scrollIntoView({block:"nearest"});
  },[focus]);

  // Default playback cannot run past the proposed training cutoff. The shaded
  // tail and the original source remain independently available for comparison.
  function listen(start,finish,id=null){
    setSelected(id);
    play(start,finish);
  }
  function toggle(){
    if(playing)return stop();
    setSelected(null);
    play(0,end,pos>=end-0.5?0:pos);
  }
  useEffect(()=>{
    function key(e){
      if(e.code!=="Space"||e.repeat||e.ctrlKey||e.altKey||e.metaKey||
          /INPUT|SELECT|TEXTAREA|BUTTON|SUMMARY/.test(e.target.tagName))return;
      e.preventDefault();toggle();
    }
    window.addEventListener("keydown",key);
    return ()=>window.removeEventListener("keydown",key);
  });
  return <>
    <section className="panel tr-player">
      <Reasons decision={decision} listen={listen} ready={!!buffer}/>
      <div className="tr-controls">
        <button type="button" className="play" disabled={!buffer}
          title="播放或暂停 (Space)" aria-label={playing?"暂停":"播放"} onClick={toggle}>
          {playing?<Pause size={18} fill="currentColor"/>:<Play size={18} fill="currentColor"/>}
        </button>
        <div className="tr-wave">
          <button aria-label="定位播放位置" disabled={!buffer} onClick={e=>{
            const box=e.currentTarget.getBoundingClientRect();
            const p=e.detail?(e.clientX-box.left)/box.width*ms:0;
            setSelected(null);
            if(playing)play(p,p>=end?ms:end);
            else audio.seek(p);
          }}>
            {buffer&&<Wave buf={buffer} ms={ms}/>}
            {trim&&<span className="tr-removed" style={{left:end/ms*100+"%"}}/>}
            <span className="tr-playhead" style={{left:pos/ms*100+"%"}}/>
          </button>
          <div><strong>{time(pos)}</strong>{!buffer&&!error&&"读取音频…"}<span>{time(ms)}</span></div>
        </div>
        <Select label="播放倍速" value={speed} onChange={v=>setSpeed(+v)}
          items={{"0.5":"0.5×","0.75":"0.75×",1:"1.0×","1.25":"1.25×","1.5":"1.5×",2:"2.0×"}}/>
      </div>
      {error&&<div className="warning">{error}</div>}
      {trim&&<div className="tr-cut">
        <span><Scissors size={15}/>保留 0 – {s(end,3)} 秒</span>
        <button className="light" disabled={!buffer} onClick={()=>listen(0,end)}>听保留部分</button>
        <button className="light" disabled={!buffer||end>=ms} onClick={()=>listen(end,ms)}>听去掉部分</button>
        <p dir="auto">{trim.remove_text}</p>
      </div>}
    </section>
    <section className="panel tr-transcript">
      <header><h2>切分文本</h2><span className="total">{current.length} 段</span>
        <span className="grow"/><small className="muted">点击任意一段试听</small></header>
      <div ref={scroll} className="tr-lines">
        {!current.length&&<Notice>没有切分文本</Notice>}
        {current.map(p=>{
          const removed=trim&&p.parent>trim.keep_blocks;
          const active=p.id===focus;
          return <button key={p.id} data-row={p.id} title={range(p)} disabled={!buffer}
            className={(active?"active ":"")+(removed?"removed":"")}
            onClick={()=>listen(p.start,p.end,p.id)}>
            {active&&playing?<AudioLines size={16}/>:<Play size={13}/>}
            <span className="tr-time">{s(p.start)} – {s(p.end)}</span>
            <Lang lang={p.lang}/>
            <span className="tr-speaker">{p.speaker}</span>
            <span dir="auto" className="tr-text">{p.text}</span>
            {removed&&<small>去掉</small>}
          </button>;
        })}
      </div>
    </section>
  </>;
}

export function Triage({info,children}){
  const {triage, key:src}=info;
  const [bucket,setBucket]=useState("usable");
  const [trimmed,setTrimmed]=useState(false);
  const [query,setQuery]=useState("");
  const [q,setQ]=useState("");
  const [page,setPage]=useState({});
  const [selected,setSelected]=useState(null);
  const [open,setOpen]=useState(false);
  const [detail,setDetail]=useState(false);
  const [speed,setSpeed]=useState(1);
  const [tick,setTick]=useState(0);
  const records=useRef();
  const overview=useResource(!info.done?src+"/overview":null,tick);
  const status=overview.result||info;
  useEffect(()=>{
    if(status.done||status.error||overview.error)return;
    const timer=setTimeout(()=>setTick(v=>v+1),2200);
    return ()=>clearTimeout(timer);
  },[status,overview.error]);
  function reset(){
    setSelected(null);setPage({});
  }
  function change(key){
    setBucket(key);setTrimmed(false);setQuery("");setQ("");setOpen(false);reset();
  }
  useEffect(()=>{
    if(query===q)return;
    const timer=setTimeout(()=>{setQ(query.trim());reset()},300);
    return ()=>clearTimeout(timer);
  },[query,q]);
  const params=new URLSearchParams({bucket,q,...page});
  if(trimmed)params.set("trimmed","true");
  const list=useResource(src+"/list?"+params,status.counts?.rows);
  const rows=list.result?.rows||[];
  const ix=selected??(page.reverse?rows.length-1:0);
  const active=rows[ix]?.id;
  const item=useResource(active?src+"/item/"+active:null);
  const rec=item.result;
  const earlier=list.result?.earlier;
  const later=list.result?.later;
  const prev=ix>0||earlier, next=ix<rows.length-1||later;
  function go(reverse){
    if(!(reverse?earlier:later)||!rows.length)return;
    setSelected(null);
    setPage({cursor:rows[reverse?0:rows.length-1].id,reverse});
  }
  function navigate(d){
    if(rows[ix+d])setSelected(ix+d);
    else go(d===-1);
  }
  useEffect(()=>{
    records.current?.querySelector(".active")?.scrollIntoView({block:"nearest"});
  },[active,detail]);
  useEffect(()=>{
    if(detail)return;
    function key(e){
      if(e.key==="Escape")setOpen(false);
      if(e.altKey||e.ctrlKey||e.metaKey||e.repeat||/INPUT|TEXTAREA|SELECT/.test(e.target.tagName))return;
      if(e.key.toLowerCase()==="a")navigate(-1);
      if(e.key.toLowerCase()==="d")navigate(1);
    }
    window.addEventListener("keydown",key);
    return ()=>window.removeEventListener("keydown",key);
  });
  if(detail)return children(active,()=>setDetail(false));
  const loading=!list.result||!!active&&!rec||!status.done&&!rows.length;
  return <div className="app triage">
    <header className="tr-top">
      <div className="identity"><img src="/static/mark.svg" width="34" height="34" alt=""/>
        <div>OmniCommit<small>DATA STUDIO</small></div></div>
      <nav aria-label="录音分类">
        {Object.entries(categories).map(([key,[label,Glyph]])=>
          <button key={key} className={"tr-"+key} aria-pressed={bucket===key}
            aria-label={label} onClick={()=>change(key)}>
            <Glyph size={17}/><strong>{label}</strong><span>{fmt(triage.counts[key])}</span>
          </button>)}
      </nav>
      <span className="grow"/>
      <span className="tr-total">共 {fmt(triage.total)} 条</span>
      <button className="light" onClick={()=>setDetail(true)}>详细模式</button>
    </header>
    {status.error||overview.error?<div className="warning">{status.error||overview.error}</div>:
      !status.done&&<div className="warning">索引建立中，已读取 {fmt(status.counts?.rows)} 条</div>}
    <div className={"workspace tr-"+bucket+(open?" open":"")}>
      {open&&<button className="backdrop" aria-label="关闭列表" onClick={()=>setOpen(false)}/>}
      <aside className="library">
        <div className="library-controls">
          <div className="lib-head">
            <h2>{categories[bucket][0]}录音</h2><span className="grow"/>
            {bucket==="usable"&&triage.trimmed>0&&<label className="tr-only">
              <input type="checkbox" checked={trimmed} onChange={e=>{setTrimmed(e.target.checked);reset()}}/>
              仅看去尾 <span>{fmt(triage.trimmed)}</span>
            </label>}
            <Icon icon={X} label="收起列表" className="mobile-only" onClick={()=>setOpen(false)}/>
          </div>
          <label className="search"><Search size={15}/>
            <input type="search" value={query} aria-label="搜索录音" placeholder="搜索行号或文件名"
              onChange={e=>setQuery(e.target.value)}/></label>
        </div>
        <div className="records" ref={records}>
          {rows.map((r,i)=><button key={r.id} className={"record"+(active===r.id?" active":"")}
            aria-current={active===r.id||undefined} title={r.path} onClick={()=>{setSelected(i);setOpen(false)}}>
            <div className="entry-head"><span className="rid">#{r.id}</span>
              <small>{r.langs?.split(">").slice(0,3).join(" → ").toUpperCase()}</small>
              {!!r.trimmed&&<Scissors size={14} aria-label="去尾"/>}
              <span className="grow"/><span className="duration">{time(r.duration,0)}</span>
            </div>
            <div className="entry-title" dir="auto">{r.preview||nameOf(r.path)}</div>
          </button>)}
          {!rows.length&&<Notice loading={loading} error={list.error}>{loading?"读取中…":"没有匹配的录音"}</Notice>}
        </div>
        <footer className="lib-pager">
          <Icon icon={ChevronLeft} label="上一组" disabled={!earlier} onClick={()=>go(true)}/>
          <span>本页 {rows.length} 条</span>
          <Icon icon={ChevronRight} label="下一组" disabled={!later} onClick={()=>go(false)}/>
        </footer>
      </aside>
      <main className="session">
        <div className="record-title">
          <Icon icon={List} label="打开录音列表" className="mobile-only" onClick={()=>setOpen(true)}/>
          <div className="tr-title">
            {active&&<h1>#{active}</h1>}
            <span title={rec?.path}>{nameOf(rec?.path)}</span>
          </div>
          <div className="record-nav">
            <button className="textbutton" onClick={()=>{setSelected(null);setPage({shuffle:true,seed:Date.now()})}}
              disabled={!rows.length} aria-label="随机抽听"><Shuffle size={16}/><span>随机抽听</span></button>
            <button className="light" aria-label="上一条" title="上一条 (A)" disabled={!prev}
              onClick={()=>navigate(-1)}><ArrowLeft size={15}/><span>上一条</span></button>
            <button className="light" aria-label="下一条" title="下一条 (D)" disabled={!next}
              onClick={()=>navigate(1)}><span>下一条</span><ArrowRight size={15}/></button>
          </div>
        </div>
        {rec?.triage?<Listening key={active} rec={rec} src={src} speed={speed} setSpeed={setSpeed}/>:
          <Notice loading={loading} error={list.error||item.error||overview.error||status.error}
            action={q&&<button className="light" onClick={()=>setQuery("")}>清空搜索</button>}>
            {loading?"正在读取录音…":q?"当前分类没有匹配的录音":"当前分类没有录音"}
          </Notice>}
      </main>
    </div>
  </div>;
}
