import React, {Fragment, useEffect, useRef, useState} from "react";
import {ArrowRight, ArrowUpRight, AudioLines, Check, ChevronLeft, ChevronRight, CircleCheck,
  CircleAlert, Search, Shuffle, SlidersHorizontal, X, Download, RotateCcw,
  Languages, ListMusic, MessageSquareText, Headphones, CheckCheck} from "lucide-react";
import {emptyFilters, outcomes, issueFilters, labels, Icon, Lang, Select, Dialog, Notice, Tag,
  fmt, nameOf, time, labelAt, range, routeOf, useResource, download} from "./lib";
import {AuditPicker, AuditOverview, auditNames} from "./Audit";
import {EdgePicker, EdgeOverview, edgeNames} from "./Edges";
import {ZeroPicker, ZeroOverview, zeroNames} from "./Zero";

export function FilterDialog({filters,setFilters,close,info}) {
  const [local,setLocal]=useState(filters);
  const change=obj=>setLocal(v=>({...v,...obj}));
  const selected=local.flags.split(",").filter(Boolean);
  function flag(key){
    const group=[["mono","multi"],["unseen","reviewed","problem"]].find(list=>list.includes(key))||[];
    const next=selected.includes(key)?selected.filter(k=>k!==key):[...selected.filter(k=>!group.includes(k)),key];
    change({flags:next.join(",")});
  }
  const langs=Object.keys(info?.counts||{}).filter(k=>k.startsWith("lang:")).map(k=>k.slice(5));
  return <Dialog title="筛选录音" close={close} className="filters">
    <div className="dialog-body">
      <div className="filter-fields">
        <div><h4>数据分组</h4><Select value={local.grade} label="数据分组" items={{"":"全部分组",A:"A 类",B:"B 类",C:"C 类","?":"未提供"}}
          onChange={grade=>change({grade})}/></div>
        <div><h4>时间戳来源</h4><Select value={local.status} label="时间戳来源" items={{"":"全部来源", ...outcomes}}
          onChange={status=>change({status})}/></div>
      </div>
      <h4>语种或连续切换顺序</h4>
      <input className="field" aria-label="语种或连续切换顺序" placeholder="例如 zh 或 zh>ko>zh"
        value={local.lang} list="langs" onChange={e=>change({lang:e.target.value.toLowerCase().replace(/\s/g,"")})}/>
      <datalist id="langs">{langs.map(k=><option key={k} value={k}/>)}</datalist>
      {info?.audit?.available&&<>
        <h4>专项审听</h4>
        <Select className="audit-select" value={local.audit} label="审听条件" items={{"":"不限",...auditNames}}
          onChange={audit=>change({audit})}/>
      </>}
      {info?.edges?.available&&<>
        <h4>首尾复核</h4>
        <Select className="audit-select" value={local.edge} label="首尾复核条件" items={{"":"不限",...edgeNames}}
          onChange={edge=>change({edge})}/>
      </>}
      {info?.zero?.available&&<>
        <h4>零间隔复核</h4>
        <Select className="audit-select" value={local.zero} label="零间隔复核条件" items={{"":"不限",...zeroNames}}
          onChange={zero=>change({zero})}/>
      </>}
      <h4>录音特征 <small>同时符合已选条件</small></h4>
      <div className="chips">{Object.entries(issueFilters).map(([key,title])=><button key={key}
        className={selected.includes(key)?"chosen":""} onClick={()=>flag(key)}>
        {selected.includes(key)&&<Check size={13}/>}{title}</button>)}</div>
      <p className="tip">交叠线索包含标注重叠、来源记录和路径提示。校正跨秒取自八卡对齐断点。</p>
    </div>
    <footer><button className="textbutton" onClick={()=>setLocal(emptyFilters)}><RotateCcw size={15}/>重置</button>
      <button className="primary" onClick={()=>{setFilters(local);close()}}>应用筛选</button></footer>
  </Dialog>;
}

export function Library({info,filters,setFilters,list,selected,choose,go,close,shuffle}) {
  const listRef=useRef();
  const [dialog,setDialog]=useState(false);
  const [text,setText]=useState(filters.q);
  useEffect(()=>setText(filters.q),[filters.q]);
  useEffect(()=>{
    if(text===filters.q)return;
    const timer=setTimeout(()=>setFilters({...filters,q:text}),330);
    return ()=>clearTimeout(timer);
  },[text,filters]);
  useEffect(()=>{
    const el=listRef.current?.querySelector(".record.active");
    if(el) el.scrollIntoView({block:"nearest"});
    else if(listRef.current)listRef.current.scrollTop=0;
  },[selected,list.result]);
  const flags=filters.flags.split(",").filter(Boolean);
  const tabFlags=["multi","overlap"];
  const count=flags.length + ["grade","lang","status","audit","edge","zero"].filter(k=>filters[k]).length;
  const switchTab=key=>{
    if(!key){setText("");setFilters(emptyFilters);return}
    const rest=flags.filter(f=>!tabFlags.includes(f)&&!(key==="multi"&&f==="mono"));
    setFilters({...filters, flags:[...rest,key].join(",")});
  };
  const entries=list.result?.rows||[];
  return <aside className="library">
    <div className="library-controls">
      <div className="lib-head"><h2>录音列表</h2>
        <span className="total">{fmt(info?.counts?.rows)}</span>
        <div className="grow"/>
        <Icon label="随机抽听" icon={Shuffle} onClick={shuffle}/>
        <Icon className="mobile-only" label="收起列表" icon={X} onClick={close}/>
      </div>
      <div className="finder">
        <div className="search"><Search size={16}/>
          <input aria-label="搜索录音" type="search" title="数字查当前行号，B:123 查组内行，o:614 查原始行"
            placeholder="行号、文件名或路径" value={text}
            onChange={e=>setText(e.target.value)}/>
        </div>
        <button className={"filter"+(count?" on":"")} aria-label="筛选录音" title="更多筛选" onClick={()=>setDialog(true)}>
          <SlidersHorizontal size={16}/>{count>0&&<i>{count}</i>}</button>
      </div>
      <div className="quick-tabs">
        {[["","全部"],["multi","多语种"],["overlap","交叠"]].map(([key,title])=>
          <button key={key} className={(key?flags.includes(key):!count)?"active":""}
            onClick={()=>switchTab(key)}>{title}</button>)}
        {count>0&&<button className="clear-btn" onClick={()=>switchTab("")}>重置</button>}
      </div>
      <AuditPicker audit={info?.audit} value={filters.audit} onChoose={audit=>{setFilters({...filters,audit});close()}}/>
      <ZeroPicker zero={info?.zero} value={filters.zero} onChoose={zero=>{setFilters({...filters,zero});close()}}/>
      <EdgePicker edges={info?.edges} value={filters.edge} onChoose={edge=>{setFilters({...filters,edge});close()}}/>
      {info&&!info.done&&!info.error&&<div className="index-note">{info.audit?.available?"正在扫描审听点":"正在建索引"} · {(info.progress*100).toFixed(1)}%
        <div className="progress"><i style={{width:(info.progress*100)+"%"}}/></div></div>}
    </div>
    <div className="records" ref={listRef}>
      {!entries.length&&<Notice loading={!list.result} error={list.error||info?.error}>
        {!list.result?"读取中…":info?.done?"暂无匹配录音":"等待索引写入…"}</Notice>}
      {entries.map(r=>{
        const active=r.id===selected;
        return <button key={r.id} className={"record"+(active?" active":"")} onClick={()=>choose(r.id)}
          aria-current={active||undefined} title={r.path}>
          <div className="entry-head">
            <span className="rid">{active&&<AudioLines size={14}/>}#{String(r.id).padStart(6,"0")}</span>
            {r.grade!=="?"&&<span className="grade">{r.grade}</span>}
            {r.verdict==="ok"?<CircleCheck size={14} className="green-text"/>:
              r.verdict&&<CircleAlert size={14} className="orange-text"/>}
            <span className="grow"/>
            <span className="duration" title="列表时长按录音或标注终点展示">{time(r.duration,0)}</span>
          </div>
          <div className="entry-title" dir="auto">{r.preview||nameOf(r.path)}</div>
          <div className="entry-foot">
            {routeOf(r.langs).map((l,i)=><Fragment key={i}>{i>0&&<ArrowRight size={11}/>}<Lang lang={l}/></Fragment>)}
            {r.langs.split(">").length>3&&<span>…</span>}
            <div className="grow"/><span>{r.phrases} 段</span>
          </div>
        </button>})}
    </div>
    <footer className="lib-pager">
      <Icon icon={ChevronLeft} label="上一组" disabled={!entries.length||!list.result?.earlier}
        onClick={()=>go(true)}/>
      <span>当前 {entries.length} 条</span>
      <Icon icon={ChevronRight} label="下一组" disabled={!entries.length||!list.result?.later}
        onClick={()=>go(false)}/>
    </footer>
    {dialog&&<FilterDialog filters={filters} setFilters={setFilters} info={info} close={()=>setDialog(false)}/>}
  </aside>;
}

function Proportions({title,values,total,choose,limit=16}) {
  const items=values.sort((a,b)=>b[1]-a[1]).slice(0,limit);
  return <section className="panel numbers"><h2>{title}</h2>
    {items.length?items.map(([name,n,key],i)=><button key={name} disabled={!choose} onClick={()=>choose?.(key||name)}>
      <span>{name}</span><div className={"progress c"+i%4}><i style={{width:(100*n/(total||1))+"%"}}/></div>
      <b>{fmt(n)}</b><small>{(100*n/(total||1)).toFixed(1)}%</small>
    </button>):<p className="muted">暂无数据</p>}
  </section>;
}

export function Overview({info,browse,toast,warnings}) {
  if(!info)return <Notice loading>读取中…</Notice>;
  const c=info.counts;
  const groups=(prefix,names={})=>Object.entries(c).filter(([k])=>k.startsWith(prefix)).map(([k,v])=>{
    const key=k.slice(prefix.length);
    return [names[key]||key.toUpperCase(),v,key];
  });
  const compareFlags=["multi","speaker","overlap","brief","long","gap","tiny","ctc","crossed"];
  return <main className="subpage">
    <div className="subhead"><div><h1>数据概览</h1><p>{info.path}</p></div>
      <button className="primary" onClick={()=>browse({})}><Headphones size={16}/>开始审听</button></div>
    {info.error&&<div className="warning">{info.error}</div>}
    <section className="summary-cards">
      {[[ListMusic,"已索引录音",c.rows],[MessageSquareText,"短语总数",c.phrases],
        [Languages,"多语种录音",c.multi],[CheckCheck,"人工标记录音",info.reviewed]].map(([Glyph,k,v])=>
          <div key={k} className="panel metric"><div><Glyph size={18}/>{k}</div><b>{fmt(v)}</b></div>)}
    </section>
    <EdgeOverview edges={info.edges} browse={browse}/>
    <ZeroOverview zero={info.zero} browse={browse}/>
    <AuditOverview info={info} browse={browse} toast={toast}/>
    <div className="stat-grid">
      <Proportions title="时间戳来源" values={groups("status:",outcomes)} total={c.rows} choose={status=>browse({status})}/>
      <Proportions title="分组" values={groups("grade:",{"?":"未提供"})} total={c.rows} choose={grade=>browse({grade})}/>
      <Proportions title="录音特征 · 可重叠" values={compareFlags.map(f=>[issueFilters[f],c[f]||0,f])}
        total={c.rows} choose={flags=>browse({flags})}/>
      <Proportions title="涉及语种 · 按录音计" values={groups("lang:")} limit={100} total={c.rows} choose={lang=>browse({lang})}/>
    </div>
    <section className="panel notes"><h2>本地索引</h2><p>{info.database}</p>
      {warnings?.map((message,i)=><p className="orange-text" key={i}>{message}</p>)}
      <p>只读访问原数据。短语优先取 spans，未提供时使用父段。特征只用于定位试听样本，仍需人工判断。</p>
      {c.invalid>0&&<><p className="danger">格式异常 {fmt(c.invalid)} 行，未计入列表。</p>
        {info.errors.map(e=><p key={e.line}>第 {e.line} 行　{e.reason}</p>)}
        <button className="light" onClick={()=>download(info.key,true).catch(e=>toast(e.message))}><Download size={16}/>下载异常行号</button></>}
    </section>
  </main>;
}

export function Reviews({src,info,revision,open,toast}) {
  const [after,setAfter]=useState(0),[label,setLabel]=useState("");
  const {result,error}=useResource(src+"/reviews?after="+after+"&label="+label,revision);
  return <main className="subpage">
    <div className="subhead"><div><h1>复核记录</h1><p>{info?.title} · 已标记 {fmt(info?.reviewed)} 条录音</p></div>
      <button className="primary" onClick={()=>download(src).catch(e=>toast(e.message))}><Download size={16}/>导出全部 JSONL</button></div>
    <div className="panel review-list">
      <div className="review-heading"><Select items={{"":"全部结论",...labels}} value={label} label="复核结论"
        onChange={v=>{setLabel(v);setAfter(0)}}/><span>按最近更新排序</span></div>
      {!result?.rows.length&&<Notice error={error} loading={!result}>{result?"还没有符合条件的复核记录":"正在读取…"}</Notice>}
      {result?.rows.map(row=><button className="review-entry" key={row.id+"-"+row.target} onClick={()=>open(row)}>
        <Tag label={row.label}/><div>
          <h4>#{row.id} · {nameOf(row.path)} <span>{labelAt(row.target)}</span></h4>
          <p dir="auto">{row.target.startsWith("edge:")?
            [row.context.ref,row.context.text].filter(Boolean).join(" → ")||row.context.reason:
            row.context.raw||row.context.text||range(row.context)}</p>
          {row.note&&<p className="note-text">{row.note}</p>}
        </div>
        <small>{new Date(row.created).toLocaleString("zh-CN")}</small><ArrowUpRight size={17}/>
      </button>)}
      <footer className="lib-pager">
        <Icon icon={ChevronLeft} label="上一页" disabled={!after} onClick={()=>setAfter(after-50)}/>
        <span>第 {1+after/50} 页</span>
        <Icon icon={ChevronRight} label="下一页" disabled={!result?.more} onClick={()=>setAfter(after+50)}/>
      </footer>
    </div>
  </main>;
}
