import React, {useEffect, useRef, useState} from "react";
import {createRoot} from "react-dom/client";
import {ArrowRight, ChartNoAxesColumn, ClipboardCheck, Database, Headphones, Keyboard, PanelLeft} from "lucide-react";
import {Dialog, emptyFilters, Icon, Notice, Select, useResource, request} from "./lib";
import {Library, Overview, Reviews} from "./Library";
import {Session} from "./Session";
import {Triage} from "./Triage";

const pages=[["desk","审听工作台",Headphones],["stats","数据概览",ChartNoAxesColumn],["reviews","复核记录",ClipboardCheck]];
const shortcuts=[["播放 / 暂停","Space"],["切换片段","↑ ↓"],["前后移动 1 秒","← →"],
  ["上一条 / 下一条","A D"],["重听片段","R"],["听下一处语种切换","S"],["循环选区","L"],["整条正常","1"],
  ["标记整条","2"],["查看 1s Recast","3"],["标记选段或轮次","M"],
  ["试听 / 暂停审听点","E"],["上一处 / 下一处审听点","[ ]"],["快捷键帮助","?"]];
const initialPage={cursor:0,reverse:false,shuffle:false};
const initialPrefs={speed:1,volume:.86,follow:true,padding:0,raw:false,grid:true,zoom:1,track:""};

function Help({close}) {
  return <Dialog title="快捷键" className="help" close={close}>
    <div className="dialog-body">{shortcuts.map(([title,keys])=>
      <div key={title}><span>{title}</span><div className="grow"/>
        {keys.split(" ").map(key=><kbd key={key}>{key}</kbd>)}</div>)}
      <p>点击短语或轮次试听。点击波形可定位，点击切换处的语种标签可以听切换前后各 800 毫秒。</p>
      <p>专项审听可按条件定位切换前后各 2 秒或末尾 4 秒。按 E 回听，点击「标记此处」独立保存这一处的结论。</p>
      <p>搜索框输入数字定位当前行号，首批断点按 merged_line 查找。输入 B:123 查 B 类第 123 行，o:614 查原始行号。</p>
    </div>
  </Dialog>;
}

function Work({config,src,setSrc,initialId,back}){
  const [tab,setTab]=useState("desk");
  const [help,setHelp]=useState(false);
  const [mobile,setMobile]=useState(false);
  const [focus,setFocus]=useState(null);
  const [filters,setFilterValues]=useState(initialId?{...emptyFilters,q:String(initialId)}:emptyFilters);
  const [page,setPage]=useState(initialPage);
  const [active,setActive]=useState(null);
  const [mode,changeMode]=useState("segments");
  const [info,setInfo]=useState(null);
  const [problem,setProblem]=useState("");
  const [revision,setRevision]=useState(0);
  const [update,setUpdate]=useState(0);
  const [edgeTick,setEdgeTick]=useState(0);
  const [message,setMessage]=useState("");
  const [options,setOptions]=useState(initialPrefs);
  const timer=useRef(), pending=useRef(null);
  function toast(note){
    clearTimeout(timer.current);
    setMessage(note);timer.current=setTimeout(()=>setMessage(""),2500);
  }

  useEffect(()=>{
    let cancelled=false, retry, live=false, lastEdge=Date.now();
    function refresh(){
      request(src+"/overview").then(result=>{
        if(cancelled)return;
        setInfo(result);setProblem("");
        const next=result.edges?.live&&!result.edges.done;
        // The catalog itself can still be polling every 2 s. Do not re-read
        // the visible recording and ASR lists at the faster catalog cadence.
        if(live&&(!next||Date.now()-lastEdge>=10000)){
          setEdgeTick(v=>v+1);lastEdge=Date.now();
        }
        live=next;
        if(!result.done&&!result.error)retry=setTimeout(refresh,2000);
        else if(live)retry=setTimeout(refresh,10000);
      }).catch(e=>{
        if(cancelled)return;
        setProblem(e.message);
        if(live)retry=setTimeout(refresh,10000);
      });
    }
    refresh();
    return ()=>{cancelled=true;clearTimeout(retry)};
  },[src,revision,tab]);
  useEffect(()=>{
    function key(e){
      if(e.key==="?"&&!document.querySelector("dialog[open]")&&!/INPUT|TEXTAREA/.test(e.target.tagName))setHelp(true);
      if(e.key==="Escape")setMobile(false);
    }
    window.addEventListener("keydown",key);
    return ()=>window.removeEventListener("keydown",key);
  },[]);

  const query=new URLSearchParams({...filters,...page});
  const url=info?.counts.rows ? src+"/list?"+query : null;
  const incoming=useResource(url,[revision,update,filters.edge?edgeTick:0].join(":"));
  // Out-of-order shards can push the playing row off a full result page. Keep
  // this page until navigation rather than interrupting the listening session.
  const previous=useRef();
  const hold=info?.edges?.live&&filters.edge&&active&&!pending.current&&
    previous.current?.url===url&&previous.current.revision===revision&&
    previous.current.list.result.rows.some(r=>r.id===active)&&
    (!incoming.result||!incoming.result.rows.some(r=>r.id===active));
  const list=hold?previous.current.list:incoming;
  useEffect(()=>{if(list.result)previous.current={url,list,revision}},[list.result]);
  const rows=list.result?.rows||[];
  const ix=rows.findIndex(x=>x.id===active);
  useEffect(()=>{
    if(!list.result)return;
    if(rows.length&&(!active||pending.current||ix===-1)){
      const item=pending.current==="prev"?rows[rows.length-1]:rows[0];
      setActive(item.id);
    }else if(!rows.length)setActive(null);
    pending.current=null;
  },[list.result]);
  useEffect(()=>{
    if(!info||page.shuffle)return;
    if(rows.length<36)setUpdate(v=>v+1);
  },[info?.counts.rows,info?.done,info?.audit?.rows,info?.audit?.done]);

  function filtersChanged(values){
    pending.current="next";setActive(null);setFocus(null);
    setFilterValues(values);setPage(initialPage);setUpdate(v=>v+1);
  }
  function choose(id){
    setActive(id);setFocus(null);setMobile(false);
  }
  function go(reverse){
    if(!rows.length)return;
    setFocus(null);
    pending.current=reverse?"prev":"next";
    setPage({cursor:rows[reverse?0:rows.length-1].id,reverse,shuffle:false});
  }
  function navigate(d){
    if(ix>=0&&rows[ix+d])choose(rows[ix+d].id);
    else go(d<0);
  }
  function shuffle(){
    setFocus(null);
    pending.current="next";setPage({...initialPage,shuffle:true,seed:Date.now()});
  }

  // An earlier, complete text index can serve a row before its audio scan is ready.
  // Refresh once the scan passes the current row and once more at completion
  // (invalid records can make the scanned count differ from the line number).
  const scanned=info?.audit?.done?"done":info?.audit?.rows>=active?"ready":"waiting";
  const item=useResource(active&&tab==="desk"?src+"/item/"+active:null,
    [revision,scanned,filters.audit,filters.edge,filters.zero].join(":"));
  const hasPrev=ix>0||!!list.result?.earlier;
  const hasNext=ix<rows.length-1||!!list.result?.later;
  const browse=f=>{
    filtersChanged({...emptyFilters,...f}); setTab("desk");
  };
  const open=row=>{
    setFilterValues({...emptyFilters,q:"#"+row.id});
    setPage(initialPage);setActive(row.id);setFocus(row);setTab("desk");
    changeMode(row.target.startsWith("turn:")?"recast":row.target.startsWith("before:")?"compare":"segments");
  };
  const sources=Object.fromEntries(config.sources.map(x=>[x.key,x.title]));
  return <div className="app">
    <header className={back?"mast tr-advanced":"mast"}>
      <div className="identity"><img src="/static/mark.svg" width="36" height="36" alt=""/>
        <div>OmniCommit<small>DATA STUDIO</small></div>
      </div>
      <nav>
        {pages.map(([key,title,Glyph])=><button key={key} className={tab===key?"selected":""}
          aria-label={title} onClick={()=>{setTab(key);setMobile(false)}}><Glyph size={17}/><span>{title}</span></button>)}
      </nav>
      <div className="grow"/>
      {back&&<button className="light" aria-label="返回简洁模式" onClick={back}>返回<span>简洁模式</span></button>}
      <div className="source-state">
        <span className={"status-led "+(info?.error?"red":info?.done?"green":"amber")}
          title={info?.error|| (info?.done?"数据就绪":"索引中")}/>
        <Select label="切换数据集" icon={Database} items={sources} value={src} onChange={setSrc}/>
      </div>
      <div className="vline"/>
      <Icon icon={Keyboard} size={20} label="快捷键 (?)" onClick={()=>setHelp(true)}/>
    </header>
    {problem&&<div className="warning">{problem}</div>}
    {info?.error&&<div className="warning">{info.error}</div>}
    {tab==="desk"&&<div className={"workspace"+(mobile?" open":"")}>
      {mobile&&<button aria-label="关闭列表" className="backdrop" onClick={()=>setMobile(false)}/>}
      <Library info={info} filters={filters} setFilters={filtersChanged} list={list} selected={active} choose={choose}
        go={go} close={()=>setMobile(false)} shuffle={shuffle}/>
      {item.result&&item.result.id===active?
        <Session key={[active,filters.audit,filters.edge,filters.zero].join(":")} rec={item.result} src={src}
          audit={filters.audit} edgeFilter={filters.edge} zeroFilter={filters.zero} edgeTick={edgeTick}
          mode={mode} changeMode={changeMode} navigate={navigate}
          canPrev={hasPrev} canNext={hasNext} marked={()=>setRevision(v=>v+1)} options={options}
          setOptions={setOptions} toast={toast} focus={focus} clearFocus={()=>setFocus(null)} showLibrary={()=>setMobile(true)}/>:
        <div className="stage-empty">
          <Icon icon={PanelLeft} label="打开录音列表" onClick={()=>setMobile(true)} className="mobile-only"/>
          <Notice error={problem||item.error||list.error||info?.error}
            loading={!info?.done||!!active&&!item.error||!list.result&&!!url}
            action={item.error?<button className="light" disabled={!hasNext} onClick={()=>navigate(1)}>下一条<ArrowRight size={16}/></button>:
              info?.done&&!active&&<button className="light" onClick={()=>filtersChanged(emptyFilters)}>清空筛选</button>}>
            {!info?.done&&!active?"正在建立录音索引，首批写入后即可试听…":active||!list.result?"正在读取录音…":"没有符合条件的录音"}
          </Notice>
        </div>}
    </div>}
    {tab==="stats"&&<Overview info={info} browse={browse} toast={toast} warnings={config.warnings}/>}
    {tab==="reviews"&&<Reviews src={src} info={info} revision={revision} open={open} toast={toast}/>}
    {help&&<Help close={()=>setHelp(false)}/>}
    {message&&<div className="toast" role="status">{message}</div>}
  </div>;
}

function App(){
  const {result:config,error}=useResource("config");
  const [src,setSrc]=useState("");
  if(!config)return <Notice error={error} loading>正在连接审听工作台…</Notice>;
  const key=src||config.default;
  const info=config.sources.find(x=>x.key===config.default);
  if(info?.triage?.available)return <Triage info={info}>
    {(id,back)=><Work key={key} config={config} src={key} setSrc={setSrc}
      initialId={key===config.default?id:null} back={()=>{setSrc("");back()}}/>}
  </Triage>;
  return <Work key={key} config={config} src={key} setSrc={setSrc}/>;
}
createRoot(document.getElementById("root")).render(<App/>);
