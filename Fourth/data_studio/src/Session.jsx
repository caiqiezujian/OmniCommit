import React, {useEffect, useState} from "react";
import {ArrowLeft, ArrowRight, Check, CheckCircle2, Copy, Flag, Info, Languages, PanelLeft, Trash2} from "lucide-react";
import {activeAt, clamp, Dialog, Icon, labelAt, labels, nameOf, outcomes, range, request, s, useResource} from "./lib";
import {Timeline} from "./Timeline";
import {Audition, Transcript} from "./Transcript";
import {useAudio} from "./audio";

function MarkDialog({target,setTarget,marks,selected,save,close,busy,error}) {
  const prior=marks[target];
  const [label,setLabel]=useState(prior?.label||"ok");
  const [note,setNote]=useState(prior?.note||"");
  useEffect(()=>{
    setLabel(prior?.label||"ok");setNote(prior?.note||"");
  },[target]);
  const current=selected?selected.kind+":"+selected.item.id:"";
  return <Dialog title="记录复核结论" close={close} className="mark-dialog">
    <div className="dialog-body">
      <div className="scope-switch">
        <button className={target==="record"?"active":""} onClick={()=>setTarget("record")}>整条录音</button>
        {current&&<button className={target===current?"active":""} onClick={()=>setTarget(current)}>{labelAt(current)}</button>}
      </div>
      {target!=="record"&&selected&&<blockquote>
        <div>{range(selected.item)}</div>{selected.item.raw||selected.item.text}
      </blockquote>}
      <h4>判断结果</h4>
      <div className="chips">
        {Object.entries(labels).map(([k,title])=><button key={k} className={label===k?"chosen":""}
          onClick={()=>setLabel(k)}>{label===k&&<Check size={13}/>}{title}</button>)}
      </div>
      <h4>备注 <small>选填</small></h4>
      <textarea rows="3" placeholder="记录听到的问题和建议…" aria-label="复核备注"
        value={note} maxLength={2000} onChange={e=>setNote(e.target.value)}/>
      {error&&<div className="warning" role="alert">{error}</div>}
    </div>
    <footer>
      {prior&&<button disabled={busy} className="textbutton danger" onClick={()=>save(target,"","")}>
        <Trash2 size={15}/>移除标记</button>}
      <span className="grow"/><button className="light" onClick={close}>取消</button>
      <button className="primary" disabled={busy} onClick={()=>save(target,label,note)}>保存结论</button>
    </footer>
  </Dialog>;
}

function Details({rec,close}) {
  return <Dialog title="录音详情" close={close} className="detail">
    <div className="dialog-body">
      <dl>
        {[["录音行号",rec.id],["合并行号",rec.merged_line],["原始行号",rec.orig],
          ["分组行号",rec.grade_line&&rec.grade+" · "+rec.grade_line],["断点分片",rec.part.startsWith("line-")?"":rec.part],
          ["处理结果",outcomes[rec.status]],["回退原因",rec.check?.reason],["切分状态",rec.check?.source_issue],
          ["详情",rec.detail||rec.check?.detail],["语种顺序",rec.langs.split(">").join(" → ")],
          ["时长",s(rec.length,3)+" s"],["最长短语",s(rec.longest,3)+" s"],["语种最大间隔",s(rec.gap,3)+" s"],
          ["交叠线索",rec.overlap?"有":"未发现"],["校正跨秒",rec.timing?.changed_turns],
          ...rec.tracks.map(t=>[t.title,t.path+(t.error?" · "+t.error:"")])].map(([k,v])=>
            v!=null&&v!==""&&<div key={k}><dt>{k}</dt><dd>{v}</dd></div>)}
      </dl>
      <p className="tip">整条保留和局部回退含原时间戳。时间结构通过的录音仍需对照音频确认切分位置。</p>
    </div>
  </Dialog>;
}

export function Session({rec,src,mode,changeMode,navigate,canPrev,canNext,marked,toast,options,setOptions,
    focus,clearFocus,showLibrary}) {
  const path=src+"/item/"+rec.id;
  const [track,setTrack]=useState(rec.tracks.find(t=>t.key===(focus?.track||options.track)&&!t.error)||
    rec.tracks.find(t=>t.key===rec.primary));
  const {speed,volume,follow,padding,raw,grid,zoom}=options;
  const opt=k=>v=>setOptions(o=>({...o,[k]:v}));
  const audio=useAudio(path,track,rec.length,speed,volume);
  const [details,setDetails]=useState(false);
  const [marks,setMarks]=useState(()=>Object.fromEntries(rec.marks.map(m=>[m.target,m])));
  const [target,setTarget]=useState("");
  const [busy,setBusy]=useState(false);
  const [saveError,setSaveError]=useState("");
  const [pick,setPick]=useState(rec.current[0]?{kind:"current",item:rec.current[0]}:null);
  const [clip,setClip]=useState(null);
  const [sample,setSample]=useState("");
  const {result:recast,error:recastError}=useResource(mode==="recast"?path+"/recast":null);
  const turns=recast?.current?.turns||[];
  const items=kind=>kind==="turn"?turns:kind==="before"?rec.before:rec.current;
  const viewing=mode==="recast"?"turn":mode==="compare"&&pick?.kind==="before"?"before":"current";
  const visible=items(viewing);
  const live=audio.playing?activeAt(visible,audio.pos):null;
  const selected=live?{kind:viewing,item:live}:pick?.kind===viewing?pick:
    visible.length?{kind:viewing,item:activeAt(visible,audio.pos)||visible[0]}:null;

  const switches=rec.current.filter((p,i)=>i>0&&p.lang!==rec.current[i-1].lang);
  function jumpSwitch() {
    if(!switches.length)return;
    // A switch back can happen inside the previous 800 ms listening window.
    const last=sample==="boundary"&&pick?.kind==="current"?pick.item:null;
    const item=switches.find(p=>last?p.id>last.id:p.start>audio.pos)||switches[0];
    choose(item,"current","boundary");
  }
  function setMode(next) {
    changeMode(next);
    setClip(null);setSample("");
    const kind=next==="recast"?"turn":"current";
    const row=activeAt(items(kind),audio.pos)||items(kind)[0];
    setPick(row?{item:row,kind}:null);
  }
  useEffect(()=>{
    if(!focus||focus.id!==rec.id)return;
    const [kind,n]=focus.target.split(":");
    if(kind==="turn"&&!recast&&!recastError)return;
    const item=items(kind)[Number(n)-1];
    if(item){
      setPick({item,kind});audio.seek(item.start);
      setTarget(focus.target);
    }else if(kind==="record")setTarget("record");
    clearFocus();
  },[focus,recast,recastError]);

  function choose(item,kind,cmd) {
    const group=items(kind);
    const index=item.id-1;
    const pad=kind==="turn"||cmd?0:padding;
    let start=item.start-pad,end=item.end+pad;
    if(cmd==="boundary"){start=item.start-800;end=item.start+800}
    if(cmd==="end"){start=item.end-800;end=item.end+800}
    if(cmd==="pair")start=group[index-1]?.start??item.start;
    if(cmd==="prefix")start=0;
    if(cmd==="since")start=item.since;
    if(cmd==="next")end=group[index+1]?.end??item.end;
    start=clamp(start,0,rec.length);end=clamp(end,0,rec.length);
    setClip({start,end});setSample(cmd||(!pad?"exact":"padding"));
    setPick({item,kind});
    if(!audio.buffer){toast(audio.error||"音频正在加载，请稍后试听");return}
    if(start>=end){toast("当前区间没有可播放的音频");return}
    audio.play(start,end);
  }
  function step(direction) {
    const index=selected?selected.item.id-1+direction:0;
    const item=visible[clamp(index,0,visible.length-1)];
    if(item)choose(item,viewing);
  }
  function mark(key) {
    if(key!=="record"){
      const [kind,n]=key.split(":");
      setPick({kind,item:items(kind)[Number(n)-1]});
      setClip(null);setSample("");
    }
    audio.stop();setSaveError("");setTarget(key);
  }
  async function save(key,label,note=""){
    if(busy)return;
    setBusy(true);setSaveError("");
    try{
      const updated=await request(path+"/mark",{method:"PUT",body:JSON.stringify({target:key,label,note,track:track.key})});
      setMarks(Object.fromEntries(updated.map(m=>[m.target,m])));
      marked(updated);
      setTarget("");toast(label?"已保存 · "+labels[label]:"已移除标记");
    }catch(e){if(target)setSaveError(e.message);else toast(e.message)}finally{setBusy(false)}
  }
  async function copy() {
    try {
      if(navigator.clipboard)await navigator.clipboard.writeText(track.path);
      else {
        const el=document.createElement("textarea");el.value=track.path;document.body.appendChild(el);
        el.select();const copied=document.execCommand("copy");el.remove();
        if(!copied)throw new Error();
      }
      toast("已复制音频路径");
    }catch{setDetails(true)}
  }
  function jump(pos) {
    audio.seek(pos);setClip(null);setSample("");
    const item=activeAt(visible,pos)||visible.find(p=>p.start>=pos)||visible.at(-1);
    if(item)setPick({kind:viewing,item});
  }
  function toggle() {
    if(audio.playing&&live&&!clip)setPick({item:live,kind:viewing});
    if(!audio.playing&&clip&&audio.pos>=clip.end-.5){setClip(null);setSample("")}
    audio.toggle();
  }
  function repeat(){
    const span=clip||selected?.item;
    audio.repeat(span?.start,span?.end);
  }
  useEffect(()=>{
    const key=e=>{
      if(e.altKey||e.metaKey||e.ctrlKey||document.querySelector("dialog[open]")||
        /^(INPUT|SELECT|TEXTAREA)$/.test(e.target.tagName))return;
      const d=e.key.toLowerCase();
      const command={" ":toggle,"arrowup":()=>step(-1),"arrowdown":()=>step(1),s:jumpSwitch,
        "arrowleft":()=>jump(audio.pos-1000),"arrowright":()=>jump(audio.pos+1000),
        r:()=>selected&&choose(selected.item,selected.kind),
        l:repeat,a:()=>canPrev&&navigate(-1),d:()=>canNext&&navigate(1),
        m:()=>mark(selected?selected.kind+":"+selected.item.id:"record"),
        "1":()=>save("record","ok",marks.record?.note),
        "2":()=>mark("record"),"3":()=>setMode("recast")}[d];
      if(!command||e.repeat&&d===" ")return;
      e.preventDefault();command();
    };
    window.addEventListener("keydown",key);
    return ()=>window.removeEventListener("keydown",key);
  });
  const listed=Object.keys(marks).length;
  const flagged=Object.values(marks).some(m=>m.label!=="ok");
  const heading=rec.grade==="?"?"":rec.grade;
  return <main className="session">
    <header className="record-title">
      <div className="title-left">
        <Icon icon={PanelLeft} className="mobile-only" label="打开录音列表" onClick={showLibrary}/>
        <div className="file-meta">
          <div className="title-row"><h1 title={rec.path}>{nameOf(rec.path)}</h1>
            <Icon icon={Copy} size={15} label="复制音频路径" onClick={copy}/>
            <Icon icon={Info} size={16} label="录音详情" onClick={()=>setDetails(true)}/>
          </div>
          <div className="subtitle">
            {heading&&<span className="grade-main">{heading} 类</span>}
            <span className={"result "+rec.status}><i/>{outcomes[rec.status]||rec.status}</span>
            {!!rec.overlap&&<span className="old-pill">交叠线索</span>}
            <span className="sep"/>
            <span>#{String(rec.id).padStart(6,"0")}</span>
            <span className="sep"/>
            <span>{rec.phrases} 段</span>
            <span className="sep"/>
            <span>{rec.speakers?rec.speakers+" 位说话人":"说话人未知"}</span>
            {listed>0&&<span className={flagged?"orange-text":"green-text"}>已标记 {listed} 处</span>}
          </div>
        </div>
      </div>
      <div className="record-nav">
        {!!switches.length&&<button className="light jump-switch" aria-label="下一处换语种" title="试听下一处语种切换前后各 800 ms (S)"
          onClick={jumpSwitch}><Languages size={15}/><span>换语种 · {switches.length}</span></button>}
        <button className="light" disabled={!canPrev} title="上一条 (A)" aria-label="上一条" onClick={()=>navigate(-1)}>
          <ArrowLeft size={15}/><span>上一条</span></button>
        <button className="light" disabled={!canNext} title="下一条 (D)" aria-label="下一条" onClick={()=>navigate(1)}>
          <span>下一条</span><ArrowRight size={15}/></button>
      </div>
    </header>
    {rec.warning&&<div className="warning">{rec.warning}</div>}
    <Timeline rec={rec} audio={{...audio,seek:jump,repeat,toggle}} track={track}
      setTrack={t=>{setTrack(t);opt("track")(t.key.startsWith("clip")?"":t.key)}}
      mode={mode} picked={selected} onChoose={choose} skip={step} turns={turns} selection={clip}
      speed={speed} setSpeed={opt("speed")} volume={volume} setVolume={opt("volume")}
      grid={grid} setGrid={opt("grid")} zoom={zoom} setZoom={opt("zoom")}/>
    <Transcript rec={rec} mode={mode} setMode={setMode} turns={turns} recast={recast} recastError={recastError}
      raw={raw} setRaw={opt("raw")} follow={follow} setFollow={opt("follow")} padding={padding}
      setPadding={opt("padding")} selected={selected} now={audio.pos} playing={audio.playing} marks={marks}
      mark={mark} choose={choose}/>
    <footer className="session-footer">
      <Audition selected={selected} choose={choose} turns={turns} info={sample}/>
      <div className="mark-actions">
        <button className={"light"+(marks.record?.label==="ok"?" accepted":"")} title="整条标记正常 (1)" disabled={busy}
          onClick={()=>save("record","ok",marks.record?.note)}><CheckCircle2 size={16}/>整条正常</button>
        <button className="primary" title="记录问题和备注 (M)" onClick={()=>mark(selected?selected.kind+":"+selected.item.id:"record")}>
          <Flag size={15}/>标记复核</button>
      </div>
    </footer>
    {target&&<MarkDialog target={target} setTarget={setTarget} marks={marks} selected={selected}
      save={save} busy={busy} error={saveError} close={()=>setTarget("")}/>}
    {details&&<Details rec={rec} close={()=>setDetails(false)}/>}
  </main>;
}
