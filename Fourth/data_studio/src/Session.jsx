import React, {useEffect, useState} from "react";
import {ArrowLeft, ArrowRight, Check, CheckCircle2, Copy, Flag, Info, Languages, PanelLeft, Trash2} from "lucide-react";
import {activeAt, clamp, Dialog, Icon, labelAt, labels, nameOf, outcomes, range, request, s, useResource} from "./lib";
import {Timeline} from "./Timeline";
import {AuditBar, pointItem} from "./Audit";
import {EdgeBar, edgeItem, initialEdge, playable} from "./Edges";
import {ZeroBar, zeroItem} from "./Zero";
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
        {selected.item.start!=null&&selected.item.end!=null&&<div>{range(selected.item)}</div>}{selected.item.raw||selected.item.text}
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

export function Session({rec,src,audit,edgeFilter,zeroFilter,edgeTick,mode,changeMode,navigate,canPrev,canNext,marked,toast,options,setOptions,
    focus,clearFocus,showLibrary}) {
  const path=src+"/item/"+rec.id;
  const points=(rec.events||[]).filter(p=>!audit||p.keys.includes(audit));
  const [firstTick]=useState(edgeTick);
  const [arrived,setArrived]=useState([]);
  const edges=rec.edges?.length?rec.edges:arrived;
  // Keep transport, notes and all selections intact while an edge job runs.
  useEffect(()=>{
    if(firstTick===edgeTick||edges.length)return;
    const c=new AbortController();
    request(path,{signal:c.signal}).then(item=>{
      if(!c.signal.aborted&&item.edges?.length)setArrived(item.edges);
    }).catch(e=>{if(!c.signal.aborted)toast(e.message)});
    return ()=>c.abort();
  },[edgeTick,edges.length]);
  const [side,setSide]=useState(()=>initialEdge(edges,edgeFilter)?.side);
  const edge=edges.find(e=>e.side===side)||initialEdge(edges,edgeFilter);
  const cuts=(rec.zero||[]).filter(z=>!zeroFilter||z.zero_topics.includes(zeroFilter));
  const [cutIndex,setCutIndex]=useState(0);
  const cut=cuts[cutIndex];
  const panels=[cut&&["zero","零间隔复核"],edge&&["edge","首尾复核"],points.length&&["audit","专项审听"]].filter(Boolean);
  const [preferredPanel,setPanel]=useState(()=>focus?.target.split(":")[0]||
    (zeroFilter?"zero":edgeFilter?"edge":audit?"audit":panels[0]?.[0]));
  const panel=panels.find(([k])=>k===preferredPanel)?.[0]||panels[0]?.[0];
  const [track,setTrack]=useState(()=>{
    const preferred=focus?.track||(panel==="zero"&&cut?.track)||(edgeFilter&&edge?.track)||
      options.track||(audit?points[0]?.track:edge?.track);
    return rec.tracks.find(t=>t.key===preferred&&!t.error)||rec.tracks.find(t=>t.key===rec.primary);
  });
  const {speed,volume,follow,padding,raw,grid,zoom}=options;
  const opt=k=>v=>setOptions(o=>({...o,[k]:v}));
  const audio=useAudio(path,track,rec.length,speed,volume);
  const [details,setDetails]=useState(false);
  const [marks,setMarks]=useState(()=>Object.fromEntries(rec.marks.map(m=>[m.target,m])));
  const [target,setTarget]=useState("");
  const [markScope,setMarkScope]=useState("");
  const [busy,setBusy]=useState(false);
  const [saveError,setSaveError]=useState("");
  const [pick,setPick]=useState(rec.current[0]?{kind:"current",item:rec.current[0]}:null);
  const [clip,setClip]=useState(null);
  const [sample,setSample]=useState("");
  const [pointIndex,setPointIndex]=useState(0);
  const point=points[pointIndex];
  const auditing=sample==="audit"&&!!point;
  const onEdge=(sample==="edge"||sample==="margin")&&!!edge;
  const onZero=sample.startsWith("zero:")&&!!cut;
  const bounded=auditing||onEdge||onZero;
  const {result:recast,error:recastError}=useResource(mode==="recast"?path+"/recast":null);
  const turns=recast?.current?.turns||[];
  const items=kind=>kind==="turn"?turns:kind==="before"?rec.before:rec.current;
  const viewing=mode==="recast"?"turn":mode==="compare"&&pick?.kind==="before"?"before":"current";
  const visible=items(viewing);
  const live=audio.playing?activeAt(visible,audio.pos):null;
  const selected=live?{kind:viewing,item:live}:pick?.kind===viewing?pick:
    visible.length?{kind:viewing,item:activeAt(visible,audio.pos)||visible[0]}:null;

  function zeroRow(z,part){
    const phrase=part==="right"?z.right.first:z.left.last;
    return rec.current[phrase-1]||activeAt(rec.current,z.cut_ms);
  }
  function selectZero(index,part="both",play=false){
    const z=cuts[index];
    if(!z)return;
    setPanel("zero");setCutIndex(index);
    const row=zeroRow(z,part);
    setPick(row?{kind:"current",item:row}:null);
    const start=clamp((part==="right"?z.right:z.left).start_ms,0,rec.length);
    const end=clamp((part==="left"?z.left:z.right).end_ms,0,rec.length);
    if(!(end>start)){
      setSample("");setClip(null);audio.stop();
      if(play)toast("切点两侧无可播放区间");
      return;
    }
    setSample("zero:"+part);setClip({start,end});
    if(play&&audio.buffer)audio.play(start,end);
    else audio.select(start,end);
  }
  const listenZero=part=>audio.playing&&sample==="zero:"+part?audio.stop():selectZero(cutIndex,part,true);
  const moveZero=d=>cuts.length>1&&selectZero((cutIndex+cuts.length+d)%cuts.length);
  function selectEdge(e,play=false,margin=false){
    setPanel("edge");
    setSide(e.side);
    const row=e.side==="head"?rec.current[0]:rec.current.at(-1);
    setPick(row?{kind:"current",item:row}:null);
    if(!playable(e)){
      audio.stop();setClip(null);setSample("");
      return;
    }
    const head=e.side==="head";
    const start=clamp(margin?e.anchor_ms-(head?e.pad_observed_ms:0):e.start_ms,0,rec.length);
    const end=clamp(margin?e.anchor_ms+(head?0:e.pad_observed_ms):e.end_ms,0,rec.length);
    setSample(margin?"margin":"edge");setClip({start,end});
    if(play&&audio.buffer)audio.play(start,end);
    else audio.select(start,end);
  }
  function selectPoint(index,play=true){
    const event=points[index];
    if(!event)return;
    setPanel("audit");
    const start=clamp(event.play_start_ms,0,rec.length);
    const end=clamp(event.play_end_ms,0,rec.length);
    setPointIndex(index);setSample("audit");setClip({start,end});
    setPick({kind:"current",item:rec.current[event.left-1]});
    if(play&&audio.buffer&&end>start)audio.play(start,end);
    else {
      audio.select(start,end);
      if(play)toast(audio.error||(!audio.buffer?"正在读取音频":"该审听点没有可播放区间"));
    }
  }
  const movePoint=d=>points.length>1&&selectPoint((pointIndex+points.length+d)%points.length);
  const listen=()=>auditing&&audio.playing?audio.stop():selectPoint(pointIndex);
  // Loading a match selects its listening range without autoplay. Opening a
  // saved mark instead uses its stable event index, even outside that filter.
  useEffect(()=>{
    if(focus)return;
    if(panel==="zero")selectZero(cutIndex);
    else if(panel==="edge"&&edgeFilter)selectEdge(edge);
  },[]);
  useEffect(()=>{
    if(audit&&panel==="audit"&&points.length&&!sample&&!audio.playing&&!focus)selectPoint(0,false);
  },[points.length]);
  useEffect(()=>{
    if(mode!=="recast"||!bounded||!turns.length||pick?.kind==="turn")return;
    const boundary=onZero?cut.cut_ms:onEdge?edge.anchor_ms:point.end_ms;
    const fromStart=sample==="zero:right"||(onEdge&&edge.side==="head");
    const turn=turns.find(t=>fromStart?t.end>boundary:t.end>=boundary)||turns.at(-1);
    setPick({kind:"turn",item:turn});
  },[mode,bounded,sample,pointIndex,cutIndex,recast,pick]);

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
    if(onZero){
      const row=zeroRow(cut,sample.split(":")[1]);
      setPick(row?{kind:"current",item:row}:null);
      return;
    }
    if(onEdge){
      const row=side==="head"?rec.current[0]:rec.current.at(-1);
      setPick(row?{kind:"current",item:row}:null);
      return;
    }
    if(auditing){
      setPick({kind:"current",item:rec.current[point.left-1]});
      return;
    }
    setClip(null);setSample("");
    const kind=next==="recast"?"turn":"current";
    const row=activeAt(items(kind),audio.pos)||items(kind)[0];
    setPick(row?{item:row,kind}:null);
  }
  useEffect(()=>{
    if(!focus||focus.id!==rec.id)return;
    const [kind,n]=focus.target.split(":");
    if(kind==="zero"){
      const index=cuts.findIndex(z=>z.index===Number(n));
      if(index>=0){selectZero(index);setMarkScope(kind);setTarget(focus.target)}
      else toast("当前数据未载入对应的零间隔切点");
      clearFocus();
      return;
    }
    if(kind==="edge"){
      const match=edges.find(e=>e.side===n);
      if(match){selectEdge(match);setMarkScope(kind);setTarget(focus.target)}
      else toast("当前数据未载入对应的首尾复核结果");
      clearFocus();
      return;
    }
    if(kind==="audit"){
      const index=points.findIndex(p=>p.index===Number(n));
      if(index>=0){selectPoint(index,false);setMarkScope(kind);setTarget(focus.target)}
      else toast("当前数据没有对应的审听点");
      clearFocus();
      return;
    }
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
    const [kind,n]=key.split(":");
    setMarkScope(kind);
    if(["current","before","turn"].includes(kind)){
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
    if(bounded&&clip&&!audio.playing){
      audio.play(clip.start,clip.end,audio.pos);
      return;
    }
    if(audio.playing&&live&&!clip)setPick({item:live,kind:viewing});
    if(!audio.playing&&clip&&audio.pos>=clip.end-.5){setClip(null);setSample("")}
    audio.toggle();
  }
  function repeat(){
    const span=clip||selected?.item;
    audio.repeat(span?.start,span?.end,bounded);
  }
  useEffect(()=>{
    const key=e=>{
      if(e.altKey||e.metaKey||e.ctrlKey||document.querySelector("dialog[open]")||
        /^(INPUT|SELECT|TEXTAREA)$/.test(e.target.tagName))return;
      const d=e.key.toLowerCase();
      const command={" ":toggle,"arrowup":()=>step(-1),"arrowdown":()=>step(1),s:jumpSwitch,
        "arrowleft":()=>jump(audio.pos-1000),"arrowright":()=>jump(audio.pos+1000),
        r:()=>selected&&choose(selected.item,selected.kind),e:panel==="zero"?()=>listenZero("both"):listen,
        "[":()=>panel==="zero"?moveZero(-1):movePoint(-1),"]":()=>panel==="zero"?moveZero(1):movePoint(1),
        l:repeat,a:()=>canPrev&&navigate(-1),d:()=>canNext&&navigate(1),
        m:()=>mark(selected?selected.kind+":"+selected.item.id:"record"),
        "1":()=>save("record","ok",marks.record?.note),
        "2":()=>mark("record"),"3":()=>setMode("recast")}[d];
      if(!command||e.repeat&&d===" "||!point&&panel!=="zero"&&["e","[","]"].includes(d))return;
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
      auditPoint={onZero?{end_ms:cut.cut_ms}:auditing?point:onEdge&&edge.anchor_ms!=null?{end_ms:edge.anchor_ms}:null}
      setTrack={t=>{setTrack(t);opt("track")(t.key.startsWith("clip")?"":t.key)}}
      mode={mode} picked={selected} onChoose={choose} skip={step} turns={turns} selection={clip}
      speed={speed} setSpeed={opt("speed")} volume={volume} setVolume={opt("volume")}
      grid={grid} setGrid={opt("grid")} zoom={zoom} setZoom={opt("zoom")}>
      {panels.length>1&&<div className="review-switch">
        {panels.map(([kind,title])=><button key={kind} aria-label={"切换至"+title} aria-pressed={panel===kind}
          onClick={()=>kind==="zero"?selectZero(cutIndex):kind==="edge"?selectEdge(edge):selectPoint(pointIndex,false)}>
          {title}
        </button>)}
      </div>}
      {panel==="zero"&&<ZeroBar z={cut} index={cutIndex} count={cuts.length} move={moveZero} listen={listenZero}
        track={track} playing={onZero&&audio.playing?sample.split(":")[1]:""} active={onZero}
        mark={mark} marks={marks} ready={!!audio.buffer}/>}
      {panel==="audit"&&<AuditBar rec={rec} points={points} index={pointIndex} move={movePoint} listen={listen}
        playing={auditing&&audio.playing} mark={mark} marks={marks} ready={!!audio.buffer} active={auditing}/>}
      {panel==="edge"&&<EdgeBar edges={edges} edge={edge} choose={selectEdge} track={track}
        listen={margin=>sample===(margin?"margin":"edge")&&audio.playing?audio.stop():selectEdge(edge,true,margin)}
        playing={sample==="edge"&&audio.playing} marginPlaying={sample==="margin"&&audio.playing}
        mark={mark} marks={marks} ready={!!audio.buffer} active={onEdge}/>}
    </Timeline>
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
    {target&&<MarkDialog target={target} setTarget={setTarget} marks={marks}
      selected={markScope==="zero"&&cut?{kind:"zero",item:zeroItem(cut)}:
        markScope==="edge"&&edge?{kind:"edge",item:edgeItem(edge)}:
        markScope==="audit"&&point?{kind:"audit",item:pointItem(point,rec.current)}:selected}
      save={save} busy={busy} error={saveError} close={()=>setTarget("")}/>}
    {details&&<Details rec={rec} close={()=>setDetails(false)}/>}
  </main>;
}
