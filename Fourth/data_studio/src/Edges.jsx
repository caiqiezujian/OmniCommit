import React, {useState} from "react";
import {AudioLines, Check, ChevronRight, Flag, Info, Pause, Play} from "lucide-react";
import {Dialog, Tag, fmt, range, s} from "./lib";

export const edgeNames={
  edge_head:"开头疑似有误",edge_tail:"末尾疑似有误",
  edge_leading:"首段前未标注 > 3 s",edge_trailing:"末段后未标注 > 3 s",edge_review:"待判断或证据不足",
  edge_ok:"首尾均一致",edge_error:"检查失败",edge_all:"全部已检查录音"
};
const sides={head:"开头",tail:"末尾"};
const categories={suspect:"疑似有误",review:"待判断",uncertain:"证据不足",consistent:"一致",error:"检查失败"};
const tracks={clean:"干声",mix:"混音",source:"原音频"};
const coverage=edges=>(edges.pilot?"试跑":edges.live&&!edges.done?"实时":"已检查")+" "+fmt(edges.rows)+
  (edges.live&&edges.total?" / "+fmt(edges.total):"")+" 条";

function EdgeProgress({edges}){
  if(!edges.live)return null;
  const percent=Math.min(100,(100*edges.rows/(edges.total||1)));
  return <div className="edge-progress" role="status">
    <div><span>{coverage(edges)}</span><b>{edges.done?"已完成":percent.toFixed(1)+"%"}</b></div>
    <div className="progress"><i style={{width:percent+"%"}}/></div>
    {edges.error&&<span className="danger">{edges.error}</span>}
  </div>;
}

function EdgeChoices({edges,selected,choose}){
  return <>
    <p className="audit-guide">Qwen3-ASR 分别复听首段和末段。按全库录音数统计，同一条可命中多个条件。识别差异仅供核对。</p>
    <div className="edge-choices">
      {Object.entries(edgeNames).map(([key,title])=>{
        const count=edges.counts[key]||0;
        return <button key={key} data-edge-filter={key} disabled={!count} aria-pressed={selected===key}
          onClick={()=>choose(key)}>
          <span>{title}</span><b>{fmt(count)}</b>{selected===key?<Check size={14}/>:<ChevronRight size={14}/>}
        </button>;
      })}
    </div>
  </>;
}

export function EdgePicker({edges,value,onChoose}){
  const [open,setOpen]=useState(false);
  if(!edges?.available)return null;
  const choose=k=>{setOpen(false);onChoose(k)};
  return <>
    <button className={"audit-picker edge-picker"+(value?" active":"")} aria-label="首尾复核" onClick={()=>setOpen(true)}>
      <AudioLines size={15}/><span>{edgeNames[value]||"首尾复核"}</span>
      {!value&&<small>{edges.pilot?"试跑 · ":""}Qwen3-ASR</small>}<ChevronRight size={14}/>
    </button>
    <EdgeProgress edges={edges}/>
    {open&&<Dialog className="audit-dialog" title="首尾复核" close={()=>setOpen(false)}>
      <div className="dialog-body"><EdgeChoices edges={edges} selected={value} choose={choose}/></div>
      <footer><small>{coverage(edges)}</small><button className="textbutton" onClick={()=>choose("")}>清除首尾条件</button></footer>
    </Dialog>}
  </>;
}

export function EdgeOverview({edges,browse}){
  if(!edges?.available)return null;
  return <section className="panel audit-summary">
    <h2><AudioLines size={17}/>首尾复核 {!edges.live&&<small>{coverage(edges)}</small>}</h2>
    <EdgeProgress edges={edges}/>
    <EdgeChoices edges={edges} choose={edge=>browse({edge})}/>
  </section>;
}

export function initialEdge(edges,filter){
  const side={edge_head:"head",edge_tail:"tail",edge_leading:"head",edge_trailing:"tail"}[filter];
  const match=edges.find(e=>e.side===side||filter==="edge_error"&&e.category==="error"||
    filter==="edge_review"&&["review","uncertain"].includes(e.category));
  if(match)return match;
  for(const category of ["suspect","review","uncertain","error"]){
    const edge=edges.find(e=>e.category===category);
    if(edge)return edge;
  }
  return edges[0];
}

export const edgeItem=e=>({id:e.side,start:e.start_ms,end:e.end_ms,
  text:"标注 "+(e.ref||"—")+" · 识别 "+(e.text||e.reason||"—")});
export const playable=e=>Number.isFinite(e.start_ms)&&Number.isFinite(e.end_ms)&&e.end_ms>e.start_ms;

export function EdgeBar({edges,edge,choose,track,mark,marks,playing,listen,ready,active,marginPlaying}){
  const [details,setDetails]=useState(false);
  if(!edge)return null;
  const e=edge,head=e.side==="head",dest="edge:"+e.side;
  const interval=playable(e)?range(edgeItem(e)):"";
  const gap=e.gap_ms==null?"":e.gap_ms<0?"越界 "+s(-e.gap_ms,3)+" s":(head?"首段前 ":"末段后 ")+s(e.gap_ms,3)+" s";
  const margin=e.gap_ms>0&&e.pad_observed_ms>0&&Number.isFinite(e.anchor_ms);
  const hint=[e.missing&&"识别少了「"+e.missing+"」",e.extra&&"识别多了「"+e.extra+"」"].filter(Boolean).join(" · ");
  const chosenTrack=tracks[e.track];
  const actualTrack=tracks[track.key]||track.title;
  const trackHint=chosenTrack&&e.track!==track.key?"ASR 用"+chosenTrack+"，当前播放"+actualTrack:actualTrack;
  return <div className={"audit-bar edge-bar"+(active?" is-active":"")} aria-label="首尾对照">
    <div className="edge-sides">
      {edges.map(x=><button key={x.side} aria-pressed={x.side===e.side} aria-label={sides[x.side]}
        title={sides[x.side]+" · "+categories[x.category]} onClick={()=>choose(x)}>
        <i className={"edge-state "+x.category}/>{sides[x.side]}
      </button>)}
    </div>
    <div className={"edge-info "+e.side}>
      <div className="edge-meta">
        <b className={"edge-state "+e.category}>{categories[e.category]}</b>
        {margin?<button className="edge-gap" aria-label={head?"试听首段前":"试听末段后"}
          title={"试听未标注区间靠近标注的 "+s(e.pad_observed_ms,3)+" s"} disabled={!ready} onClick={()=>listen(true)}>
          {marginPlaying?<Pause size={11}/>:<Play size={11}/>} {gap}</button>:gap&&<span>{gap}</span>}
        <button className="edge-reason" aria-label="首尾对照详情" title="查看完整文本、时间戳和音轨"
          onClick={()=>setDetails(true)}>
          <span>{hint||e.reason||e.warning}</span><Info size={13}/>
        </button>
      </div>
      <button className="edge-script" aria-label="查看完整对照文本" onClick={()=>setDetails(true)}>
        <div className="edge-ref"><small>标注</small><span><bdi>{e.ref||"—"}</bdi></span></div>
        <div className="edge-text"><small>识别</small><span><bdi>{e.text||(e.category==="error"?"检查失败":"未识别到文字")}</bdi></span></div>
      </button>
    </div>
    <div className="audit-tools">
      <button className="light" title={trackHint+" · "+interval} aria-label="试听首尾片段"
        onClick={()=>listen(false)} disabled={!ready||!interval}>
        {playing?<Pause size={13}/>:<Play size={13} fill="currentColor"/>}
        {playing?"暂停":actualTrack+" · "+(interval?s(e.end_ms-e.start_ms,1)+" s":"—")}
      </button>
      <button className="light audit-mark" onClick={()=>mark(dest)} aria-label="标记首尾片段">
        {marks[dest]?<Tag label={marks[dest].label}/>:<><Flag size={14}/>标记{sides[e.side]}</>}</button>
    </div>
    {details&&<Dialog title={sides[e.side]+" · Qwen3-ASR 对照"} className="detail" close={()=>setDetails(false)}>
      <div className="dialog-body">
        <dl>
          {[["原标注",e.ref],["识别结果",e.text||(e.category==="error"?"检查失败":"未识别到文字")],
            ["识别少了",e.missing],["识别多了",e.extra],["判断",e.reason||categories[e.category]],
            ["标注 / 识别语种",[e.lang||"—",e.language||"—"].join(" / ")],
            [head?"首段开始":"末段结束",e.anchor_ms!=null&&s(e.anchor_ms,3)+" s"],
            [e.gap_ms<0?"时间戳异常":"未标注时长",gap],["复听区间",interval],
            ["参考范围",e.partial_ref&&(head?"标注末尾":"标注开头")+"超出复听区间，请只核对"+sides[e.side]],
            ["识别音轨",chosenTrack],["播放音轨",actualTrack],
            ["标注外能量",e.pad_observed_ms>0&&e.pad_peak_dbfs!=null&&
              "相邻 "+s(e.pad_observed_ms,3)+" s 内最高 20 ms RMS "+e.pad_peak_dbfs+" dBFS"],
            ["提示",e.warning]].map(([k,v])=>v&&<div key={k}><dt>{k}</dt><dd dir="auto">{v}</dd></div>)}
        </dl>
        <p className="tip">首段前和末段后是未标注区间，可能含有语音或背景音。可在波形上定位复听。切换播放音轨不会改变识别结果。</p>
      </div>
    </Dialog>}
  </div>;
}
