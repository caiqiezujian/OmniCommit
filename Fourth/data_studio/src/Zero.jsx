import React, {useState} from "react";
import {Check, ChevronLeft, ChevronRight, Flag, Info, Languages, Pause, Play} from "lucide-react";
import {Dialog, Icon, Lang, Tag, fmt, time} from "./lib";

export const zeroNames={
  zero_suspect:"疑似切点偏移",zero_early:"疑似切早",zero_late:"疑似切晚",zero_review:"待判断",
  zero_uncertain:"证据不足",zero_ok:"未见明显边界差异",zero_error:"检查失败",zero_all:"全部零间隔复核"
};
const categoryNames={suspect_early:"疑似切早",suspect_late:"疑似切晚",consistent:"未见异常",
  review:"待判断",uncertain:"证据不足",asr_error:"识别失败",invalid_window:"区间异常",audio_error:"音频异常"};
const tracks={clean:"干声",mix:"混音",source:"原音频",unavailable:"不可用"};
const interval=x=>time(x.start_ms,3)+" – "+time(x.end_ms,3);
const verdict=z=>categoryNames[z.category]||"检查失败";
const asr=x=>x.error||x.text||(x.text==null?"无识别结果":"未识别到文字");
const hint=z=>z.reason_text||z.detail||"";

function ZeroChoices({zero,value,choose}){
  return <>
    <p className="audit-guide">Qwen3-ASR 分开识别切点两侧。切早表示左侧可能还没说完，切晚表示右侧开头可能被划到左侧。仅供复听。</p>
    <div className="audit-grid">
      <div className="audit-cols"><span>全库筛选条件</span><span>录音数</span><span>切点数</span></div>
      {Object.entries(zeroNames).map(([k,label])=><div className="audit-choice" key={k}>
        <button className="audit-cols" data-zero-filter={k} disabled={!zero.counts[k]} aria-pressed={value===k} onClick={()=>choose(k)}>
          <span>{label}</span><span>{fmt(zero.counts[k])}</span><b>{fmt(zero.points[k])}</b>
          {k===value?<Check size={15}/>:<ChevronRight size={15}/>}
        </button>
      </div>)}
    </div>
  </>;
}

export function ZeroPicker({zero,value,onChoose}){
  const [open,setOpen]=useState(false);
  if(!zero?.available)return null;
  const choose=k=>{setOpen(false);onChoose(k)};
  return <>
    <button className={"audit-picker zero-picker"+(value?" active":"")} aria-label="零间隔复核" onClick={()=>setOpen(true)}>
      <Languages size={15}/><span>{zeroNames[value]||"零间隔复核"}</span>
      {!value&&<small>0 ms · ASR</small>}<ChevronRight size={14}/>
    </button>
    {open&&<Dialog className="audit-dialog" title="零间隔复核" close={()=>setOpen(false)}>
      <div className="dialog-body"><ZeroChoices zero={zero} value={value} choose={choose}/></div>
      <footer><small>{fmt(zero.rows)} 条 · {fmt(zero.events)} 处</small>
        <button className="textbutton" onClick={()=>choose("")}>清除零间隔条件</button></footer>
    </Dialog>}
  </>;
}

export function ZeroOverview({zero,browse}){
  if(!zero?.available)return null;
  return <section className="panel audit-summary">
    <h2><Languages size={17}/>零间隔复核 <small>{fmt(zero.rows)} 条 · {fmt(zero.events)} 处</small></h2>
    <ZeroChoices zero={zero} choose={zero=>browse({zero})}/>
  </section>;
}

export function zeroItem(z){
  return {id:z.index,start:z.left.start_ms,end:z.right.end_ms,
    text:z.left.ref+" → "+z.right.ref+" · "+verdict(z)};
}

function ZeroDetails({z,track,close}){
  const probes=Object.entries(z.probe_asr||{}).sort((a,b)=>Number(a[0])-Number(b[0]));
  return <Dialog title={"零间隔切点 "+z.index+" · "+verdict(z)} className="detail zero-details" close={close}>
    <div className="dialog-body">
      <dl>
        <div><dt>原切点</dt><dd>{time(z.cut_ms,3)} · {z.left.lang} → {z.right.lang}</dd></div>
        <div><dt>识别 / 播放音轨</dt><dd>{tracks[z.track]||"—"} / {track.title}</dd></div>
        {hint(z)&&<div><dt>复核线索</dt><dd>{hint(z)}</dd></div>}
        {z.detail&&z.detail!==hint(z)&&<div><dt>异常详情</dt><dd>{z.detail}</dd></div>}
        {z.warning&&<div><dt>提示</dt><dd>{z.warning}</dd></div>}
      </dl>
      {["left","right"].map((key,i)=>{
        const x=z[key],e=z.edges?.[key];
        return <section key={key}><h4>{i?"右侧":"左侧"} · {interval(x)}</h4>
          <dl>
            <div><dt>标注 · {x.lang}</dt><dd dir="auto">{x.ref}</dd></div>
            <div><dt>识别 · {x.language||"—"}</dt><dd dir="auto">{asr(x)}</dd></div>
            {Number.isFinite(e?.similarity)&&<div><dt>文本相似度</dt><dd>{(100*e.similarity).toFixed(1)}%</dd></div>}
            {!!e?.missing?.length&&<div><dt>识别少了</dt><dd dir="auto">{e.missing.join(" ")}</dd></div>}
            {!!e?.extra?.length&&<div><dt>识别多了</dt><dd dir="auto">{e.extra.join(" ")}</dd></div>}
          </dl>
        </section>;
      })}
      {probes.map(([delta,pair])=><section key={delta}>
        <h4>切点{Number(delta)>0?"后移":"前移"} {Math.abs(Number(delta))} ms
          {z.supporting_offsets_ms?.includes(Number(delta))&&<small>支持当前判断</small>}</h4>
        <dl>{pair.map((x,i)=><div key={i}><dt>{i?"右侧":"左侧"} · {x.language||"—"}</dt>
          <dd><small>{interval(x)}</small><div dir="auto">{asr(x)}</div></dd></div>)}</dl>
      </section>)}
      <p className="tip">切点偏移只用于比较识别结果。波形标记、试听和 1s Recast 都沿用原始时间戳。</p>
    </div>
  </Dialog>;
}

export function ZeroBar({z,index,count,move,track,playing,ready,listen,marks,mark,active}){
  const [details,setDetails]=useState(false);
  const target="zero:"+z.index;
  const player=(part,label)=><button className="light" disabled={!ready} aria-label={part==="both"?label:"试听"+label}
    title={(part==="both"?interval(z.left)+" / "+interval(z.right):interval(z[part]))+" · "+track.title}
    onClick={()=>listen(part)}>
    {playing===part?<Pause size={13}/>:<Play size={13} fill="currentColor"/>}{label}
  </button>;
  return <div className={"audit-bar zero-bar"+(active?" is-active":"")} aria-label="零间隔对照">
    <div className="zero-head">
      <div className="audit-index">
        <Icon icon={ChevronLeft} size={15} disabled={count<2} label="上一处零间隔" onClick={()=>move(-1)}/>
        <span>{index+1} / {count}</span>
        <Icon icon={ChevronRight} size={15} disabled={count<2} label="下一处零间隔" onClick={()=>move(1)}/>
      </div>
      <button className="zero-status" aria-label="零间隔对照详情" onClick={()=>setDetails(true)}>
        <span>{time(z.cut_ms,3)}</span>
        <b className={"edge-state "+(z.category==="consistent"?"consistent":z.category.startsWith("suspect")?"suspect":"")}>{verdict(z)}</b>
        <span className="zero-reason">{hint(z)}</span><Info size={13}/>
      </button>
      <div className="audit-tools">
        {player("both","连听两侧")}
        <button className="light audit-mark" aria-label="标记切换点" onClick={()=>mark(target)}>
          {marks[target]?<Tag label={marks[target].label}/>:<><Flag size={13}/>标记切点</>}</button>
      </div>
    </div>
    {["left","right"].map((key,i)=><div key={key} className={"zero-side "+key}>
      {player(key,i?"右侧":"左侧")}
      <button className="zero-copy" aria-label={(i?"右侧":"左侧")+"完整文本"} onClick={()=>setDetails(true)}>
        <div><Lang lang={z[key].lang}/><span><bdi>{z[key].ref}</bdi></span></div>
        <div><small>识别</small><span><bdi>{asr(z[key])}</bdi></span></div>
      </button>
    </div>)}
    {details&&<ZeroDetails z={z} track={track} close={()=>setDetails(false)}/>}
  </div>;
}
