import React, {Fragment, useEffect, useRef} from "react";
import {ArrowRight, ArrowRightLeft, AudioLines, Columns2, Flag, Headphones, Languages, List,
  LocateFixed, Play, StepForward, Timer, UserRound} from "lucide-react";
import {activeAt, events, Lang, modes, Notice, origins, range, Select, s, Tag, time, tint} from "./lib";

const decide=(kind,item)=>kind+":"+item.id;
function useFollow(playing,follow,position) {
  const scroller=useRef();
  useEffect(()=>{
    const track=scroller.current;
    if(!track||(!follow&&playing))return;
    const el=track.querySelector('[data-index="'+position+'"]');
    if(!el)return;
    const view=track.getBoundingClientRect(), rect=el.getBoundingClientRect();
    if(rect.top<view.top+29||rect.bottom>view.bottom-4)
      track.scrollTo({top:track.scrollTop+rect.top-view.top-view.height*.33, behavior:playing?"instant":"smooth"});
  },[position,follow,playing]);
  return scroller;
}

function FlagButton({mark,onClick}) {
  return <button className={"flag"+(mark?" set":"")} title={mark?.note||"标记这一行"} aria-label="标记这一行"
    onClick={e=>{e.stopPropagation();onClick()}}>
    {mark?<Tag label={mark.label}/>:<Flag size={15}/>}
  </button>;
}
function No({id,live,playing}) {
  return <span className="num">
    {live&&playing?<AudioLines size={16}/>:<>{String(id).padStart(2,"0")}<Play size={13} fill="currentColor"/></>}
  </span>;
}
function Timing({item}) {
  return <span className="segment-time" title={range(item)}>{s(item.start)}<i>–</i>{s(item.end)}</span>;
}
function PhraseList({kind,items,selected,now,follow,playing,marks,mark,choose,mini=false}) {
  const current=activeAt(items,now);
  const active=playing ? current?.id : selected?.kind===kind ? selected.item.id : current?.id;
  const scroll=useFollow(playing,follow,active);
  return <div className={"table-scroll"+(mini?" mini":"")} ref={scroll}>
    <div className="segment-head">
      <span>#</span><span>时间范围 (s)</span><span>时长</span><span>语种</span><span>说话人</span>
      <span>切分文本</span><span>复核</span>
    </div>
    {items.map((p,i)=>{
      const prev=items[i-1];
      const switched=!!prev&&prev.lang!==p.lang;
      const speaker=!!prev&&prev.speaker!==p.speaker;
      const simultaneous=playing&&p.start<=now&&now<p.end;
      const live=active===p.id||simultaneous;
      const info=[origins[p.origin]||p.backend, modes[p.mode]||p.mode,
        `原段 ${p.parent}${p.span?" / span "+p.span:""}`].filter(Boolean).join(" · ");
      const diff=prev?p.start-prev.end:0;
      return <Fragment key={p.id}>
        {(switched||speaker)&&!mini&&<div className={"divider "+(switched?"switch":"")}>
          <div className="line"/>
          <button title="试听切换点前后各 800 ms" onClick={()=>choose(p,kind,"boundary")}>
            {switched?<Languages size={13}/>:<UserRound size={13}/>}
            {switched?`${prev.lang.toUpperCase()} → ${p.lang.toUpperCase()}`:"换人"}
            <i/>{diff<0?"交叠":"间隔"} {Math.round(Math.abs(diff))} ms
            <Headphones size={12}/>
          </button><div className="line"/>
        </div>}
        <div data-index={p.id} className={"segment-line"+(live?" active":"")}
          onClick={()=>choose(p,kind)} title={info+" · 点击试听"}>
          <No id={p.id} live={live} playing={playing}/>
          <Timing item={p}/><span className={"length"+(p.end-p.start>3000||p.end<=p.start?" risk":"")}>{s(p.end-p.start)}s</span>
          <div><Lang lang={p.lang}/></div>
          <span className="speaker"><UserRound size={13}/>{p.speaker}</span>
          <span className="bodytext" dir="auto">{p.text}
            {p.origin?.startsWith("original")&&<small className="old-pill">回退</small>}
          </span>
          <FlagButton mark={marks[decide(kind,p)]} onClick={()=>mark(decide(kind,p))}/>
        </div>
      </Fragment>;
    })}
  </div>;
}

function RawText({text}) {
  return <span className="bodytext" dir="auto">
    {text.split("<|SPK_CHANGE|>").map((s,i)=><Fragment key={i}>
      {i>0&&<span className="speaker-token" title="<|SPK_CHANGE|>"><ArrowRightLeft size={12}/>SPK</span>}{s}
    </Fragment>)}
  </span>;
}

function TurnList({rec,turns,recast,now,selected,playing,follow,marks,mark,choose,raw,setRaw}) {
  const active=(playing||selected?.kind!=="turn")?activeAt(turns,now)?.id:selected.item.id;
  const ref=useFollow(playing,follow,active);
  if(!recast)return <Notice loading>按 1 秒重铸中…</Notice>;
  if(recast.current.error)return <Notice error={"当前录音无法重铸。"+recast.current.error}/>;
  const {stats,meta,terminal,term}=recast.current;
  const prior=recast.before;
  const paired=!!prior&&!prior.error;
  const diffs=paired?turns.filter((p,i)=>prior.turns[i]?.action!==p.action).length:0;
  const current=turns[(active||1)-1];
  const spans=current?rec.current.filter(p=>p.end>current.start&&p.start<current.end):[];
  const pending=turns.filter((p,i)=>p.action==="DIRECT"&&p.start-p.since>=3000);
  const jump=pending.find(p=>p.id>(active||0))||pending[0];
  return <>
    <div className="turn-summary">
      <span className="action wait">WAIT <b>{stats.wait_audio_turns}</b></span>
      <span className="action direct">DIRECT <b>{stats.direct_audio_turns}</b></span>
      <span>换语种等待 {stats.switch_deferred_turns}</span>
      <span>{term?"术语合并 "+stats.term_joins:"短语等待 "+stats.short_deferred_turns}</span>
      {paired&&<span>动作变化 {diffs+Math.max(0,prior.turns.length-turns.length)}</span>}
      {jump&&<button className="jump-wait" title="跳到连续 WAIT 至少 3 秒后出字的轮次，并从上次出字后开始听"
        onClick={()=>choose(jump,"turn","since")}><Timer size={13}/>长等待 {pending.length}<StepForward size={12}/></button>}
      <div className="grow"/>
      <button className={"small-toggle"+(raw?" active":"")} onClick={()=>setRaw(!raw)}>协议原文</button>
    </div>
    {prior?.error&&<div className="warning">旧标注无法重铸。{prior.error}</div>}
    {current&&<div className="intersect" title="仅列出时间戳与本轮音频相交的完整短语，不代表这些文字全部在这一秒发声">
      <span>第 {current.id} 轮相交短语</span>
      {!spans.length&&<em>无相交标注</em>}
      {spans.map(p=><span className={"tint "+tint(p.lang)} key={p.id} dir="auto"
        title={range(p)+" · "+p.lang+" · "+p.speaker+" · "+p.text}>{p.text}</span>)}
    </div>}
    <div className={"table-scroll turn-table"+(paired?" paired":"")} ref={ref}>
      <div className="turn-head">
        <span>#</span><span>真实区间 (s)</span>{paired&&<span>旧动作</span>}<span>当前动作</span>
        <span>本轮提交文本</span><span>复核</span>
      </div>
      {turns.map((p,i)=>{
        const before=prior?.turns?.[i], changed=paired&&before?.action!==p.action;
        return <div key={p.id} data-index={p.id} className={"turn-line"+(p.id===active?" active":"")+(changed?" changed":"")}
          title={range(p)+" · 当前 "+p.raw+(before?"\n旧版 "+before.raw:"")}
          onClick={()=>choose(p,"turn")}>
          <No id={p.id} live={p.id===active} playing={playing}/>
          <div><Timing item={p}/>{Math.abs(p.input-p.end+p.start)>.01&&
            <small className="padded">补齐至 {s(p.input,3)}s</small>}</div>
          {paired&&<div><span className="prior">{before?.action||"—"}</span>{changed&&<ArrowRight size={12}/>}</div>}
          <div><span className={"action "+p.action.toLowerCase()}>{p.action}</span></div>
          <div className="commit">
            {raw?<code>{p.raw}</code>:p.action==="WAIT"?<span className="dash">—</span>:<RawText text={p.text}/>}
            {p.events.filter(kind=>kind!=="speaker_change").map(k=><small key={k}>{events[k]||k}</small>)}
            {before&&before.raw!==p.raw&&before.action==="DIRECT"&&<div className="former">旧　{before.raw}</div>}
          </div>
          <FlagButton mark={marks[decide("turn",p)]} onClick={()=>mark(decide("turn",p))}/>
        </div>
      })}
      {paired&&prior.turns.slice(turns.length).map(p=>
        <div className="turn-extra" key={p.id}>仅旧标注存在　第 {p.id} 轮　{range(p)}　{p.raw}</div>)}
      <div className="end-note">按时间戳实时重铸 · short-open · 300 ms 接续
        {meta.terminal_period_removed&&" · 已去除尾句号"}
        {terminal&&` · <end_of_audio> → ${terminal}（无音频轮）`}
        {rec.length-turns[turns.length-1]?.end>1&&" · 未监督尾音 "+s(rec.length-turns[turns.length-1].end,3)+"s"}</div>
    </div>
  </>;
}

const tabs=[["segments",List,"切分文本"],["compare",Columns2,"新旧对比"],["recast",Timer,"1s Recast"]];

export function Transcript({rec,mode,setMode,turns,recast,recastError,raw,setRaw,follow,setFollow,
    padding,setPadding,selected,now,playing,marks,mark,choose}) {
  const common={now,playing,selected,follow,marks,mark,choose};
  return <section className="panel transcript">
    <div className="tab-bar">
      <div className="tabs">
        {tabs.map(([key,Glyph,title])=><button key={key} aria-label={title} aria-pressed={mode===key} className={mode===key?"active":""}
          onClick={()=>setMode(key)}><Glyph size={16}/>{title}
          {key==="segments"&&<span>{rec.current.length}</span>}</button>)}
      </div>
      <div className="table-tools">
        {mode!=="recast"&&<Select label="试听前后留白" className="edge" value={padding}
          onChange={v=>setPadding(+v)} items={{0:"精确区间",300:"前后 300 ms",500:"前后 500 ms"}}/>}
        <button className={"follow"+(follow?" active":"")} onClick={()=>setFollow(!follow)}
          title="播放时滚动到当前片段"><LocateFixed size={15}/>跟随</button>
      </div>
    </div>
    {mode==="segments"&&<PhraseList kind="current" items={rec.current} {...common}/>}
    {mode==="compare"&&(rec.before.length?
      <div className="compare">
        {[[rec.before,"before","原标注"],[rec.current,"current",rec.status==="original"?"当前 · 整条保留":"当前标注"]].map(([items,k,name])=>
          <section key={k}>
            <header><span className={"dot "+k}/>{name}<span className="muted">{items.length} 段</span></header>
            <PhraseList mini kind={k} items={items} {...common}/>
          </section>)}
      </div>:<Notice>当前录音没有可核对的原标注。首批断点可直接对比，导出文件需保留对应的来源映射与干声清单。</Notice>)}
    {mode==="recast"&&(recastError?<Notice error={recastError}/>:
      <TurnList rec={rec} turns={turns} recast={recast} raw={raw} setRaw={setRaw} {...common}/>)}
  </section>;
}

export function Audition({selected,choose,turns,info}) {
  const {kind,item:p}=selected||{};
  if(!p)return <span className="muted">点选任一片段试听</span>;
  const cmds=kind==="turn"?[["exact","本轮"],["since","上次出字后"],["prefix","截至本轮"],["next","连听下一轮"]]:
    [["exact","本段"],["boundary","起点 ±0.8s"],["end","终点 ±0.8s"],["pair","前段 + 本段"]];
  return <div className="audition">
    <span className="selected-num" title={range(p)}>{kind==="turn"?"轮次":kind==="before"?"旧段":"选段"} {String(p.id).padStart(2,"0")}</span>
    {cmds.map(([cmd,title])=><button key={cmd} disabled={cmd==="pair"&&p.id===1||cmd==="next"&&p.id===turns.length}
      className={info===cmd?"active":""} onClick={()=>choose(p,kind,cmd)}>{title}</button>)}
  </div>;
}
