import React, {useState} from "react";
import {Info, ArrowRight, Check, ChevronLeft, ChevronRight, CircleDot, Download,
  Flag, Headphones, Languages, LoaderCircle, Pause, Play, Scissors, TextQuote} from "lucide-react";
import {Dialog, Icon, Lang, Tag, fmt, time, request, saveDownload} from "./lib";

// Counts are source-wide. An event may match more than one category, but a row
// matches a given category at most once.
const groups=[
  {title:"语种切换",icon:Languages,keys:{
    zero:"零间隔 · 0 ms",zero_quiet:"零间隔且低能量 ≥ 80 ms",short_zero:"缩短过的录音 · 零间隔",
    short_zero_hint:"曾缩短 · 旧标注 200–400 ms → 0 ms",
    overlap_switch:"负间隔 · 标注交叠",gap80:"0 < 间隔 ≤ 80 ms",gap200:"80 < 间隔 ≤ 200 ms",
    gap400:"200 < 间隔 ≤ 400 ms",gap_long:"间隔 > 400 ms",switch:"全部切换点"},
    note:"间隔取后段起点减前段终点。缩短按录音计，零间隔也可能是正常接话。"},
  {title:"切换前句号",icon:TextQuote,keys:{
    period_zh_fast:"涉及中文 · 带句号 · 间隔 0–200 ms",period_zh:"涉及中文的切换前句号",
    period_fast:"带句号 · 间隔 0–200 ms",period:"全部切换前句号"},
    note:"只定位已有句号。请听前一句是否说完，结合语气判断标点是否合适。"},
  {title:"录音末尾",icon:Scissors,keys:{
    tail_loud:"尾隙 0–160 ms 且仍有能量",tail_close:"尾隙 0–160 ms",tail_near:"160 < 尾隙 ≤ 320 ms",
    tail_safe:"尾隙 > 320 ms · 对照",tail_over:"标注超过音频结尾",audio_error:"音频头读取失败",tail:"全部录音末尾"},
    note:"尾隙取录音时长减末段结束时间。尾部能量可能来自背景音，请核对末句是否完整、有没有多出的字。"}
];
export const auditNames=Object.assign({},...groups.map(g=>g.keys));
const limit=50000;
const ms=n=>n==null?"未知":(n===0?"0":Math.abs(n)<.001?(n>0?"<0.001":"−<0.001"):String(+n.toFixed(3)))+" ms";
const trackNames={clean:"干声",mix:"混音",source:"原音频"};

function Categories({audit,picked,choose,src,toast}){
  const [group,setGroup]=useState(()=>groups.find(g=>g.keys[picked])||groups[0]);
  const [saving,setSaving]=useState("");
  async function download(key){
    setSaving(key);
    try{
      const res=await request(src+"/audit-export?audit="+key+"&limit="+limit,{},true);
      await saveDownload(res,src+"_"+key+(audit.points[key]>limit?"_first_"+limit:"")+".jsonl");
    }catch(e){toast(e.message)}finally{setSaving("")}
  }
  return <>
    <div className="audit-tabs">
      {groups.map(({title,icon:Glyph},i)=><button key={title} aria-pressed={group.title===title}
        onClick={()=>setGroup(groups[i])}><Glyph size={15}/>{title}</button>)}
    </div>
    <p className="audit-guide">{group.note}</p>
    <div className={"audit-grid"+(src?" exports":"")}>
      <div className="audit-cols"><span>全库筛选条件</span><span>录音数</span><span>位置数</span></div>
      {Object.entries(group.keys).map(([k,title])=>{
        const rows=audit.counts[k]||0,points=audit.points[k]||0;
        return <div className="audit-choice" key={k}>
          <button className="audit-cols" disabled={!rows} aria-pressed={k===picked} onClick={()=>choose(k)}>
            <span>{title}</span><span>{fmt(rows)}</span><b>{fmt(points)}</b>
            {k===picked?<Check size={15}/>:<ChevronRight size={15}/>}
          </button>
          {src&&<Icon icon={saving===k?LoaderCircle:Download} size={15} className={saving===k?"spin":""}
            disabled={!points||!!saving} label={"导出"+title+(points>limit?"（前 5 万处）":"")}
            onClick={()=>download(k)}/>}
        </div>;
      })}
    </div>
  </>;
}

export function AuditPicker({audit,value,onChoose}){
  const [open,setOpen]=useState(false);
  if(!audit?.available)return null;
  const choose=k=>{setOpen(false);onChoose(k)};
  return <>
    <button className={"audit-picker"+(value?" active":"")} aria-label="专项审听" onClick={()=>setOpen(true)}>
      <Headphones size={15}/><span>{auditNames[value]||"专项审听"}</span>
      {!value&&<small>切换 · 句号 · 末尾</small>}<ChevronRight size={14}/>
    </button>
    {open&&<Dialog className="audit-dialog" title="专项审听" close={()=>setOpen(false)}>
      <div className="dialog-body">
        <Categories audit={audit} picked={value} choose={choose}/>
      </div>
      <footer>
        <small>{audit.done?"已扫描":audit.active?"正在扫描":"暂停扫描"} {fmt(audit.rows)} 条 · 仅供抽听</small>
        <button className="textbutton" onClick={()=>choose("")}>清除专项条件</button>
      </footer>
    </Dialog>}
  </>;
}

export function AuditOverview({info,browse,toast}){
  const {audit}=info;
  if(!audit?.available)return null;
  return <section className="panel audit-summary">
    <h2><Headphones size={17}/>专项审听 <small>{audit.done?"已扫描":"正在扫描"} {fmt(audit.rows)} 条</small></h2>
    <Categories audit={audit} choose={audit=>browse({audit})} src={info.key} toast={toast}/>
    <p>点选一行进入审听。不同条件可能重叠，下载每类前 {fmt(limit)} 个位置。候选仅供核对，未修改音频或标注。</p>
  </section>;
}

export function pointItem(event,phrases){
  const l=phrases[event.left-1],r=event.right?phrases[event.right-1]:null;
  return {id:event.index,start:event.play_start_ms,end:event.play_end_ms,
    text:[l,r].filter(Boolean).map(p=>p.lang.toUpperCase()+" · "+p.text).join(" → ")};
}

export function AuditBar({rec,points,index,move,listen,playing,mark,marks,ready,active}){
  const [details,setDetails]=useState(false);
  const point=points[index];
  if(!point)return null;
  const tail=point.kind==="tail",gap=point.gap_ms;
  const left=rec.current[point.left-1],right=rec.current[point.right-1];
  const at=time(point.end_ms,3);
  const boundary=tail?at:at+" → "+time(point.start_ms,3);
  const cue=point.cue;
  const measured=cue?.quiet_ms!=null;
  const more=[
    measured&&(trackNames[point.track]||"")+"低能量 "+ms(cue.quiet_ms),
    point.clip_gap_ms!=null&&"拼接间隔 "+ms(point.clip_gap_ms),
    point.old_hint_gap_ms!=null&&"旧标注间隔 "+ms(point.old_hint_gap_ms),
    point.shortened&&"录音曾缩短",
    measured&&cue.rms_dbfs!=null&&"RMS "+cue.rms_dbfs+" dBFS"
  ].filter(Boolean);
  const action=tail?"听最后 4 秒":"听前后各 2 秒";
  const dest="audit:"+point.index;
  const canPlay=ready&&point.play_end_ms>point.play_start_ms;
  return <div className={"audit-bar"+(active?" is-active":"")} aria-label="审听点">
    <div className="audit-index">
      <Icon icon={ChevronLeft} size={16} label="上一处审听点" disabled={points.length<2} onClick={()=>move(-1)}/>
      <span>{index+1} / {points.length}</span>
      <Icon icon={ChevronRight} size={16} label="下一处审听点" disabled={points.length<2} onClick={()=>move(1)}/>
    </div>
    <button className="audit-info" aria-label="审听点详情" title="查看时间与能量线索" onClick={()=>setDetails(true)}>
      <div className="audit-meta">
        <b><CircleDot size={13}/>{tail?"录音末尾":"语种切换"}<Info size={12}/></b>
        <span className="audit-at" title={boundary}>{at}</span>
        <span>{tail?"尾隙":"间隔"} {ms(gap)}</span>
        {!tail&&point.period&&<span className="audit-dot">句号</span>}
        {!!more.length&&<span className="audit-extra" title={more.join(" · ")}>{more.join(" · ")}</span>}
      </div>
      <div className="audit-script">
        <Lang lang={point.from_lang}/><span className="audit-words" title={left?.text} dir="auto">{left?.text}</span>
        {!tail&&<><ArrowRight size={13}/><Lang lang={point.to_lang}/>
          <span className="audit-words" title={right?.text} dir="auto">{right?.text}</span></>}
      </div>
    </button>
    <div className="audit-tools">
      <button className="light audit-listen" title={action+" (E) · "+time(point.play_start_ms,3)+" – "+time(point.play_end_ms,3)}
        disabled={!canPlay} onClick={listen}>{playing?<Pause size={13}/>:<Play size={13} fill="currentColor"/>}
        {playing?"暂停审听":action}</button>
      <button className="light audit-mark" onClick={()=>mark(dest)} aria-label="标记此处">
        {marks[dest]?<Tag label={marks[dest].label}/>:<><Flag size={14}/>标记此处</>}</button>
    </div>
    {details&&<Dialog title={"审听点 "+point.index+" · "+(tail?"录音末尾":"语种切换")}
      className="detail" close={()=>setDetails(false)}>
      <div className="dialog-body">
        <dl>
          {[["前段",left?.lang.toUpperCase()+" · "+left?.text],
            ["后段",!tail&&right?.lang.toUpperCase()+" · "+right?.text],
            [tail?"末段结束":"前段止 → 后段起",boundary],
            [tail?"尾隙":"标注间隔",ms(gap)],["录音曾缩短",point.shortened&&"是"],
            ["拼接片段间隔",point.clip_gap_ms!=null&&ms(point.clip_gap_ms)],
            ["旧标注参考间隔",point.old_hint_gap_ms!=null&&ms(point.old_hint_gap_ms)],
            ["能量参考音轨",trackNames[point.track]],
            ["连续低能量",measured&&ms(cue.quiet_ms)],
            ["局部 RMS",measured&&cue.rms_dbfs!=null&&cue.rms_dbfs+" dBFS"],
            ["相对能量",measured&&cue.relative_db!=null&&cue.relative_db+" dB"],
            ["命中条件",point.keys.map(k=>auditNames[k]).filter(Boolean).join("、")],
            ["音频提示",point.audio_error||point.audio_warning]
          ].map(([k,v])=>v&&<div key={k}><dt>{k}</dt><dd dir="auto">{v}</dd></div>)}
        </dl>
        <p className="tip">在{tail?"音频结尾":"切换中点"}附近记录连续低能量时长，可能受底噪影响。请以实际听感为准，切换播放音轨不会重新计算这些数值。</p>
      </div>
    </Dialog>}
  </div>;
}
