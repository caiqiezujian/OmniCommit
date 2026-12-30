import React, {memo, useLayoutEffect, useRef, useState} from "react";
import {Play, Pause, ZoomIn, ZoomOut, Volume2,VolumeX,Repeat2,SkipBack,SkipForward,
  ScanLine,AudioLines, Headphones, TriangleAlert, LoaderCircle, CornerDownLeft} from "lucide-react";
import {clamp, Icon, Select, time, range, tint} from "./lib";

function draw(canvas,buf,ms){
  const width=canvas.clientWidth, height=canvas.clientHeight;
  if(!width||!height)return;
  const dpi=Math.min(2,window.devicePixelRatio||1);
  canvas.width=Math.ceil(width*dpi); canvas.height=Math.ceil(height*dpi);
  const g=canvas.getContext("2d");
  g.scale(dpi,dpi);
  const samples=buf.getChannelData(0);
  const bars=Math.ceil(width/3), piece=samples.length/bars;
  const heights=new Float32Array(bars);
  let max=0;
  for(let i=0;i<bars;i++){
    let peak=0, sum=0;
    for(let j=Math.floor(piece*i);j<Math.floor(piece*(i+1));j++){
      const v=Math.abs(samples[j]);
      peak=Math.max(peak,v);
      sum+=v*v;
    }
    heights[i]=0.53*peak+0.47*Math.sqrt(sum/piece);
    max=Math.max(max,heights[i]);
  }
  g.fillStyle="#7764ec";
  for(let i=0;i<bars;i++){
    const h=Math.max(1.3,(height-5)*Math.pow(heights[i]/(max||1),.85));
    const x=i*width/bars;
    g.fillRect(x,(height-h)/2,Math.min(2,width/bars*.68),h);
  }
}
export const Wave=memo(function Wave({buf,ms}) {
  const canvas=useRef(null);
  useLayoutEffect(()=>{
    if(!buf)return;
    const c=canvas.current, obs=new ResizeObserver(()=>draw(c,buf,ms));
    obs.observe(c);draw(c,buf,ms);
    return ()=>obs.disconnect();
  },[buf,ms]);
  return <canvas className="signal" ref={canvas} aria-label="当前音轨波形"/>;
});

const Lane=memo(function Lane({items,onChoose,ms,selected,kind,width}) {
  const ends=[];
  const rects=items.map(item=>{
    let line=ends.findIndex(t=>t<=item.start);
    if(line<0)line=ends.length;
    ends[line]=item.end;
    const cls=kind==="turn"?item.action.toLowerCase():tint(item.lang);
    const title=range(item)+" · "+(kind==="turn"?item.raw:item.lang+" "+item.speaker+" · "+item.text);
    const pixels=(item.end-item.start)*width/ms;
    const label=kind==="turn"?(pixels<55?item.action[0]:item.action):(pixels<40?item.id:item.text);
    return <button key={item.id} className={`stripe tint ${cls} ${selected===item.id?"chosen":""} ${pixels<40?"narrow":""}`}
      style={{left:item.start/ms*100+"%",width:(item.end-item.start)/ms*100+"%",top:line*24}}
      aria-label={title} title={title} onClick={e=>{e.stopPropagation();onChoose(item,kind)}}>
      <span>{pixels>10?label:""}</span>
    </button>;
  });
  return <div className="lane" style={{height:24*Math.max(1,ends.length)}}>{rects}</div>;
});

const Ruler=memo(function Ruler({width,ms,showGrid}) {
  if(!width||ms<=0)return <div className="ruler"/>;
  const unit=Math.max(1,Math.ceil(62*ms/width/1000))*1000;
  const count=Math.ceil(ms/unit);
  return <>
    <div className="ruler">{Array.from({length:count},(_,i)=>
      (ms-i*unit)/ms*width>40&&<span key={i} style={{left:100*i*unit/ms+"%"}}>{time(i*unit,0)}</span>)}
    </div>
    <div className={"gridlines "+(showGrid?"":"hidden")} style={{backgroundSize:100000/ms+"% 100%"}}/>
  </>;
});

export function Timeline({rec,audio,track,setTrack,mode,picked,onChoose,skip,turns,selection,auditPoint,children,
  speed,setSpeed,volume,setVolume,grid,setGrid,zoom,setZoom}) {
  const {playing,pos,loop,buffer,error,play,seek,toggle,repeat}=audio;
  const ms=rec.length, wrapper=useRef(), area=useRef();
  const [width,setWidth]=useState(0);
  const [hover,setHover]=useState(null);
  const target = picked?.item;
  const live = track && !error && buffer;
  const lanes = mode==="recast" ? [["current",rec.current],["turn",turns]]
    : mode==="compare" ? [["before",rec.before],["current",rec.current]] : [["current",rec.current]];
  useLayoutEffect(()=>{
    const obs=new ResizeObserver(()=>setWidth(area.current?.clientWidth||0));
    obs.observe(area.current);
    return ()=>obs.disconnect();
  },[]);
  useLayoutEffect(()=>{
    if(!width)return;
    const frame=wrapper.current;
    const left=pos/ms*width;
    if(left<frame.scrollLeft||left>frame.scrollLeft+frame.clientWidth-6)
      frame.scrollLeft=Math.max(0,left-frame.clientWidth*.3);
  },[pos,width,ms]);
  const point=e=>clamp((e.clientX-area.current.getBoundingClientRect().left)/width*ms,0,ms);
  const region=selection||target;
  const position=t=>clamp(t/ms*100,0,100)+"%";
  return <section className="panel player">
    <div className="player-toolbar">
      <div className="track-switch">
        <AudioLines className="wave-icon" size={19}/>
        <span className="audio-title">音频波形</span>
        <div className="vline"/>
        {rec.tracks.length===1 ? <span className="mono-label">原音频</span> :
          <div className="switcher">{rec.tracks.filter(t=>!t.key.startsWith("clip")).map(t=>
            <button disabled={!!t.error} key={t.key} title={t.error || t.path}
              className={track.key===t.key?"active":""} onClick={()=>setTrack(t)}>{t.title}</button>)}
          </div>}
        {rec.tracks.some(t=>t.key.startsWith("clip"))&&
          <label className={"stems"+(track.key.startsWith("clip")?" on":"")}>
            <Headphones size={14}/>
            <select aria-label="试听分轨" value={track.key.startsWith("clip")?track.key:""}
              onChange={e=>setTrack(rec.tracks.find(t=>t.key===e.target.value)||rec.tracks[0])}>
              <option value="">分轨</option>
              {rec.tracks.filter(t=>t.key.startsWith("clip")).map(t=>
                <option key={t.key} value={t.key} disabled={!!t.error}>{t.title}{t.error?" · 不可用":""}</option>)}
            </select>
          </label>}
      </div>
      <div className="row player-options">
        <button className={"grid-btn"+(grid?" active":"")} onClick={()=>setGrid(!grid)}
          title="切换每秒参考线"><ScanLine size={15}/>1s 网格</button>
        <div className="vline"/>
        <Icon icon={ZoomOut} disabled={zoom===1} label="缩小波形" onClick={()=>setZoom(Math.max(1,zoom/2))}/>
        <button className="zoom-val" title="全景" onClick={()=>setZoom(1)}>{zoom}×</button>
        <Icon icon={ZoomIn} disabled={zoom===16} label="放大波形" onClick={()=>setZoom(Math.min(16,zoom*2))}/>
      </div>
    </div>
    <div className={"scope "+(lanes.length>1?"twolane":"")}>
      {lanes.length>1&&<div className="track-labels">
        {lanes.map(([k,v])=><div key={k} style={{height:24*laneCount(v)}}>{k==="turn"?"1s":k==="before"?"旧":"新"}</div>)}
      </div>}
      <div className="scrollwave" ref={wrapper}>
        <div className="chart" style={{width:zoom*100+"%"}} ref={area}
          onClick={e=>{if(buffer)seek(point(e))}}
          onPointerMove={e=>{if(e.pointerType==="mouse")setHover(point(e))}}
          onPointerLeave={()=>setHover(null)}>
          <Ruler width={width} ms={ms} showGrid={grid}/>
          <div className="wave-zone">
            {buffer&&<Wave buf={buffer} ms={ms}/>}
            {region&&<div className="selected-area" style={{left:position(region.start),
              right:position(ms-region.end)}}/>}
            {auditPoint&&<div className="audit-line" style={{left:position(auditPoint.end_ms)}}/>}
            {auditPoint?.kind==="switch"&&auditPoint.gap_ms!==0&&
              <div className="audit-line next" style={{left:position(auditPoint.start_ms)}}/>}
            {!live&&<div className={"wave-status"+(error?" danger":"")}>
              {error?<><TriangleAlert size={14}/><span title={error}>{error}</span></>:
                <><LoaderCircle size={15} className="spin"/>正在读取波形</>}
            </div>}
          </div>
          {lanes.map(([k,v])=><Lane key={k} ms={ms} items={v} selected={picked?.kind===k?target?.id:null}
            kind={k} onChoose={onChoose} width={width}/>)}
          {hover!==null&&buffer&&<div className="cursor" style={{left:position(hover)}}>
            <span style={{transform:hover>ms*.9?"translateX(-99%)":hover<ms*.1?"none":"translateX(-50%)"}}>{time(hover,3)}</span>
          </div>}
          <div className="playhead" style={{left:position(pos)}}><i/></div>
        </div>
      </div>
    </div>
    <div className="transport">
      <div className="clock"><b>{time(pos,3)}</b><span>/</span>{time(ms,3)}</div>
      <div className="playback">
        <Icon icon={Repeat2} label="循环选区 (L)" active={loop} disabled={!live}
          onClick={()=>repeat(region?.start,region?.end)}/>
        <Icon icon={SkipBack} size={19} label="上一片段 (↑)" onClick={()=>skip(-1)}/>
        <button className="play" aria-label={playing?"暂停":"播放"} title="播放或暂停 (Space)" disabled={!live} onClick={toggle}>
          {playing?<Pause size={20} fill="currentColor"/>:<Play size={20} fill="currentColor" style={{marginLeft:2}}/>}
        </button>
        <Icon icon={SkipForward} label="下一片段 (↓)" size={19} onClick={()=>skip(1)}/>
        <Icon icon={CornerDownLeft} label="从当前位置连续听到结尾" disabled={!live}
          onClick={()=>{seek(pos);play(0,ms,pos)}}/>
      </div>
      <div className="vol">
        <Select className="speed" label="播放倍速" value={speed} onChange={v=>setSpeed(+v)}
          items={{"0.5":"0.5×","0.75":"0.75×",1:"1.0×","1.25":"1.25×","1.5":"1.5×",2:"2.0×"}}/>
        <Icon icon={volume?Volume2:VolumeX} label={volume?"静音":"恢复声音"} onClick={()=>setVolume(volume?0:1)}/>
        <input type="range" aria-label="音量" min="0" max="1" step="0.01" value={volume}
          onChange={e=>setVolume(+e.target.value)} style={{"--level":volume*100+"%"}}/>
      </div>
    </div>
    {children}
  </section>;
}

function laneCount(items){
  const ends=[];
  items.forEach(i=>{
    const n=ends.findIndex(t=>t<=i.start);
    ends[n<0?ends.length:n]=i.end;
  });
  return Math.max(1,ends.length);
}
