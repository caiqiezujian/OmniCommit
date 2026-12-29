import {useEffect, useRef, useState} from "react";
import {clamp, request} from "./lib";

// AudioBufferSourceNode schedules the end in the audio clock. The animation frame
// only paints the playhead; it never decides where to cut off a short phrase.
export function useAudio(path, track, ms, speed, volume) {
  const [playing,setPlaying]=useState(false);
  const [pos,setPos]=useState(0);
  const [buffer,setBuffer]=useState(null);
  const [error,setError]=useState("");
  const [loop,setLoop]=useState(false);
  const state=useRef({at:0,start:0,end:ms,rate:speed,level:volume,repeat:false});
  const a=state.current;

  function now(){
    if(!a.node) return a.at;
    let value = a.anchor + (a.ctx.currentTime-a.startTime)*1000*a.rate;
    if(a.repeat && value>=a.end) value=a.start+(value-a.start)%(a.end-a.start);
    return clamp(value,a.start,a.end);
  }
  function paint(timestamp=0){
    if(!a.node)return;
    if(!timestamp||timestamp-a.painted>=30){
      a.painted=timestamp;
      setPos(now());
    }
    a.frame=requestAnimationFrame(paint);
  }
  function stop(at=now()){
    cancelAnimationFrame(a.frame);
    if(a.node){
      a.node.onended=null;
      a.node.stop();
      a.node.disconnect();
      a.node=null;
    }
    a.at=at;
    setPos(at);
    setPlaying(false);
  }
  function play(start=0,end=ms,at=start,gesture=true){
    if(!a.buffer||!a.ctx)return;
    if(gesture && a.ctx.state==="suspended") a.ctx.resume().catch(e=>setError(e.message));
    start=clamp(start,0,ms);
    end=clamp(end,0,ms);
    if(start>=end){stop(start);return}
    if(at>=end||at<start)at=start;
    stop(at);
    a.start=start; a.end=end; a.anchor=at;
    const node=a.ctx.createBufferSource();
    node.buffer=a.buffer;
    node.playbackRate.value=a.rate;
    node.connect(a.gain);
    node.loop=a.repeat;
    node.loopStart=start/1000;
    node.loopEnd=end/1000;
    a.node=node;
    node.onended=()=>{
      if(a.node!==node)return;
      a.node=null; node.disconnect();
      cancelAnimationFrame(a.frame);
      a.at=end;
      setPlaying(false); setPos(end);
    };
    a.startTime=a.ctx.currentTime;
    if(a.repeat) node.start(0,at/1000);
    else node.start(0,at/1000,(end-at)/1000);
    setPlaying(true);
    paint();
  }
  function toggle(){
    if(a.node)stop();
    else if(a.at>=ms-1) play();
    else if(a.at>=a.end-0.5)play(0,ms,a.at);
    else play(a.start,a.end,a.at);
  }
  function seek(to){
    const value=clamp(to,0,ms);
    if(a.node&&value<ms)play(0,ms,value);
    else {stop(value);a.start=0;a.end=ms}
  }
  function select(start,end){
    // Reserve a bounded selection for Space without starting audio on navigation.
    a.resume=false;
    a.start=clamp(start,0,ms); a.end=clamp(end,a.start,ms);
    stop(a.start);
  }
  function repeat(start,end,keepSelection=false){
    const at=now(), active=!!a.node;
    a.repeat=!a.repeat;
    setLoop(a.repeat);
    if(a.repeat && end>start) {
      a.start=clamp(start,0,ms);a.end=clamp(end,0,ms);
      if(active)play(a.start,a.end,at);
      else stop(a.start);
    }else if(!a.repeat&&keepSelection){
      if(active)play(a.start,a.end,at);
    }else if(!a.repeat){
      if(active)play(0,ms,at);
      else {a.start=0;a.end=ms}
    }
  }

  useEffect(()=>{
    const ctx=new AudioContext();
    const gain=ctx.createGain();
    gain.gain.value=a.level;
    gain.connect(ctx.destination);
    Object.assign(a,{ctx,gain});
    return ()=>{
      cancelAnimationFrame(a.frame);
      if(a.node){a.node.onended=null;a.node.stop();a.node.disconnect();a.node=null}
      gain.disconnect();
      ctx.close();
    };
  },[]);
  useEffect(()=>{
    const abort=new AbortController();
    a.resume=!!a.node||a.resume;
    stop();
    setBuffer(null);a.buffer=null;
    setError("");
    if(track.error){setError(track.error);a.resume=false;return}
    request(path+"/audio/"+track.key,{signal:abort.signal},true)
      .then(res=>res.arrayBuffer()).then(raw=>a.ctx.decodeAudioData(raw))
      .then(buf=>{
        if(abort.signal.aborted)return;
        a.buffer=buf; setBuffer(buf);
        if(a.resume)play(a.start,a.end,a.at,false);
        a.resume=false;
      }).catch(e=>{if(!abort.signal.aborted){setError(e.message);a.resume=false}});
    return ()=>abort.abort();
  },[path,track.key]);
  useEffect(()=>{
    const at=now();
    a.rate=speed;
    if(a.node)play(a.start,a.end,at);
  },[speed]);
  useEffect(()=>{
    a.level=volume;
    a.gain.gain.value=volume;
  },[volume]);
  return {playing,pos,buffer,error,loop,play,stop,toggle,seek,select,repeat};
}
