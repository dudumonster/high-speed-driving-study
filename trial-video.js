'use strict';

window.TrialVideo = class TrialVideo {
  static mimeType = ['video/webm;codecs=vp8,opus','video/webm'].find(type=>window.MediaRecorder?.isTypeSupported(type));
  static supported = !!(TrialVideo.mimeType && navigator.mediaDevices?.getDisplayMedia &&
    navigator.mediaDevices.setCaptureHandleConfig && MediaStreamTrack.prototype.getCaptureHandle);

  static async chooseTab() {
    const devices = navigator.mediaDevices;
    const handle = crypto.randomUUID();
    devices.setCaptureHandleConfig({handle,permittedOrigins:[location.origin]});
    const capture = await devices.getDisplayMedia({
      video:{displaySurface:'browser',width:{max:1920},height:{max:1080},frameRate:{max:30}},
      audio:false,preferCurrentTab:true,selfBrowserSurface:'include',
      surfaceSwitching:'exclude',monitorTypeSurfaces:'exclude'
    });
    const [track] = capture.getVideoTracks();
    if (track?.readyState!=='live' || track.getSettings().displaySurface!=='browser' ||
        track.getCaptureHandle()?.handle!==handle) {
      capture.getTracks().forEach(item=>item.stop());
      throw new DOMException('Select this experiment tab','WrongTabError');
    }
    return track;
  }

  constructor(id, screenTrack, audioBus, onFailure) {
    this.url = `/api/video/${id}`;
    this.offset = 0;
    this.pending = Promise.resolve();
    this.stream = new MediaStream([screenTrack]);
    this.audioBus = audioBus;
    try {
      const audioOutput = audioBus.context.createMediaStreamDestination();
      this.stream.addTrack(audioOutput.stream.getAudioTracks()[0]);
      this.audioOutput = audioBus.connect(audioOutput);
      this.recorder = new MediaRecorder(this.stream,{
        mimeType:TrialVideo.mimeType,videoBitsPerSecond:2500000,audioBitsPerSecond:64000
      });
    } catch (error) {
      this.release();
      throw error;
    }
    this.stopped = new Promise(resolve=>this.recorder.addEventListener('stop',resolve,{once:true}));
    const fail = () => {
      this.failed = true;
      onFailure();
    };
    this.recorder.addEventListener('error',fail);
    this.recorder.addEventListener('dataavailable',event=>{
      if (!event.data.size || this.failed) return;
      this.pending = this.pending.then(async ()=>{
        if (this.failed) return;
        const segmentSize = 4 * 1024 * 1024;
        for (let i=0;i<event.data.size;i+=segmentSize) {
          const body = event.data.slice(i,i+segmentSize);
          const {offset} = await this.post(body,{'Content-Type':'video/webm','X-Video-Offset':String(this.offset)});
          if (offset!==this.offset+body.size) throw new Error('Invalid video offset');
          this.offset = offset;
        }
      }).catch(fail);
    });
  }

  async post(body,headers) {
    for (let attempt=0;attempt<2;attempt++) {
      try {
        const response = await fetch(this.url,{method:'POST',headers,body,signal:AbortSignal.timeout(12000)});
        if (!response.ok) throw new Error(`Local recording service: ${response.status}`);
        return await response.json();
      } catch (error) {
        if (attempt===1) throw error;
      }
    }
  }

  start() {
    try {
      this.recorder.start(5000);
    } catch (error) {
      this.release();
      throw error;
    }
  }

  release() {
    if (this.audioOutput) {
      this.audioBus.disconnect(this.audioOutput);
      this.audioOutput = null;
    }
    this.stream.getTracks().forEach(track=>track.stop());
  }

  stop() {
    if (this.recorder.state!=='inactive') this.recorder.stop();
  }

  async finish(metadata) {
    try {
      this.stop();
      await this.stopped;
    } finally {
      this.release();
    }
    await this.pending;
    if (this.failed || !this.offset) throw new Error('Incomplete video');
    return (await this.post(JSON.stringify(metadata),{'Content-Type':'application/json'})).filename;
  }
};
