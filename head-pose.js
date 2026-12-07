/* The experiment and camera use the same browser performance timeline. */
'use strict';
const Pose = (() => {
  const STEP_MS = 65, BASE_MS = 1200, GAP_MS = 250, HOLD_MS = 125;
  const RULE = 'median3-relative-v1';
  const median = values => {
    const sorted = values.slice().sort((a,b)=>a-b);
    const mid = Math.floor(sorted.length/2);
    return sorted.length % 2 ? sorted[mid] : (sorted[mid-1]+sorted[mid])/2;
  };
  const round = n => Math.round(n*100)/100;
  const delta = (a,b) => a==null || b==null ? null : round(a-b);

  function thresholds({forward,down}) {
    const span = Math.abs(down-forward);
    const sign = Math.sign(down-forward);
    const lowDepth = .55*span;
    return {sign,lowDepth,lowPitch:forward+sign*lowDepth,frontTolerance:.30*span,raiseDelta:Math.max(5,.20*span)};
  }

  function positionLabel(pitch, calibration) {
    if (!calibration) return '正在跟踪头部';
    const {sign,lowDepth,frontTolerance} = thresholds(calibration);
    const depth = (pitch-calibration.forward)*sign;
    return Math.abs(depth)<=frontTolerance ? '接近看路姿态' :
      depth>=lowDepth ? '处于低头姿态' : '姿态过渡中';
  }

  function segment(frames, cue, audio, takeover, end, calibration) {
    const {forward, down} = calibration;
    const {sign,lowDepth,lowPitch,frontTolerance,raiseDelta} = thresholds(calibration);
    const depth = pitch => (pitch-forward)*sign;
    const valid = frames.filter(f=>f.quality==='ok');
    const result = {
      pose_rule:RULE, pose_calibration_forward_deg:forward, pose_calibration_game_deg:down,
      pose_down_threshold_deg:round(lowPitch), pose_forward_tolerance_deg:round(frontTolerance),
      pose_raise_delta_deg:round(raiseDelta),
      pose_samples:frames.length, pose_valid_samples:valid.length, pose_status:'no_cue',
      pose_event_baseline_deg:null, raise_from_start_ms:null, forward_from_start_ms:null,
      cue_to_raise_ms:null, audio_to_raise_ms:null, raise_to_takeover_ms:null,
      cue_to_forward_ms:null, forward_to_takeover_ms:null,
    };
    if (cue==null) return result;
    const baseline = frames.filter(f=>f.ms>=cue-BASE_MS && f.ms<cue);
    const baseValid = baseline.filter(f=>f.quality==='ok');
    if (baseValid.length<6 || baseValid.length/baseline.length<.7 || cue-baseValid.at(-1).ms>GAP_MS) {
      result.pose_status = 'insufficient_baseline';
      return result;
    }
    const baselinePitch = median(baseValid.map(f=>f.pitch));
    result.pose_event_baseline_deg = round(baselinePitch);
    if (depth(baselinePitch)<lowDepth) {
      result.pose_status = 'not_head_down';
      return result;
    }

    const filtered = [];
    let pitchWindow = [], previous = -Infinity;
    for (const f of frames) {
      if (f.ms<cue-BASE_MS) continue;
      if (f.quality!=='ok' || f.ms-previous>GAP_MS) pitchWindow = [];
      if (f.quality==='ok') {
        pitchWindow.push(depth(f.pitch));
        if (pitchWindow.length>3) pitchWindow.shift();
      }
      filtered.push({ms:f.ms, depth:pitchWindow.length===3?median(pitchWindow):null});
      previous = f.ms;
    }
    function firstSustained(test) {
      let candidate = null, last = cue;
      for (const sample of filtered) {
        if (sample.ms<cue) continue;
        if (sample.ms-last>GAP_MS) candidate = null;
        last = sample.ms;
        if (sample.depth==null || !test(sample.depth)) candidate = null;
        else {
          candidate ??= sample.ms;
          if (sample.ms-candidate>=HOLD_MS) return candidate;
        }
      }
      return null;
    }
    const towardForward = v=>v<=depth(baselinePitch)-raiseDelta;
    const justBeforeCue = filtered.findLast(f=>f.ms<cue);
    if (justBeforeCue?.depth!=null && towardForward(justBeforeCue.depth)) {
      result.pose_status = 'raised_before_cue';
      return result;
    }
    const raise = firstSustained(towardForward);
    const front = firstSustained(v=>Math.abs(v)<=frontTolerance);
    const lastLow = filtered.findLast(f=>f.ms<(raise??cue) && f.depth!=null && !towardForward(f.depth));
    const onsetObserved = raise!=null && lastLow && raise-lastLow.ms<=GAP_MS &&
      !filtered.some(f=>f.ms>lastLow.ms && f.ms<raise && f.depth==null);
    const tracked = valid.filter(f=>f.ms>=cue);
    const gap = !tracked.length || tracked[0].ms-cue>GAP_MS || end-tracked.at(-1).ms>GAP_MS ||
      tracked.some((f,i)=>i>0 && f.ms-tracked[i-1].ms>GAP_MS) || frames.some(f=>f.ms>=cue && f.quality!=='ok');
    result.pose_status = onsetObserved ? 'raised' : raise!=null || gap ? 'tracking_gap' : 'no_raise_detected';
    if (onsetObserved) {
      result.raise_from_start_ms = round(raise);
      result.cue_to_raise_ms = delta(raise,cue);
      result.audio_to_raise_ms = delta(raise,audio);
      result.raise_to_takeover_ms = delta(takeover,raise);
    }
    if (front!=null) {
      result.forward_from_start_ms = round(front);
      result.cue_to_forward_ms = delta(front,cue);
      result.forward_to_takeover_ms = delta(takeover,front);
    }
    return result;
  }

  class Monitor {
    constructor({video, cameraStatus, panel, live, calibrationStatus, view, preview, avatar, position, meter, forwardButton, downButton, participant, currentTrial, onCalibrationChange}) {
      Object.assign(this,{video,cameraStatus,panel,live,calibrationStatus,view,preview,avatar,position,meter,forwardButton,downButton,participant,currentTrial,onCalibrationChange});
      this.canvas = document.createElement('canvas');
      this.context = this.canvas.getContext('2d');
      this.previewContext = preview.getContext('2d');
      this.readouts = panel.querySelectorAll('[data-angle]');
      this.forward = this.down = this.forwardReference = this.downReference = null;
      this.lastSample = this.lastCallback = -Infinity;
      this.streaming = false;
      this.online = false;
      forwardButton.addEventListener('click',()=>this.calibrate('forward'));
      downButton.addEventListener('click',()=>this.calibrate('down'));
      participant.addEventListener('input',()=>this.invalidate());
    }
    async connect() {
      if (location.origin==='null' || location.hostname!=='127.0.0.1') return;
      try {
        const r = await fetch('/api/pose/health',{signal:AbortSignal.timeout(1500)});
        const {method,recording} = await r.json();
        if (!r.ok || method!=='dms-dlib68-pnp-v1') return;
        this.method = method;
        this.recording = recording === true;
        this.online = true;
        if (this.video.srcObject) this.start();
        else {
          this.cameraStatus.textContent = '本地头姿检测已就绪。开启相机后先做两次姿态校准。';
          this.onCalibrationChange();
        }
      } catch { /* The standalone browser page still works without the local server. */ }
    }
    start() {
      if (!this.online || this.streaming) return;
      this.streaming = true;
      this.cameraStatus.textContent = '摄像头画面和头姿在本机处理。';
      this.video.classList.add('pose-source');
      this.view.hidden = false;
      this.panel.hidden = false;
      this.invalidate();
      this.lastSample = this.lastCallback = -Infinity;
      this.lastFrame = null;
      this.latestSample = null;
      const watch = (now,meta) => {
        if (!this.streaming) return;
        this.videoCallback = this.video.requestVideoFrameCallback(watch);
        this.lastCallback = now;
        this.sample(now,meta);
      };
      if (this.video.requestVideoFrameCallback) this.videoCallback = this.video.requestVideoFrameCallback(watch);
      this.fallback = setInterval(()=>{
        const now = performance.now();
        if (now-this.lastCallback>GAP_MS) this.sample(now,null);
      },STEP_MS);
    }
    stop() {
      this.streaming = false;
      this.latestSample = null;
      if (this.videoCallback!=null) this.video.cancelVideoFrameCallback(this.videoCallback);
      clearInterval(this.fallback);
      this.video.classList.remove('pose-source');
      this.view.hidden = true;
      this.previewContext.clearRect(0,0,this.preview.width,this.preview.height);
      this.panel.hidden = true;
      this.invalidate();
    }
    invalidate() {
      this.calibrating = null;
      this.forward = this.down = this.forwardReference = this.downReference = null;
      this.updateReadouts({quality:'waiting'});
      this.calibrationStatus.textContent = '先保持自然看路，再保持实际玩手机的姿势，各采集约 2 秒。';
      this.updateButtons();
    }
    calibration() {
      if (!this.streaming || this.calibrating || this.forward==null || this.down==null) return null;
      return {forward:this.forward,down:this.down,forwardReference:this.forwardReference,downReference:this.downReference};
    }
    updateButtons() {
      this.forwardButton.disabled = !!this.calibrating;
      this.downButton.disabled = !!this.calibrating || this.forward==null;
      this.onCalibrationChange();
    }
    calibrate(pose) {
      if (!this.streaming || this.calibrating || this.currentTrial()) return;
      const pid = this.participant.value.trim();
      if (!pid) {
        this.calibrationStatus.textContent = '请先输入参与者编号。';
        this.participant.focus();
        return;
      }
      if (pose==='forward') this.forward = this.forwardReference = null;
      this.down = this.downReference = null;
      const calibration = {start:performance.now(),samples:[]};
      this.calibrating = calibration;
      this.position.hidden = true;
      this.updateButtons();
      this.calibrationStatus.textContent = pose==='forward' ? '正在采集，请保持自然看路…' : '正在采集，请保持实际玩手机的姿势…';
      setTimeout(()=>{
        if (this.calibrating!==calibration) return;
        this.calibrating = null;
        if (!this.streaming || pid!==this.participant.value.trim()) {
          this.invalidate();
          return;
        }
        const valid = calibration.samples.filter(f=>f.quality==='ok');
        let message;
        if (valid.length<8 || valid.length/calibration.samples.length<.75) {
          message = '稳定人脸帧不足。请调整摄像头角度、遮挡或光线后重试。';
        } else {
          const pitch = round(median(valid.map(f=>f.pitch)));
          const spread = median(valid.map(f=>Math.abs(f.pitch-pitch)));
          const reference = {
            pitch, yaw:round(median(valid.map(f=>f.yaw))), roll:round(median(valid.map(f=>f.roll))),
            samples:calibration.samples.length, valid:valid.length
          };
          if (spread>4) message = '校准时头部变化较大，请保持姿势并重试。';
          else if (pose==='forward') {
            this.forward = pitch;
            this.forwardReference = reference;
            message = '看路姿态已记录。请切换到实际玩手机的姿势，再点「校准低头」。';
          } else if (Math.abs(pitch-this.forward)<10) {
            message = '看路与低头的角度差小于 10°。请按实际姿势重新校准。';
          } else {
            this.down = pitch;
            this.downReference = reference;
            const {sign,lowPitch,frontTolerance,raiseDelta} = thresholds(this.calibration());
            message = `看路 ${this.forward.toFixed(1)}°，低头 ${this.down.toFixed(1)}°。低头阈值 ${sign>0?'≥':'≤'} ${lowPitch.toFixed(1)}°，看路范围 ±${frontTolerance.toFixed(1)}°。抬头须较提示前基线向看路方向变化至少 ${raiseDelta.toFixed(1)}°。`;
          }
        }
        this.calibrationStatus.textContent = message;
        this.updateButtons();
      },2000);
    }
    sample(now,meta) {
      if (!this.streaming || this.pending || now-this.lastSample<STEP_MS || this.video.readyState<2) return;
      const frame = meta ? `composed:${meta.presentedFrames}` : `read:${this.video.currentTime}`;
      if (this.lastFrame===frame) return;
      this.lastFrame = frame;
      this.lastSample = now;
      const width = Math.min(this.video.videoWidth,640);
      const height = Math.round(width*this.video.videoHeight/this.video.videoWidth);
      if (!width || !height) return;
      if (this.canvas.width!==width || this.canvas.height!==height) {
        this.canvas.width = width;
        this.canvas.height = height;
      }
      const captured = meta?.captureTime;
      const hasCaptureTime = Number.isFinite(captured) && captured>0 && captured<=now && now-captured<1000;
      const stamp = hasCaptureTime ? captured : now;
      const clock = hasCaptureTime ? 'camera_capture' : meta ? 'video_callback' : 'video_read';
      const trial = this.currentTrial();
      const trace = trial?.start!=null && stamp>=trial.start && !trial.finished ? trial.pose : null;
      const calibration = this.calibrating;
      const stream = this.video.srcObject;
      this.context.drawImage(this.video,0,0,width,height);
      const work = this.infer();
      const settled = work.then(data=>{
        const quality = data.quality==='ok' && [data.pitch_deg,data.yaw_deg,data.roll_deg].some(x=>!Number.isFinite(x)) ? 'invalid_pose' : data.quality;
        const sample = {quality, pitch:quality==='ok'?round(data.pitch_deg):null, yaw:quality==='ok'?round(data.yaw_deg):null,
          roll:quality==='ok'?round(data.roll_deg):null, clock, inference_ms:round(performance.now()-now)};
        if (trace && (trace.end==null || stamp<=trace.end)) trace.frames.push({...sample,ms:round(stamp-trial.start)});
        if (calibration && this.calibrating===calibration && stamp>=calibration.start) calibration.samples.push(sample);
        if (this.streaming && this.video.srcObject===stream) {
          this.latestSample = {...sample,stamp};
          if (this.currentTrial()) this.avatar?.show(quality==='ok' ? sample : null);
          else {
            this.drawPreview();
            this.updateReadouts(sample);
          }
        }
      }).finally(()=>{this.pending = null;});
      this.pending = {trace,promise:settled};
    }
    drawPreview() {
      const {width,height} = this.canvas;
      const ctx = this.previewContext;
      if (this.preview.width!==width || this.preview.height!==height) {
        this.preview.width = width;
        this.preview.height = height;
      }
      ctx.save();
      ctx.translate(width,0);
      ctx.scale(-1,1);
      ctx.drawImage(this.canvas,0,0);
      ctx.restore();
    }
    updateReadouts(sample) {
      const tracked = sample.quality==='ok';
      this.avatar?.show(tracked ? sample : null);
      for (const readout of this.readouts) {
        readout.textContent = tracked ? `${sample[readout.dataset.angle].toFixed(1)}°` : '—';
      }
      const calibration = tracked ? this.calibration() : null;
      this.position.hidden = !calibration;
      if (calibration) {
        const {forward,down} = calibration;
        const position = Math.max(0,Math.min(1,(sample.pitch-forward)/(down-forward)));
        this.meter.value = position;
        this.live.textContent = positionLabel(sample.pitch,calibration);
      } else {
        this.live.textContent = {
          ok:'正在跟踪头部 · 校准后显示相对姿态',waiting:'等待人脸',no_face:'未检出人脸',
          multiple_faces:'画面中有多张人脸',invalid_pose:'当前姿态不可用',error:'本地检测连接中断'
        }[sample.quality] ?? '帧不可用';
      }
    }
    async infer() {
      try {
        const jpg = await new Promise(resolve=>this.canvas.toBlob(resolve,'image/jpeg',.82));
        if (!jpg) return {quality:'error'};
        const response = await fetch('/api/pose/frame',{method:'POST',body:jpg,signal:AbortSignal.timeout(1600)});
        return response.ok ? await response.json() : {quality:'error'};
      } catch { return {quality:'error'}; }
    }
    async finish(trial,end) {
      const trace = trial.pose;
      trace.end = end;
      const last = this.pending;
      if (last?.trace===trace) await last.promise;
      const frames = trace.frames.filter(f=>f.ms<=end-trial.start+.01).sort((a,b)=>a.ms-b.ms);
      const cue = trial.hazard==null?null:trial.hazard-trial.start;
      const audio = trial.audioOnset==null?null:trial.audioOnset-trial.start;
      const firstBrake = trial.motion?.firstBrake;
      const takeover = firstBrake ? firstBrake.time-trial.start : null;
      const analysis = segment(frames,cue,audio,takeover,end-trial.start,trace.calibration);
      trace.frames.length = 0;
      return {analysis:{...analysis,pose_method:this.method},frames};
    }
  }

  const unsaved = new Map();
  function openDB() {
    return new Promise((resolve,reject)=>{
      const request = indexedDB.open('l3-highway-pose-v1',2);
      request.onupgradeneeded = ()=>{
        const db = request.result;
        if (!db.objectStoreNames.contains('trials')) db.createObjectStore('trials',{keyPath:'id'});
        db.createObjectStore('summaries',{keyPath:'trial_id'});
      };
      request.onsuccess = ()=>{
        const db = request.result;
        db.onversionchange = ()=>db.close();
        resolve(db);
      };
      request.onerror = ()=>reject(request.error);
      request.onblocked = ()=>reject(new Error('Trial storage is blocked by another open tab'));
    });
  }
  async function readStore(name,id) {
    const db = await openDB();
    try {
      return await new Promise((resolve,reject)=>{
        const store = db.transaction(name).objectStore(name);
        const request = id==null ? store.getAll() : store.get(id);
        request.onsuccess = ()=>resolve(request.result);
        request.onerror = ()=>reject(request.error);
      });
    } finally { db.close(); }
  }
  async function saveTrial(record,frames) {
    const batch = {id:record.trial_id,participant:record.participant,cue:record.immersion_ms,frames};
    try {
      const db = await openDB();
      try {
        await new Promise((resolve,reject)=>{
          const transaction = db.transaction(['summaries','trials'],'readwrite');
          transaction.oncomplete = resolve;
          transaction.onabort = ()=>reject(transaction.error);
          transaction.objectStore('summaries').put({...record,pose_storage:'indexeddb'});
          if (frames.length) transaction.objectStore('trials').put(batch);
        });
      } finally { db.close(); }
      return 'indexeddb';
    } catch {
      if (frames.length) unsaved.set(batch.id,batch);
      return 'memory_only';
    }
  }
  async function deleteTrial(id,temporary) {
    if (!temporary) {
      const db = await openDB();
      try {
        await new Promise((resolve,reject)=>{
          const transaction = db.transaction(['summaries','trials'],'readwrite');
          transaction.oncomplete = resolve;
          transaction.onabort = ()=>reject(transaction.error);
          transaction.objectStore('summaries').delete(id);
          transaction.objectStore('trials').delete(id);
        });
      } finally { db.close(); }
    }
    unsaved.delete(id);
  }
  async function readFrames() {
    const batches = await readStore('trials').catch(error=>{
      if (!unsaved.size) throw error;
      return [];
    });
    return [...batches,...unsaved.values()];
  }
  const readTrialFrames = async id => (unsaved.get(id) ?? await readStore('trials',id))?.frames;
  return {Monitor, segment, positionLabel, saveTrial, deleteTrial, readRecords:()=>readStore('summaries'), readFrames, readTrialFrames};
})();
