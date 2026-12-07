'use strict';

const Braking = (() => {
  const SPEED = 100/3.6;
  const LEAD_DECEL = 6.5;
  const LEAD_GAP = 52;
  const OBSTACLE_GAP = SPEED*4;
  const VALID_DECEL = value => Number.isFinite(value) && value>=1 && value<=12;

  class Motion {
    constructor(scenario, deceleration, onset) {
      this.deceleration = deceleration;
      this.onset = this.time = onset;
      this.speed = SPEED;
      this.leadSpeed = scenario==='brake' ? SPEED : 0;
      this.initialGap = this.gap = this.minGap = scenario==='brake' ? LEAD_GAP : OBSTACLE_GAP;
      this.distance = this.brakingDistance = this.heldSeconds = 0;
      this.braking = false;
      this.firstBrake = null;
      this.result = null;
    }

    advance(time) {
      // Relative acceleration is constant until either vehicle stops.
      while (!this.result && time-this.time>1e-6) {
        const egoDecel = this.braking ? this.deceleration : 0;
        const leadDecel = this.leadSpeed>0 ? LEAD_DECEL : 0;
        const stopTime = egoDecel ? this.speed/egoDecel : Infinity;
        const leadStopTime = leadDecel ? this.leadSpeed/leadDecel : Infinity;
        let seconds = Math.min((time-this.time)/1000,stopTime,leadStopTime);
        const gapRate = this.leadSpeed-this.speed;
        const gapAccel = egoDecel-leadDecel;
        const gapAt = dt => this.gap+gapRate*dt+.5*gapAccel*dt**2;
        const closest = gapAccel>0 ? Math.max(0,Math.min(seconds,-gapRate/gapAccel)) :
          gapAt(seconds)<this.gap ? seconds : 0;
        this.minGap = Math.min(this.minGap,Math.max(0,gapAt(closest)));
        const collision = gapAt(closest)<=1e-9;
        if (collision) {
          let left = 0, right = closest;
          while (right-left>1e-7) {
            const middle = (left+right)/2;
            if (gapAt(middle)>0) left = middle;
            else right = middle;
          }
          seconds = right;
        }
        const movement = this.speed*seconds-.5*egoDecel*seconds**2;
        this.gap = collision ? 0 : gapAt(seconds);
        this.distance += movement;
        this.speed = seconds===stopTime ? 0 : this.speed-egoDecel*seconds;
        this.leadSpeed = seconds===leadStopTime ? 0 : this.leadSpeed-leadDecel*seconds;
        this.time += seconds*1000;
        if (this.braking) {
          this.brakingDistance += movement;
          this.heldSeconds += seconds;
        }
        if (collision) this.result = 'collision';
        else if (this.speed===0) this.result = 'taken';
      }
    }

    setBrake(pressed, time) {
      this.advance(time);
      if (this.result) return;
      this.braking = pressed;
      if (pressed && !this.firstBrake) {
        this.firstBrake = {time:this.time,distance:this.distance,speed:this.speed,gap:this.gap};
      }
    }
  }

  return {Motion, SPEED, LEAD_GAP, LEAD_DECEL, VALID_DECEL};
})();
