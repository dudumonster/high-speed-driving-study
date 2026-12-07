'use strict';

const PoseAvatar = (() => {
  const AXES = ['#ff7b83', '#87e7a4', '#86baff'];
  const light = [-.44, .68, .59];
  const radians = angle => angle * Math.PI / 180;
  const gaussian = (x, y, cx, cy, rx, ry) => Math.exp(-(((x-cx)/rx)**2 + ((y-cy)/ry)**2));

  function facePoint(theta, phi) {
    const y = 1.12*Math.sin(phi);
    const span = Math.cos(phi);
    const jaw = 1-.32*Math.min(1,Math.max(0,-y-.28));
    const x = .83*span*Math.sin(theta)*jaw;
    const front = Math.cos(theta);
    let z = .73*span*front-.13;
    const side = Math.abs(x);
    if (front > 0) {
      z += .27*gaussian(x,y,0,-.17,.135,.16) + .13*gaussian(x,y,0,.035,.115,.28);
      z += .065*gaussian(side,y,.43,-.23,.27,.24) + .055*gaussian(x,y,0,-.79,.33,.23);
      z += .048*gaussian(side,y,.31,.34,.21,.10) - .082*gaussian(side,y,.31,.18,.19,.10);
      z += .054*gaussian(x,y,0,-.48,.29,.15) + .028*gaussian(x,y,0,-.56,.20,.08);
    }
    const eyelid = front>.5 ? .28*gaussian(side,y,.30,.173,.14,.033) : 0;
    const lip = front>.6 ? .15*gaussian(x,y,0,-.525,.22,.022) : 0;
    return {x,y,z,tint:eyelid+lip};
  }

  function ellipsoid(theta, phi, center, size) {
    const radius = Math.cos(phi);
    return {
      x:center[0]+size[0]*radius*Math.sin(theta),
      y:center[1]+size[1]*Math.sin(phi),
      z:center[2]+size[2]*radius*Math.cos(theta),
      tint:0
    };
  }

  function makeSurface(vertices, faces, across, up, point, tone) {
    const start = vertices.length;
    for (let j=0;j<=up;j++) {
      const phi = (j/up-.5)*Math.PI;
      for (let i=0;i<across;i++) vertices.push({...point(i/across*2*Math.PI,phi),tone});
    }
    for (let j=0;j<up;j++) {
      for (let i=0;i<across;i++) {
        const row = start+j*across;
        const a = row+i, b = row+(i+1)%across;
        const corners = [a,b,b+across,a+across];
        const p = vertices[a], q = vertices[b], r = vertices[a+across];
        const u = {x:q.x-p.x,y:q.y-p.y,z:q.z-p.z}, v = {x:r.x-p.x,y:r.y-p.y,z:r.z-p.z};
        const cross = [u.y*v.z-u.z*v.y,u.z*v.x-u.x*v.z,u.x*v.y-u.y*v.x];
        const length = Math.hypot(...cross);
        if (length<1e-8) continue;
        const normal = {x:cross[0]/length,y:cross[1]/length,z:cross[2]/length};
        const tint = corners.reduce((sum,index)=>sum+vertices[index].tint,0)/4;
        faces.push({corners,normal,tint,tone});
      }
    }
  }

  const vertices = [], faces = [];
  makeSurface(vertices,faces,52,43,facePoint,1);
  makeSurface(vertices,faces,20,12,(t,p)=>ellipsoid(t,p,[0,-1.00,-.22],[.36,.49,.36]),.72);
  for (const side of [-1,1]) {
    makeSurface(vertices,faces,14,13,(t,p)=>ellipsoid(t,p,[side*.73,-.14,-.16],[.15,.29,.14]),.84);
  }

  function rotation(pitch, yaw, roll) {
    const x = radians(pitch), y = radians(yaw), z = radians(roll);
    const cx = Math.cos(x), sx = Math.sin(x), cy = Math.cos(y), sy = Math.sin(y), cz = Math.cos(z), sz = Math.sin(z);
    return p=>{
      const y1 = cx*p.y-sx*p.z, z1 = sx*p.y+cx*p.z;
      const x2 = cy*p.x+sy*z1;
      return {x:cz*x2-sz*y1,y:sz*x2+cz*y1,z:-sy*p.x+cy*z1};
    };
  }

  const axesView = rotation(22,-29,0);
  const directions = [{x:1,y:0,z:0},{x:0,y:1,z:0},{x:0,y:0,z:1}];
  const axisLetters = ['X','Y','Z'];

  function smoothHead() {
    const surface = document.createElement('canvas');
    surface.width = 320;
    surface.height = 220;
    const gl = surface.getContext('webgl',{antialias:true});
    if (!gl) return null;
    const program = gl.createProgram();
    const shaders = [
      [gl.VERTEX_SHADER,`
        attribute vec3 vertex, normal;
        attribute float tint, tone;
        uniform mat3 orientation;
        varying vec3 n;
        varying float shade;
        void main() {
          vec3 p = orientation * vertex;
          n = orientation * normal;
          shade = (1.0 - tint) * tone;
          float zoom = 62.0 / (1.0 - 0.15 * p.z);
          gl_Position = vec4((94.0 + zoom * p.x) / 160.0 - 1.0,
            (123.0 + zoom * p.y) / 110.0 - 1.0, -p.z * 0.4, 1.0);
        }`],
      [gl.FRAGMENT_SHADER,`
        precision mediump float;
        varying vec3 n;
        varying float shade;
        void main() {
          vec3 unit = normalize(n);
          float diffuse = max(0.0, dot(unit, vec3(-0.44, 0.68, 0.59)));
          float rim = pow(1.0 - max(0.0, unit.z), 2.0) * 0.16;
          float specular = pow(max(0.0, dot(unit, normalize(vec3(-0.28, 0.37, 1.0)))), 35.0) * 0.13;
          vec3 base = vec3(0.65, 0.83, 0.82);
          gl_FragColor = vec4(base * (0.33 + 0.64 * diffuse + rim) * shade + specular, 1.0);
        }`]
    ];
    for (const [type,source] of shaders) {
      const shader = gl.createShader(type);
      gl.shaderSource(shader,source);
      gl.compileShader(shader);
      if (!gl.getShaderParameter(shader,gl.COMPILE_STATUS)) return null;
      gl.attachShader(program,shader);
      gl.deleteShader(shader);
    }
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program,gl.LINK_STATUS)) return null;
    gl.useProgram(program);
    gl.enable(gl.DEPTH_TEST);

    const normals = vertices.map(()=>[0,0,0]);
    const indices = [];
    for (const {corners:[a,b,c,d],normal} of faces) {
      indices.push(a,b,c,a,c,d);
      for (const index of [a,b,c,d]) {
        normals[index][0] += normal.x;
        normals[index][1] += normal.y;
        normals[index][2] += normal.z;
      }
    }
    const data = vertices.flatMap(({x,y,z,tint,tone},i)=>{
      const length = Math.hypot(...normals[i]) || 1;
      return [x,y,z,...normals[i].map(v=>v/length),tint,tone];
    });
    gl.bindBuffer(gl.ARRAY_BUFFER,gl.createBuffer());
    gl.bufferData(gl.ARRAY_BUFFER,new Float32Array(data),gl.STATIC_DRAW);
    for (const [name,size,offset] of [['vertex',3,0],['normal',3,12],['tint',1,24],['tone',1,28]]) {
      const location = gl.getAttribLocation(program,name);
      gl.enableVertexAttribArray(location);
      gl.vertexAttribPointer(location,size,gl.FLOAT,false,32,offset);
    }
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,gl.createBuffer());
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER,new Uint16Array(indices),gl.STATIC_DRAW);
    const orientation = gl.getUniformLocation(program,'orientation');
    return (ctx,turn)=>{
      if (gl.isContextLost()) return false;
      const matrix = directions.flatMap(p=>{
        const {x,y,z} = turn(p);
        return [x,y,z];
      });
      gl.uniformMatrix3fv(orientation,false,matrix);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      gl.drawElements(gl.TRIANGLES,indices.length,gl.UNSIGNED_SHORT,0);
      ctx.drawImage(surface,0,0);
      return true;
    };
  }

  class Avatar {
    constructor(canvas,card) {
      this.ctx = canvas.getContext('2d');
      this.card = card;
      this.drawSmoothHead = smoothHead();
    }

    show(sample) {
      if (!sample && !this.pose && this.card.dataset.tracked==='false') return;
      const {ctx} = this;
      const previous = this.pose;
      this.pose = sample && ['pitch','yaw','roll'].map((axis,i)=>previous ? previous[i]+.67*(sample[axis]-previous[i]) : sample[axis]);
      this.card.dataset.tracked = !!sample;
      ctx.clearRect(0,0,320,220);
      const [pitch,yaw,roll] = this.pose ?? [0,0,0];
      // Match the mirrored preview and the DMS roll convention.
      const turn = rotation(pitch,yaw,-roll);
      ctx.save();
      if (!sample) ctx.globalAlpha = .36;
      this.drawHead(turn);
      if (sample) this.drawAxes(turn);
      ctx.restore();
    }

    drawHead(turn) {
      const {ctx} = this;
      ctx.save();
      ctx.translate(94,195);
      ctx.scale(1,.28);
      const shadow = ctx.createRadialGradient(0,0,10,0,0,66);
      shadow.addColorStop(0,'#061217cb');
      shadow.addColorStop(1,'#06121700');
      ctx.fillStyle = shadow;
      ctx.fillRect(-66,-66,132,132);
      ctx.restore();
      if (this.drawSmoothHead?.(ctx,turn)) return;

      const points = vertices.map(vertex=>{
        const p = turn(vertex);
        const scale = 62/(1-p.z*.15);
        return {x:94+p.x*scale,y:97-p.y*scale,z:p.z};
      });
      const visible = [];
      for (const {corners,normal,tint,tone} of faces) {
        const n = turn(normal);
        if (n.z<.02) continue;
        const depth = corners.reduce((sum,i)=>sum+points[i].z,0)/4;
        const diffuse = Math.max(0,n.x*light[0]+n.y*light[1]+n.z*light[2]);
        const rim = .12*(1-n.z)**2;
        const shade = (.31+.64*diffuse+rim)*tone*(1-tint);
        visible.push({corners,depth,shade});
      }
      visible.sort((a,b)=>a.depth-b.depth);
      ctx.lineWidth = .76;
      ctx.lineJoin = 'round';
      for (const {corners,shade} of visible) {
        const [first,...rest] = corners;
        ctx.fillStyle = ctx.strokeStyle = `rgb(${Math.round(182*shade)},${Math.round(218*shade)},${Math.round(214*shade)})`;
        ctx.beginPath();
        ctx.moveTo(points[first].x,points[first].y);
        for (const index of rest) ctx.lineTo(points[index].x,points[index].y);
        ctx.closePath();
        ctx.fill();
        ctx.stroke();
      }
    }

    drawAxes(turn) {
      const {ctx} = this;
      const x = 235, y = 121, length = 49;
      ctx.strokeStyle = '#b0d9d825';
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.arc(x,y,58,0,2*Math.PI);
      ctx.stroke();
      const arrows = directions.map((direction,i)=>({...axesView(turn(direction)),i})).sort((a,b)=>a.z-b.z);
      ctx.font = '600 18px system-ui,sans-serif';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.lineCap = 'round';
      for (const p of arrows) {
        const endX = x+p.x*length, endY = y-p.y*length;
        const a = Math.atan2(endY-y,endX-x);
        ctx.strokeStyle = ctx.fillStyle = AXES[p.i];
        ctx.lineWidth = 2.5;
        ctx.beginPath();
        ctx.moveTo(x,y);
        ctx.lineTo(endX,endY);
        ctx.stroke();
        ctx.beginPath();
        ctx.moveTo(endX+3*Math.cos(a),endY+3*Math.sin(a));
        ctx.lineTo(endX-7*Math.cos(a-.49),endY-7*Math.sin(a-.49));
        ctx.lineTo(endX-7*Math.cos(a+.49),endY-7*Math.sin(a+.49));
        ctx.closePath();
        ctx.fill();
        ctx.fillText(axisLetters[p.i],endX+15*Math.cos(a),endY+15*Math.sin(a));
      }
      ctx.fillStyle = '#edf8f4';
      ctx.beginPath();
      ctx.arc(x,y,3,0,2*Math.PI);
      ctx.fill();
    }
  }

  return Avatar;
})();
