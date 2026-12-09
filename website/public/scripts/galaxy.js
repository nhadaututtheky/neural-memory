/* Spiral galaxy backdrop for the Pro page.
   Decorative motion (linear rotation, pointer parallax). The page script
   only loads this after first paint, and never on reduced motion, narrow
   viewports, or Save-Data. A still image is the fallback silhouette. */
(function () {
  "use strict";

  var canvas = document.getElementById("sky");
  if (!canvas) return;
  var gl = canvas.getContext("webgl", {
    alpha: false,
    antialias: false,
    depth: false,
    stencil: false,
    powerPreference: "high-performance",
  });
  if (!gl) return;

  var vert = [
    "attribute vec2 a;",
    "void main(){gl_Position=vec4(a,0.0,1.0);}",
  ].join("");

  var frag = [
    "precision mediump float;",
    "uniform vec2 uRes;",
    "uniform float uTime;",
    "uniform vec2 uPtr;",
    "uniform float uScroll;",
    "uniform float uHot;",
    "uniform vec2 uFocus;",
    "float hash(vec2 p){return fract(sin(dot(p,vec2(127.1,311.7)))*43758.5453);}",
    "float noise(vec2 p){",
    "  vec2 i=floor(p); vec2 f=fract(p);",
    "  float a=hash(i), b=hash(i+vec2(1.0,0.0)), c=hash(i+vec2(0.0,1.0)), d=hash(i+vec2(1.0,1.0));",
    "  vec2 u=f*f*(3.0-2.0*f);",
    "  return mix(mix(a,b,u.x),mix(c,d,u.x),u.y);",
    "}",
    "float fbm(vec2 p){float v=0.0,a=0.5; for(int i=0;i<5;i++){v+=a*noise(p); p=p*2.03+vec2(1.7,9.2); a*=0.5;} return v;}",
    "float stars(vec2 uv, float scale, float seed){",
    "  vec2 g=uv*scale; vec2 id=floor(g); vec2 f=fract(g)-0.5;",
    "  float h=hash(id+seed);",
    "  float d=length(f);",
    "  float r=0.008+h*0.018;",
    "  float s=smoothstep(r,0.0,d);",
    "  s*=step(0.86,h);",
    "  s*=0.45+0.55*h;",
    "  return s;",
    "}",
    "void main(){",
    "  vec2 uv=(gl_FragCoord.xy-0.5*uRes)/uRes.y;",
    "  uv.x+=0.36;",
    "  vec2 par=uPtr*0.055+vec2(0.0,uScroll*0.12);",
    "  float rot=uTime*0.045;",
    "  float cs=cos(rot), sn=sin(rot);",
    "  vec2 p=mat2(cs,-sn,sn,cs)*(uv*1.05+par*0.35-uFocus);",
    "  float r=length(p);",
    "  float ang=atan(p.y,p.x);",
    "  float armA=0.0; float armB=0.0;",
    "  for(int i=0;i<2;i++){",
    "    float off=float(i)*3.14159;",
    "    float spiral=ang-off-2.6*log(r+0.16);",
    "    float da=abs(mod(spiral+3.14159,6.28318)-3.14159);",
    "    float w=exp(-da*da*(3.2/(0.08+r)));",
    "    if(i==0) armA=w; else armB=w;",
    "  }",
    "  float disk=exp(-pow(r*1.15,1.6));",
    "  float bulge=exp(-r*r*4.8);",
    "  float core=exp(-r*r*28.0);",
    "  float n1=fbm(p*2.1+vec2(uTime*0.012,0.4));",
    "  float n2=fbm(p*2.8-vec2(0.6,uTime*0.01));",
    "  vec3 ink=vec3(0.04,0.045,0.07);",
    "  vec3 copper=vec3(0.90,0.55,0.28);",
    "  vec3 cyan=vec3(0.35,0.82,0.74);",
    "  vec3 paper=vec3(0.95,0.93,0.88);",
    "  vec3 col=ink;",
    "  col+=copper*n1*disk*0.28;",
    "  col+=cyan*n2*disk*0.22;",
    "  col+=copper*armA*disk*1.35;",
    "  col+=cyan*armB*disk*1.15;",
    "  float lane=exp(-pow(p.y*4.2,2.0))*smoothstep(0.85,0.05,r);",
    "  col*=1.0-lane*0.45;",
    "  col+=copper*bulge*0.55;",
    "  col+=paper*core*0.85;",
    "  col+=copper*core*0.35;",
    "  vec2 sA=uv+par*0.25;",
    "  vec2 sB=uv+par*0.7;",
    "  vec2 sC=uv*1.05+par*1.25;",
    "  col+=paper*stars(sA,36.0,1.2);",
    "  col+=paper*stars(sB,78.0,4.4)*0.85;",
    "  col+=cyan*stars(sC,150.0,8.1)*0.55;",
    "  vec2 k0=vec2(-0.42,0.22), k1=vec2(0.48,0.16), k2=vec2(-0.36,-0.28);",
    "  vec2 k3=vec2(0.40,-0.30), k4=vec2(0.02,0.48), k5=vec2(0.0,-0.50);",
    "  vec3 c0=copper, c1=vec3(0.62,0.81,0.42), c2=vec3(0.90,0.62,0.58);",
    "  vec3 c3=vec3(0.95,0.78,0.42), c4=cyan, c5=paper;",
    "  float d0=length(p-k0), d1=length(p-k1), d2=length(p-k2);",
    "  float d3=length(p-k3), d4=length(p-k4), d5=length(p-k5);",
    "  float h0=uHot==1.0?1.0:0.0, h1=uHot==2.0?1.0:0.0, h2=uHot==3.0?1.0:0.0;",
    "  float h3=uHot==4.0?1.0:0.0, h4=uHot==5.0?1.0:0.0, h5=uHot==6.0?1.0:0.0;",
    "  col+=c0*exp(-d0*d0*(18.0-h0*8.0))*(0.55+h0)+paper*exp(-d0*d0*80.0)*(0.35+h0);",
    "  col+=c1*exp(-d1*d1*(18.0-h1*8.0))*(0.55+h1)+paper*exp(-d1*d1*80.0)*(0.35+h1);",
    "  col+=c2*exp(-d2*d2*(18.0-h2*8.0))*(0.55+h2)+paper*exp(-d2*d2*80.0)*(0.35+h2);",
    "  col+=c3*exp(-d3*d3*(18.0-h3*8.0))*(0.55+h3)+paper*exp(-d3*d3*80.0)*(0.35+h3);",
    "  col+=c4*exp(-d4*d4*(18.0-h4*8.0))*(0.55+h4)+paper*exp(-d4*d4*80.0)*(0.35+h4);",
    "  col+=c5*exp(-d5*d5*(18.0-h5*8.0))*(0.55+h5)+paper*exp(-d5*d5*80.0)*(0.35+h5);",
    "  float vig=smoothstep(1.35,0.2,length(uv));",
    "  col*=vig;",
    "  col=col/(1.0+col*0.35);",
    "  gl_FragColor=vec4(col,1.0);",
    "}",
  ].join("\n");

  function compile(type, src) {
    var sh = gl.createShader(type);
    gl.shaderSource(sh, src);
    gl.compileShader(sh);
    if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
      gl.deleteShader(sh);
      return null;
    }
    return sh;
  }
  var vs = compile(gl.VERTEX_SHADER, vert);
  var fs = compile(gl.FRAGMENT_SHADER, frag);
  if (!vs || !fs) return;
  var prog = gl.createProgram();
  gl.attachShader(prog, vs);
  gl.attachShader(prog, fs);
  gl.bindAttribLocation(prog, 0, "a");
  gl.linkProgram(prog);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) return;
  gl.useProgram(prog);

  var buf = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, buf);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
  gl.enableVertexAttribArray(0);
  gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);

  var loc = {
    res: gl.getUniformLocation(prog, "uRes"),
    time: gl.getUniformLocation(prog, "uTime"),
    ptr: gl.getUniformLocation(prog, "uPtr"),
    scroll: gl.getUniformLocation(prog, "uScroll"),
    hot: gl.getUniformLocation(prog, "uHot"),
    focus: gl.getUniformLocation(prog, "uFocus"),
  };

  var ptr = [0, 0];
  var hot = 0;
  var focus = [0, 0];
  var focusTarget = [0, 0];
  var knots = {
    1: [-0.42, 0.22],
    2: [0.48, 0.16],
    3: [-0.36, -0.28],
    4: [0.4, -0.3],
    5: [0.02, 0.48],
    6: [0, -0.5],
  };
  var running = true;
  var start = performance.now();
  var last = start;

  function resize() {
    var dpr = Math.min(window.devicePixelRatio || 1, 1.5);
    var w = Math.max(1, canvas.clientWidth);
    var h = Math.max(1, canvas.clientHeight);
    var W = Math.floor(w * dpr);
    var H = Math.floor(h * dpr);
    if (canvas.width !== W || canvas.height !== H) {
      canvas.width = W;
      canvas.height = H;
    }
    gl.viewport(0, 0, canvas.width, canvas.height);
  }

  function frame(now) {
    if (!running) return;
    var dt = Math.min(0.05, (now - last) / 1000);
    last = now;
    var k = 1 - Math.pow(0.0015, dt);
    focus[0] += (focusTarget[0] - focus[0]) * k;
    focus[1] += (focusTarget[1] - focus[1]) * k;
    resize();
    var scroll = Math.min(1.2, window.scrollY / Math.max(1, window.innerHeight));
    gl.uniform2f(loc.res, canvas.width, canvas.height);
    gl.uniform1f(loc.time, (now - start) / 1000);
    gl.uniform2f(loc.ptr, ptr[0], ptr[1]);
    gl.uniform1f(loc.scroll, scroll);
    gl.uniform1f(loc.hot, hot);
    gl.uniform2f(loc.focus, focus[0], focus[1]);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    requestAnimationFrame(frame);
  }

  window.addEventListener(
    "pointermove",
    function (e) {
      ptr[0] = e.clientX / window.innerWidth * 2 - 1;
      ptr[1] = 1 - e.clientY / window.innerHeight * 2;
    },
    { passive: true },
  );
  document.addEventListener("pro-cluster", function (e) {
    var index = e.detail && e.detail.index ? e.detail.index : 0;
    hot = index;
    focusTarget = knots[index] ? knots[index].slice() : [0, 0];
    if (e.detail && e.detail.snap) {
      focus[0] = focusTarget[0];
      focus[1] = focusTarget[1];
    }
  });
  document.addEventListener("visibilitychange", function () {
    if (document.hidden) running = false;
    else if (!running) {
      running = true;
      requestAnimationFrame(frame);
    }
  });
  window.__galaxyStop = function () {
    running = false;
  };

  canvas.hidden = false;
  requestAnimationFrame(frame);
})();
