const $=s=>document.querySelector(s);
const dialog=$('#viewer'),canvas=$('#cloudCanvas');
const gl=canvas.getContext('webgl',{antialias:false});
let program,vertices=0,azimuth,elevation,scale,panX,panY,extent,mid,activeCloud;
function homeCloud(){azimuth=0;elevation=20*Math.PI/180;panX=panY=0;setZoom(1.5)}
function paintCloud(){
 if(!program||!dialog.open)return;
 const r=canvas.getBoundingClientRect(),d=Math.min(devicePixelRatio,2);
 canvas.width=Math.round(r.width*d);canvas.height=Math.round(r.height*d);gl.viewport(0,0,canvas.width,canvas.height);
 gl.clearColor(.035,.065,.055,1);gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);
 gl.uniform4f(gl.getUniformLocation(program,'view'),azimuth,elevation,scale/extent,canvas.height/canvas.width);
 gl.uniform3fv(gl.getUniformLocation(program,'mid'),mid);gl.uniform2f(gl.getUniformLocation(program,'pan'),panX,panY);
 gl.uniform1f(gl.getUniformLocation(program,'size'),2*d);gl.drawArrays(gl.POINTS,0,vertices);
}
function initCloud(){
 if(program)return;
 const sources=[
 'attribute vec3 pos,col; varying vec3 rgb; uniform vec4 view; uniform vec3 mid; uniform vec2 pan; uniform float size; void main(){vec3 p=pos-mid;float a=view.x,e=view.y;float x=p.x*sin(a)-p.y*cos(a),z=p.x*cos(a)+p.y*sin(a);float y=p.z*cos(e)+z*sin(e);float depth=z*cos(e)-p.z*sin(e);gl_Position=vec4(vec2(x*view.w,y)*view.z+pan,clamp(depth*.003,-.99,.99),1.);gl_PointSize=size*(1.0+0.3*length(pos)/50.0);rgb=col;}',
 'precision mediump float; varying vec3 rgb; void main(){gl_FragColor=vec4(rgb,1.);}'
 ];
 program=gl.createProgram();sources.forEach((src,i)=>{const sh=gl.createShader(i?gl.FRAGMENT_SHADER:gl.VERTEX_SHADER);gl.shaderSource(sh,src);gl.compileShader(sh);gl.attachShader(program,sh)});
 gl.linkProgram(program);gl.useProgram(program);gl.enable(gl.DEPTH_TEST);gl.bindBuffer(gl.ARRAY_BUFFER,gl.createBuffer());
 for(const [attr,offset] of [['pos',0],['col',12]]){const loc=gl.getAttribLocation(program,attr);gl.enableVertexAttribArray(loc);gl.vertexAttribPointer(loc,3,gl.FLOAT,false,24,offset)}
}
window.loadCloud=(id,encoded)=>{
 if(id!==activeCloud||!dialog.open)return;
 initCloud();const bytes=Uint8Array.from(atob(encoded),s=>s.charCodeAt(0));const data=new DataView(bytes.buffer);
 vertices=bytes.length/9;const buf=new Float32Array(vertices*6),mean=[0,0,0];
 for(let i=0;i<vertices;i++)for(let j=0;j<3;j++){
  const x=data.getInt16(i*9+j*2,true)/100;buf[i*6+j]=x;mean[j]+=x;buf[i*6+j+3]=bytes[i*9+6+j]/255;
 }
 mid=mean.map(v=>v/vertices);extent=27;gl.bufferData(gl.ARRAY_BUFFER,buf,gl.STATIC_DRAW);homeCloud();
};
document.querySelectorAll('[data-cloud]').forEach(button => button.onclick=()=>{
 button.closest('figure').querySelector('video').pause();activeCloud=Number(button.dataset.cloud);dialog.showModal();vertices=0;
 if(!gl){$('#cloudHelp').textContent='This 3D view requires WebGL.';return}
 const script=document.createElement('script');script.src='media/gallery/cloud'+activeCloud+'.js';
 script.onload=()=>script.remove();script.onerror=()=>{$('#cloudHelp').textContent='Could not load the point cloud.';script.remove()};document.head.append(script);
});
$('#closeCloud').onclick=()=>dialog.close();$('#resetCloud').onclick=homeCloud;
let drag=null;canvas.onpointerdown=e=>{canvas.setPointerCapture(e.pointerId);drag=[e.clientX,e.clientY]};
canvas.onpointermove=e=>{if(!drag)return;const dx=e.clientX-drag[0],dy=e.clientY-drag[1];drag=[e.clientX,e.clientY];
 if(e.shiftKey||$('#panMode').checked){panX+=2*dx/canvas.clientWidth;panY-=2*dy/canvas.clientHeight}
 else{azimuth+=dx*.009;elevation=Math.max(-1.48,Math.min(1.48,elevation+dy*.009))}paintCloud()};
canvas.onpointerup=canvas.onpointercancel=()=>drag=null;
const zoomSlider=$('#cloudZoom');
function setZoom(value){
 zoomSlider.value=value;
 scale=Number(zoomSlider.value);
 $('#zoomValue').textContent=scale.toFixed(2)+'×';
 paintCloud();
}
zoomSlider.oninput=()=>setZoom(zoomSlider.value);
function zoom(factor){setZoom(scale*factor)}
canvas.onwheel=e=>{e.preventDefault();zoom(Math.exp(-e.deltaY*.0015))};
$('#zoomIn').onclick=()=>zoom(1.25);$('#zoomOut').onclick=()=>zoom(.8);addEventListener('resize',paintCloud);
