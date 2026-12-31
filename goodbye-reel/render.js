// node render.js out.mp4 [startFrame endFrame]   silent render (master; compress afterwards)
// node render.js --stills dir t...  preview frames
const {chromium}=require('playwright'),{spawn}=require('child_process'),fs=require('fs'),path=require('path');
const FPS=30,DUR=47.6,a=process.argv.slice(2);
(async()=>{const b=await chromium.launch();
const open=async()=>{const p=await b.newPage({viewport:{width:1080,height:1920}});p.on('console',m=>console.log(m.text()));p.on('pageerror',e=>{console.error(e);process.exit(1)});await p.goto('file://'+path.join(__dirname,'reel.html'));await p.evaluate(()=>window.ready);return p};
const shot=async(p,t)=>Buffer.from((await p.evaluate(t=>{draw(t);return cv.toDataURL('image/jpeg',.97)},t)).split(',')[1],'base64');
if(a[0]=='--stills'){const p=await open();for(const t of a.slice(2))fs.writeFileSync(`${a[1]}/${t.padStart(5,'0')}.jpg`,await shot(p,+t));return b.close()}
const n0=+(a[1]||0),n=+(a[2]||Math.round(FPS*DUR)),K=4,ps=await Promise.all(Array.from({length:K},open));
const ff=spawn('ffmpeg',['-y','-loglevel','error','-f','image2pipe','-framerate',FPS,'-c:v','mjpeg','-i','-','-vf','noise=alls=4:allf=t,scale=out_color_matrix=bt709:out_range=tv,format=yuv420p','-c:v','libx264','-crf','17','-preset','medium','-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709',a[0]],{stdio:['pipe','inherit','inherit']});
for(let i=n0;i<n;i+=K){const r=await Promise.all(ps.map((p,j)=>i+j<n?shot(p,(i+j)/FPS):null));for(const x of r)if(x&&!ff.stdin.write(x))await new Promise(r=>ff.stdin.once('drain',r))}
ff.stdin.end();await new Promise(r=>ff.on('close',r));await b.close()})();
