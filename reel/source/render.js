const {chromium}=require('playwright'),fs=require('fs'),http=require('http');
(async()=>{const [,,dir,ss,...fr]=process.argv;fs.mkdirSync(dir,{recursive:true});
let list=fr.map(Number); if(fr[0]=='mod'){list=[];for(let i=+fr[1];i<480;i+=4)list.push(i)}
const srv=http.createServer((q,r)=>{const f=__dirname+'/'+q.url.slice(1);if(!fs.existsSync(f)){r.writeHead(404);return r.end()}r.writeHead(200,{'content-type':f.endsWith('html')?'text/html':f.endsWith('png')?'image/png':'font/woff2'});fs.createReadStream(f).pipe(r)}).listen(0);
const b=await chromium.launch(),p=await b.newPage();p.on('pageerror',e=>console.log('ERR',e.message));
await p.goto(`http://localhost:${srv.address().port}/reel.html`);await p.evaluate('init()');
for(const n of list){if(fs.existsSync(`${dir}/${String(n).padStart(4,'0')}.jpg`))continue;const d=await p.evaluate(`frame(${n},${ss})`);fs.writeFileSync(`${dir}/${String(n).padStart(4,'0')}.jpg`,Buffer.from(d.split(',')[1],'base64'))}
await b.close();srv.close()})()
