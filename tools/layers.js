// Renders text lines and closing-screen parts as transparent full-width PNG layers. usage: node layers.js text.html outdir
const {chromium}=require('playwright'),path=require('path'),fs=require('fs');(async()=>{
const [,,txt,out]=process.argv;const b=await chromium.launch(),p=await b.newPage({viewport:{width:1080,height:1920}});
await p.goto('file://'+path.resolve(txt));await p.evaluate(()=>document.fonts.ready);
for(const e of await p.$$('p'))await e.screenshot({path:`${out}/t_${await e.getAttribute('id')}.png`,omitBackground:true});
await p.goto('file://'+path.resolve(__dirname,'../brand/end-screen.html'));await p.evaluate(()=>document.fonts.ready);
const sel=['img','.tag','.pos','hr','.tel','.adr'];
await p.addStyleTag({content:'body>*{visibility:hidden}'});await p.screenshot({path:out+'/e_bg.png'});
await p.addStyleTag({content:'body{background:transparent!important}'});
for(let i=0;i<sel.length;i++){await p.evaluate(([s,i])=>{document.querySelectorAll('body>*').forEach(e=>e.style.visibility='hidden');document.querySelector(s).style.visibility='visible'},[sel[i],i]);await p.screenshot({path:`${out}/e_${i}.png`,omitBackground:true})}
await b.close()})()
