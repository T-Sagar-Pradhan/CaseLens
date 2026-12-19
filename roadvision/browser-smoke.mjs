import {chromium} from 'playwright';
import assert from 'node:assert/strict';
import {spawn} from 'node:child_process';
const server=spawn(process.env.PYTHON||'python3',['-m','http.server','8766','--bind','127.0.0.1','--directory','public'],{stdio:'ignore'});let browser;
try{
 for(let i=0;i<50;i++){try{if((await fetch('http://127.0.0.1:8766/')).ok)break}catch{}await new Promise(r=>setTimeout(r,200))}
 browser=await chromium.launch({headless:true,args:['--no-sandbox']});
 const page=await browser.newPage({viewport:{width:1365,height:980}}),errors=[];page.on('pageerror',e=>errors.push(e.message));
 await page.goto('http://127.0.0.1:8766/');await page.getByRole('button',{name:'Demo image'}).click();
 await page.waitForFunction(()=>document.querySelector('#message').textContent.includes('Image ready'));
 await page.getByRole('button',{name:'Analyze scene'}).click();
 await page.waitForFunction(()=>document.querySelector('#frames').textContent==='1',{},{timeout:120000});
 const results=await page.locator('#detections').innerText();console.log(results);assert.match(results,/bus/);assert.match(results,/person/);
 await page.locator('#region').uncheck();assert.equal(await page.locator('#review-count').textContent(),'0');await page.locator('#region').check();assert.equal(await page.locator('#frames').textContent(),'1');
 const download=page.waitForEvent('download');await page.getByRole('button',{name:'Export CSV'}).click();assert.equal((await download).suggestedFilename(),'roadvision-session.csv');
 await page.screenshot({path:'roadvision-desktop.png',fullPage:true});
 await page.locator('#file').setInputFiles('public/sample.jpg');await page.waitForFunction(()=>document.querySelector('#message').textContent.includes('Image ready'));await page.getByRole('button',{name:'Analyze scene'}).click();await page.waitForFunction(()=>document.querySelector('#frames').textContent==='1',{},{timeout:120000});assert.match(await page.locator('#detections').innerText(),/bus/);
 await page.setViewportSize({width:390,height:844});assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth),true);
 await page.screenshot({path:'roadvision-mobile.png',fullPage:true});assert.deepEqual(errors,[]);
 console.log('Browser real model inference, CSV and mobile width passed.');
}finally{if(browser)await browser.close();server.kill()}
