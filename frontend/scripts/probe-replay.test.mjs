import assert from "node:assert/strict";
import { test } from "node:test";
import { chromium } from "@playwright/test";
import { probe } from "./probe-replay.mjs";

test("sample requires a moving timeline and pauses between windows", async (t) => {
  const browser = await chromium.launch();
  t.after(() => browser.close());
  const page = await browser.newPage();
  await page.setContent(`
 <input type="range" min="1" max="5000" value="1">
 <button>Play replay</button>
 <script>
 const slider=document.querySelector("input"), button=document.querySelector("button");
 let timer;
 button.onclick=()=>{
   if(timer){
     clearInterval(timer);
     timer=null;
     button.textContent="Play replay";
   }else{
     timer=setInterval(()=>slider.stepUp(),10);
     button.textContent="Pause replay";
   }
 };
 </script>`);
  for (const pos of [10, 100]) {
    const stats = await probe(page, pos, 200);
    assert.ok(stats.to > pos);
    assert.ok(stats.samples > 0 && stats.maxMs >= stats.p95Ms);
    assert.equal(await page.getByRole("button").innerText(), "Play replay");
  }
  await page.setContent('<input type="range"><button>Play</button>');
  await assert.rejects(probe(page, 20, 100), /Playback did not advance/);
});
