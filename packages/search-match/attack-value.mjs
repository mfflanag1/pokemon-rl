import fs from 'node:fs';
import {pathToFileURL} from 'node:url';
import {Dex} from '../reference-node/engine.mjs';
import {damageProxy, fraction, switchValue} from '../showdown-panel/policy.mjs';

export function proxies(p) {
  const own=p.own.find(m=>m.active), foe=p.opponent.find(m=>m.active);
  if (!own || !foe || p.phase!=='move') return null;
  const view={weather:p.weather,turn:p.turn,hazards:{[p.side]:p.side_conditions.own}};
  const pressure=p.mask.slice(0,8).map((ok,a)=>{
    const m=p.active_moves[a%4];
    if (!ok || !m || m.category==='Status') return null;
    const tera=a>=4 ? own.tera_type : null;
    const damage=Math.max(0,Math.min(1,damageProxy(m.id,own,foe,view,tera,{type:m.type,basePower:m.base_power})));
    return {damage,portion:Math.min(1,damage/Math.max(.01,fraction(foe))),priority:Number(Dex.moves.get(m.id).priority>0)};
  });
  const stay=switchValue(own,foe,view,p.side,false);
  const bench=p.mask.slice(8).map((ok,i)=>ok ? switchValue(p.own[i],foe,view,p.side,true)-stay : null);
  return {pressure,bench};
}

if (process.argv[1] && import.meta.url===pathToFileURL(process.argv[1]).href) {
  console.log(JSON.stringify(JSON.parse(fs.readFileSync(0,'utf8')).map(proxies)));
}
