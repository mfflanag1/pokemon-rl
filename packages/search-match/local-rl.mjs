// One subprocess owns one Showdown battle. Only the configured player's view crosses stdout.
import readline from 'node:readline';
import assert from 'node:assert/strict';
import {StructuredSession} from '../structured-policy/session.mjs';
import {ACTIONS} from '../full-showdown/actions.mjs';
import {submittedStep} from '../teacher-assisted/external-worker.mjs';

let session, frame, side, foe, cursor=0;
function observation(){
  if(frame.outcome) return {done:true,kind:frame.outcome.kind,
    score:frame.outcome.kind==='terminal'?frame.outcome.rewards[side]:null};
  const player=session.projection.players[side],req=player.request,f=frame.players[side];
  assert(player.pending && req.side.id===side);
  const recent=player.protocol.slice(cursor).filter(l=>l.startsWith('|')&&!l.startsWith('|request|')&&!l.startsWith('|t:|')&&l!=='|');
  cursor=player.protocol.length;
  const legal=f.mask.flatMap((ok,i)=>{
    if(!ok)return [];
    const name=i>=8?req.side.pokemon[i-8]?.details:req.active?.[0]?.moves[i%4]?.move;
    return [{id:i,choice:ACTIONS[i],name:name??ACTIONS[i]}];
  });
  return {done:false,side,turn:f.turn,phase:f.phase,request_id:player.request_id,
    own_team:req.side.pokemon.map(p=>({details:p.details,condition:p.condition,active:p.active,item:p.item,ability:p.ability??p.baseAbility,moves:p.moves,teraType:p.teraType})),
    legal, recent_events:recent};
}
async function advance(action){
  for(let i=0;i<32;i++){
    const actions={},request_ids={};
    if(frame.outcome)return;
    if([side,foe].every(s=>frame.players[s].phase==='move'&&frame.players[s].turn>=240)){frame=session.cutoff();return;}
    const actor=session.projection.players[side];
    if(actor.pending){
      if(action===undefined)return;
      if(!Number.isInteger(action)||!frame.players[side].mask[action])throw Error('Action outside own legal mask');
      actions[side]=action;request_ids[side]=actor.request_id;action=undefined;
    }
    const opponent=session.projection.players[foe];
    if(opponent.pending){actions[foe]=frame.tactical_actions[foe];request_ids[foe]=opponent.request_id;}
    assert(Object.keys(actions).length);
    frame=await submittedStep(session,{actions,request_ids});
  }
  throw Error('Exceeded internal opponent steps');
}
try{
  for await(const line of readline.createInterface({input:process.stdin,crlfDelay:Infinity})){
    const c=JSON.parse(line);
    if(c.op==='reset'&&!session){
      assert(['p1','p2'].includes(c.side)&&['train','development'].includes(c.split));
      side=c.side;foe=side==='p1'?'p2':'p1';session=new StructuredSession();
      frame=await session.start({episodeIndex:c.episode,runSeed:c.seed,split:c.split,swap:false,tacticalSide:foe});
      await advance();
    }else if(c.op==='step'&&session&&!frame.outcome){
      assert.equal(c.request_id,session.projection.players[side].request_id);
      await advance(c.action);
    }else throw Error('Unexpected battle command');
    process.stdout.write(JSON.stringify(observation())+'\n');
  }
}finally{session?.close();}
