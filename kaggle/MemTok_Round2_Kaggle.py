# MemTok round 2. Paste this entire file into ONE NEW cell after section 8.
# Keep the original kernel alive. No Run All, restart or re-extraction needed.
# Set to the remaining session minutes minus a safety margin before the first run.
V2_MINUTES = 285
V2_RUN_GENERATION = True
V2_TRAIN = 1024
V2_EVAL = 128

import ast, json, re, time, gc, traceback, threading, zipfile, hashlib, os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd, torch
from IPython.display import FileLink

def memtok_round2():
    start=time.monotonic()
    deadline=start+V2_MINUTES*60
    required='ROOT tr va feature cached read save csv seed Ranker TfidfVectorizer MemTokModel load_qwen greedy_answer score_one BASE DT'.split()
    missing=[k for k in required if k not in globals()]
    if missing: raise RuntimeError('Run in the live original notebook after section 8. Missing '+str(missing))
    assert torch.cuda.is_available()
    assert len(tr)>=V2_TRAIN and len(va)>=V2_EVAL and va.episode.nunique()>1
    assert V2_TRAIN%4==0 and V2_EVAL>=64
    out=ROOT.parent/'memtok_round2'
    out.mkdir(exist_ok=True)
    for ep in set(tr.episode)|set(va.episode):
        assert feature(ep).is_file(),f'Missing original features for {ep}'
    for s in range(3):
        assert (ROOT/f'rank_perceiver_4_s{s}.pt').exists(), 'Original rank checkpoints required'
    devices=torch.cuda.device_count()
    meta=dict(version=2,base=BASE,train=V2_TRAIN,validation=V2_EVAL,
              split=hashlib.sha256((ROOT/'split.csv').read_bytes()).hexdigest(),
              ranking_seeds=[0,1,2],epochs=5,wrong_video='next validation episode in sorted order',
              gen_seed=0,gen_format='inclusive ranges separated by commas, semicolons between goals',
              gen_epochs=1,gen_cap=192,gen_accumulation=4,gen_lora_rank=8,gen_lora_alpha=16,
              gen_encoder_lr=2e-4,gen_lora_lr=1e-4)
    manifest=out/'settings.json'
    if manifest.exists(): assert json.loads(manifest.read_text())==meta,'Different settings or data. Use a new output folder.'
    manifest.write_text(json.dumps(meta,indent=2))
    ids=sorted(va.episode.unique())
    wrong=dict(zip(ids,ids[1:]+ids[:1]))
    print('GPU count',devices,'| training and validation questions',len(tr),len(va),flush=True)
    def elapsed(): return round((time.monotonic()-start)/60,1)
    def export2(label):
        dest=ROOT.parent/f'memtok_v2_{label}.zip'
        with zipfile.ZipFile(dest.with_suffix('.tmp'),'w',zipfile.ZIP_DEFLATED) as z:
            for f in sorted(out.iterdir()):
                if f.suffix in ('.json','.csv','.png','.txt'): z.write(f,'round2/'+f.name)
            for f in sorted(ROOT.iterdir()):
                if f.suffix in ('.json','.csv','.png'): z.write(f,'original/'+f.name)
        dest.with_suffix('.tmp').replace(dest)
        print('Saved',dest,flush=True)
        display(FileLink(os.path.relpath(dest)))
    def interval(d):
        a=d.groupby(level=0).agg(['sum','count']).to_numpy()
        b=a[np.random.default_rng(7).integers(len(a),size=(4000,len(a)))].sum(1)
        lo,hi=np.quantile(b[:,0]/b[:,1],[.025,.975])
        return dict(delta=d.mean(),low=lo,high=hi,n=len(d),episodes=len(a))

    # Retrieval. Change one component at a time. Original classifier and data stay fixed.
    class Variant(Ranker):
        def __init__(self,mode,vocab):
            super().__init__('perceiver',4,vocab)
            self.mode=mode
            if mode=='aware':
                self.compress.query_aware=True
                self.compress.q_proj=torch.nn.Linear(128,128)
        def forward(self,x,q):
            if self.mode not in ('aware','no_time'): return super().forward(x,q)
            h=self.text(q)
            src=self.project(x.float())
            def predict(z):
                z=self.norm(z)
                w=torch.einsum('btmd,bd->btm',z,h).div(128**.5).softmax(-1)
                v=torch.einsum('btm,btmd->btd',w,z)
                inp=v*(1+h[:,None])+h[:,None]
                if self.mode!='no_time': inp=inp+self.time
                return self.out(self.context(inp)).squeeze(-1)
            if self.mode=='aware':
                return predict(self.compress(src.expand(len(q),-1,-1,-1),h))
            return predict(self.compress(src).expand(len(q),-1,-1,-1))

    def rank2():
        vec=TfidfVectorizer(ngram_range=(1,2),max_features=2048).fit(tr.question)
        ref=json.loads((ROOT/'tfidf.json').read_text())
        assert list(vec.get_feature_names_out())==ref['tokens'] and np.allclose(vec.idf_,ref['idf'])
        def blocks(df):
            for e,d in df.groupby('episode'):
                q=torch.tensor(vec.transform(d.question).toarray(),dtype=torch.float32)
                y=torch.zeros(len(d),96)
                for i,gs in enumerate(d.groups):
                    y[i,sorted(set(j for g in gs for j in g))]=1
                yield e,(q,y,d)
        train,val=dict(blocks(tr)),dict(blocks(va))
        labels=torch.cat([b[1] for b in train.values()])
        weight=((1-labels).sum()/labels.sum().clamp_min(1)).cuda()
        parts=[]
        for s in range(3):
            orig=pd.read_csv(ROOT/f'retrieval_perceiver_4_s{s}.csv')
            assert set(orig.uid)==set(va.uid)
            parts.append(orig.assign(mode='original'))
            for mode in ['wrong_video','no_time','aware']:
                key=f'{mode}_s{s}'
                dest=out/(key+'.csv')
                if dest.exists():
                    parts.append(pd.read_csv(dest))
                    continue
                seed(s)
                model=Variant(mode,len(vec.vocabulary_)).cuda()
                opt=torch.optim.AdamW(model.parameters(),lr=3e-4)
                path=out/(key+'.pt')
                epoch0=0
                if mode=='wrong_video' or path.exists():
                    ck=read(ROOT/f'rank_perceiver_4_s{s}.pt' if mode=='wrong_video' else path)
                    model.load_state_dict(ck['model'])
                    epoch0=ck['epoch']
                    if mode=='wrong_video': assert epoch0==5
                    else: opt.load_state_dict(ck['opt'])
                    del ck
                for epoch in range(epoch0,5):
                    if time.monotonic()>=deadline: return False
                    seed(s+epoch)
                    model.train()
                    losses=[]
                    for e in np.random.permutation(list(train)):
                        q,y,_=train[e]
                        x=cached(e).cuda()[None]
                        opt.zero_grad(set_to_none=True)
                        total=0.
                        # Chunk the query-dependent compressor. Keep one update per episode.
                        step=8 if mode=='aware' else len(q)
                        for j in range(0,len(q),step):
                            scores=model(x,q[j:j+step].cuda())
                            loss=torch.nn.functional.binary_cross_entropy_with_logits(scores,y[j:j+step].cuda(),
                                    pos_weight=weight,reduction='sum')/y.numel()
                            loss.backward()
                            total+=loss.detach().item()
                        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                        opt.step()
                        losses.append(total)
                    save(dict(epoch=epoch+1,model=model.state_dict(),opt=opt.state_dict()),path)
                    print(elapsed(),'min',key,'epoch',epoch+1,'BCE',round(np.mean(losses),4),flush=True)
                model.eval()
                records=[]
                with torch.no_grad():
                    for e,(q,y,d) in val.items():
                        src=wrong[e] if mode=='wrong_video' else e
                        x=cached(src).cuda()[None]
                        pred=torch.cat([model(x,a.cuda()) for a in q.split(8 if mode=='aware' else len(q))])
                        for top,r in zip(pred.argsort(descending=True)[:,:8].tolist(),d.itertuples()):
                            pos={j for g in r.groups for j in g}
                            records.append(dict(mode=mode,seed=s,uid=r.uid,episode=e,source=src,category=r.high_level_category,
                                task=r.task_id,top8=top,hit1=int(top[0] in pos),recall8=len(set(top)&pos)/len(pos),
                                all_goals8=int(all(set(top)&set(g) for g in r.groups))))
                df=pd.DataFrame(records)
                csv(df,dest)
                parts.append(df)
                print(key,df[['hit1','recall8','all_goals8']].mean().round(4).to_dict(),flush=True)
                del model,opt
        full=pd.concat(parts,ignore_index=True)
        metrics=['hit1','recall8','all_goals8']
        per=full.groupby(['mode','seed'])[metrics].mean().reset_index()
        csv(per,out/'rank_seeds.csv')
        csv(full.groupby(['mode','category','seed'])[metrics].mean().reset_index(),out/'rank_categories.csv')
        display(per.groupby('mode')[metrics].agg(['mean','std']))
        stats=[]
        for metric in metrics:
            w=full.pivot_table(index=['episode','uid'],columns='mode',values=metric)
            assert len(w)==len(va) and not w.isna().any().any()
            for k in ['wrong_video','no_time','aware']:
                stats.append(dict(metric=metric,comparison=k+' minus original',**interval(w[k]-w.original)))
        csv(pd.DataFrame(stats),out/'rank_paired.csv')
        display(pd.DataFrame(stats))
        return True

    # Compact labels preserve all frame IDs and goal boundaries, including duplicates.
    def pack(groups):
        goals=[]
        for g in groups:
            spans=[]
            a=b=g[0]
            for v in g[1:]:
                if v==b+1: b=v
                else:
                    spans.append(str(a) if a==b else f'{a}-{b}')
                    a=b=v
            spans.append(str(a) if a==b else f'{a}-{b}')
            goals.append(','.join(spans))
        return ';'.join(goals)
    def unpack(text):
        result=[]
        for group in text.strip().split(';'):
            g=[]
            for span in group.split(','):
                match=re.fullmatch(r'\s*([0-9]{1,2})(?:\s*-\s*([0-9]{1,2}))?\s*',span)
                if not match: return []
                a=int(match[1])
                b=int(match[2] or a)
                if not 0<=a<=b<96: return []
                g.extend(range(a,b+1))
            result.append(g)
        return result
    for gs in list(tr.groups[:V2_TRAIN])+list(va.groups[:V2_EVAL]):
        assert unpack(pack(gs))==gs
    mutex=threading.Lock()
    def make_model(cfg):
        # Loading and adapter setup use global random state. Serialize those steps.
        with mutex:
            seed(0)
            dec,head,tok=load_qwen(cfg)
            model=MemTokModel(cfg,dec,head,tok).cuda()
            model.add_lora(r=8,alpha=16,dropout=0.)
            model.enable_gradient_checkpointing()
            prompt=('You are a video memory assistant. Return the exact relevant frame indices for each goal. '
                    'Use inclusive ranges for consecutive indices, commas within a goal and semicolons between goals. '
                    'For example 2-5,9;12-14 means frames 2 through 5 and 9 for goal one, then 12 through 14 for goal two. '
                    'Use only frame IDs 0 through 95. Output only the answer.')
            model.builder.prefix=model.builder._enc('<|im_start|>system\n'+prompt+'<|im_end|>\n<|im_start|>user\nVideo memory:\n')
            return model
    def gen_run(kind,m):
        name='compact_'+kind
        path=out/(name+'.pt')
        train=tr.iloc[:V2_TRAIN]
        val=va.iloc[:V2_EVAL]
        cfg=dict(data=dict(num_frames=96),model=dict(name=BASE,dtype=str(DT).split('.')[-1],attn_implementation='sdpa'),
            compressor=dict(type='meanpool' if kind=='blind' else kind,num_queries=m,width=256,depth=1,heads=4),
            temporal=dict(text_tags=True,timestep_embedding=True),aux=dict(weight=0),blind=kind=='blind')
        model=make_model(cfg)
        model.train()
        def batch(r,teach,swap=False):
            enc=model.builder.encode(r.question,pack(r.groups) if teach else None)
            return model.builder.collate([dict(enc,feats=cached(wrong[r.episode] if swap else r.episode))])
        def decode(tag,subset,swap):
            dest=out/(tag+'.csv')
            records=pd.read_csv(dest,keep_default_na=False).to_dict('records') if dest.exists() else []
            assert [r['uid'] for r in records]==subset.uid.tolist()[:len(records)]
            for r in subset.iloc[len(records):].itertuples():
                if time.monotonic()>=deadline: return
                b=batch(r,False,swap)
                raw,capped=greedy_answer(model,b,max_new_tokens=192)
                groups=unpack(raw)
                text=str(groups)
                with mutex:
                    scores=score_one(text,r.answer)
                records.append(dict(name=tag,uid=r.uid,category=r.high_level_category,episode=r.episode,
                    source=wrong[r.episode] if swap else r.episode,question=r.question,ground_truth=r.answer,
                    raw=raw,prediction=text,capped=int(capped),predicted_ids=sum(map(len,groups)),
                    true_ids=sum(map(len,r.groups)),**scores))
                csv(pd.DataFrame(records),dest)
                if len(records)%16==0: print(elapsed(),'min',tag,'decoded',len(records),'/',len(subset),flush=True)
        def midpoint():
            model.eval()
            decode(name+'_512',val.iloc[:64],False)
            model.train()
        params={n:p for n,p in model.named_parameters() if p.requires_grad}
        assert all(p.dtype==torch.float32 for p in params.values())
        opt=torch.optim.AdamW([dict(params=[p for n,p in params.items() if n.startswith('encoder.')],lr=2e-4),
                               dict(params=[p for n,p in params.items() if not n.startswith('encoder.')],lr=1e-4)],weight_decay=.01)
        scaler=torch.amp.GradScaler('cuda',enabled=DT==torch.float16,init_scale=128.)
        start=0
        hist=[]
        if path.exists():
            ck=read(path)
            assert ck['config']==cfg
            with torch.no_grad():
                for n,p in params.items(): p.copy_(ck['weights'][n])
            opt.load_state_dict(ck['optimizer'])
            scaler.load_state_dict(ck['scaler'])
            start,hist=ck['done'],ck['history']
            del ck
        else:
            model.encoder.compressor.init_gain_(cached(train.iloc[0].episode)[None].cuda().float())
        torch.cuda.reset_peak_memory_stats()
        if start==512: midpoint()
        starttime=time.time()
        decoding_time=0.
        accum=4
        for j in range(start,len(train),accum):
            if time.monotonic()>=deadline: return
            part=train.iloc[j:j+accum]
            opt.zero_grad(set_to_none=True)
            losses=[]
            for r in part.itertuples():
                loss=model(batch(r,True))['loss']
                if not torch.isfinite(loss): raise FloatingPointError(f'Nonfinite loss at {r.uid}')
                scaler.scale(loss/len(part)).backward()
                losses.append(loss.item())
            scaler.unscale_(opt)
            norm=nn.utils.clip_grad_norm_(params.values(),1.,error_if_nonfinite=not scaler.is_enabled())
            scaler.step(opt)
            scaler.update()
            done=j+len(part)
            hist.append(dict(done=done,loss=float(np.mean(losses)),grad=float(norm),scale=scaler.get_scale()))
            if done==len(train) or done%32==0:
                if not any(np.isfinite(x['grad']) and x['grad']>0 for x in hist): raise FloatingPointError('No usable gradient')
                save(dict(config=cfg,weights={n:p.detach().cpu() for n,p in params.items()},optimizer=opt.state_dict(),
                          scaler=scaler.state_dict(),done=done,history=hist),path)
                csv(pd.DataFrame(hist),out/(name+'_loss.csv'))
                print(name,done,'loss',hist[-1]['loss'],'seconds/row',round((time.time()-starttime-decoding_time)/(done-start),2),
                      'peak GiB',round(torch.cuda.max_memory_allocated()/2**30,2),flush=True)
                if done==512:
                    t0=time.time()
                    midpoint()
                    decoding_time+=time.time()-t0
        del opt,scaler
        model.eval()
        decode(name,val,False)
        if kind=='perceiver' and time.monotonic()<deadline:
            decode(name+'_wrong',val,True)
    def worker(kind,gpu):
        try:
            with torch.cuda.device(gpu):
                print('Starting',kind,'on GPU',gpu,flush=True)
                gen_run(kind,4)
        except Exception:
            err=traceback.format_exc()
            (out/(kind+'_error.txt')).write_text(err)
            print(err,flush=True)
            return False
        return True

    def summarize():
        tables=[]
        for key in ['compact_perceiver','compact_blind','compact_perceiver_wrong']:
            path=out/(key+'.csv')
            if path.exists():
                d=pd.read_csv(path,keep_default_na=False)
                if len(d)==V2_EVAL: tables.append(d)
                else: print('Partial, excluded from summary:',key,len(d))
        first=pd.DataFrame()
        for kind in ['blind','perceiver']:
            path=out/f'compact_{kind}_512.csv'
            if path.exists():
                df=pd.read_csv(path,keep_default_na=False)
                if len(df)==64: first=pd.concat([first,df],ignore_index=True)
        if not tables and first.empty: return
        allpred=pd.concat(tables,ignore_index=True) if tables else first
        scores=['exact','relaxed','parse_fail','capped','predicted_ids','true_ids']
        summary=allpred.groupby('name')[scores].mean().reset_index()
        csv(summary,out/'compact_summary.csv')
        display(summary)
        csv(allpred.groupby(['name','category'])[scores].mean().reset_index(),out/'compact_categories.csv')
        if tables: first=pd.concat([first,allpred[allpred.uid.isin(va.uid.iloc[:64])]],ignore_index=True)
        for k in ['blind','perceiver','meanpool']:
            path=ROOT/f'vlm_{k}_4.csv'
            if path.exists():
                old=pd.read_csv(path)
                assert set(old.uid)==set(va.uid.iloc[:64])
                first=pd.concat([first,old],ignore_index=True)
        matched=first.groupby('name')[scores[:4]].mean().reset_index()
        csv(matched,out/'matched_first64.csv')
        display(matched)
        diffs=[]
        for metric in ['exact','relaxed']:
            w=allpred.pivot(index=['episode','uid'],columns='name',values=metric)
            if 'compact_perceiver' in w:
                for other in ['compact_blind','compact_perceiver_wrong']:
                    if other in w:
                        diffs.append(dict(metric=metric,comparison='compact_perceiver minus '+other,
                                          **interval(w.compact_perceiver-w[other])))
        if diffs:
            csv(pd.DataFrame(diffs),out/'compact_paired.csv')
            display(pd.DataFrame(diffs))

    cached.cache_clear()
    gc.collect()
    torch.cuda.empty_cache()
    complete=rank2()
    export2('retrieval')
    if not complete or not V2_RUN_GENERATION: return
    gc.collect()
    torch.cuda.empty_cache()
    with ThreadPoolExecutor(max_workers=min(2,devices)) as pool:
        jobs=[pool.submit(worker,'perceiver',0),pool.submit(worker,'blind',1 if devices>1 else 0)]
        ok=[j.result() for j in jobs]
    summarize()
    export2('report')
    cached.cache_clear()
    gc.collect()
    torch.cuda.empty_cache()
    if not all(ok): print('One or more runs failed. Check the error log in the archive.')
    elif time.monotonic()>=deadline: print('Time budget reached. Keep checkpoints to resume.')
    else: print('Round 2 complete in',elapsed(),'minutes.')
memtok_round2()
