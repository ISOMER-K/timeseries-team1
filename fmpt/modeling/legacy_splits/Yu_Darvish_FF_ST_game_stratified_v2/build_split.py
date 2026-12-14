#!/usr/bin/env python3
"""Assign complete games with fixed season quotas and balanced FF/ST bank counts."""
import collections
import csv
import hashlib
import io
import json
import os
import math
import random
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[4]
ZIP = Path(os.environ.get('FMPT_SPLIT_ARCHIVE', str(ROOT / 'data/darvish_pitch_list_for_split.zip')))
RAW = Path(os.environ.get('FMPT_RAW_MANIFEST', str(ROOT / 'data_extraction/timeseriesdataset/output/mlb_pitch_dataset_v2_yu_darvish_ff_st_fc_si_20261123/raw/manifest.csv')))
OUT = Path(__file__).resolve().parent
SEED = 20261126
CANDIDATES = 10000
SPLITS = ('train','validation','test')

def readz(z,name):
    with z.open(name) as f:
        return list(csv.DictReader(io.TextIOWrapper(f,encoding='utf-8-sig',newline='')))
def write(name, rows, fields):
    with (OUT/name).open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='raise'); w.writeheader(); w.writerows(rows)
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()
with ZipFile(ZIP) as z:
    pitches=readz(z,'pitch_list.csv'); games=readz(z,'game_counts.csv')
with RAW.open(newline='',encoding='utf-8') as f: raw=list(csv.DictReader(f))
raw_by_id={r['video_id']:r for r in raw}
assert len(raw_by_id)==len(raw) and len(pitches)==4061 and len(games)==183
for key in ('video_id','pitch_uid','play_id','video_asset_id'):
    assert all(r[key] for r in pitches) and len({r[key] for r in pitches})==len(pitches), key
assert len({g['game_pk'] for g in games})==len(games)
games_by_id={g['game_pk']:g for g in games}; counter=collections.Counter()
for r in pitches:
    rr=raw_by_id[r['video_id']]
    assert all(r[k]==rr[k] for k in ('pitch_uid','play_id','video_asset_id'))
    assert r['pitch_type_raw']==rr['pitch'] and r['game_date']==rr['date'] and r['season']==rr['season']
    assert r['game_pk'] in games_by_id and r['game_date']==games_by_id[r['game_pk']]['game_date'] and r['season']==games_by_id[r['game_pk']]['season']
    assert (r['pitch_type_raw'],r['pitch_class']) in {('FF','FF'),('ST','SL')}
    assert r['bank_included'] in ('True','False')
    counter[(r['game_pk'],r['pitch_class'],'all')]+=1
    if r['bank_included']=='True':
        counter[(r['game_pk'],r['pitch_class'],'bank')]+=1
        assert rr['extraction_complete']=='True' and rr['keypoint_file'] and Path(rr['keypoint_file']).is_file()
for g in games:
    for pc in ('FF','SL'):
        for scope in ('all','bank'):
            assert int(g[f'{pc}_{scope}'])==counter[(g['game_pk'],pc,scope)]
eligible=[g for g in games if int(g['FF_bank'])+int(g['SL_bank'])>0]
assert len(eligible)==182
by_season={s:sorted([g for g in eligible if g['season']==s],key=lambda g:g['game_pk']) for s in sorted({g['season'] for g in eligible})}
# 27 validation and 27 test games; distribute each by largest season remainder.
# Smallest-season-first tie breaking is deterministic; all quotas fit in each season.
n=len(eligible); target_holdout=round(n*0.15)
base={s:math.floor(len(gs)*target_holdout/n) for s,gs in by_season.items()}
rank=sorted(by_season,key=lambda s:(-(len(by_season[s])*target_holdout/n-base[s]),s))
quotas=dict(base)
for s in rank[:target_holdout-sum(base.values())]: quotas[s]+=1
assert sum(quotas.values())==target_holdout
assert all(2*quotas[s] < len(gs) for s,gs in by_season.items())
rng=random.Random(SEED); best_score=float('inf'); best_assignment=None
season_totals={s:{c:sum(int(g[c+'_bank']) for g in gs) for c in ('FF','SL')} for s,gs in by_season.items()}
global_totals={c:sum(v[c] for v in season_totals.values()) for c in ('FF','SL')}
for _ in range(CANDIDATES):
    assignment={}; score=0.0; global_counts={split:collections.Counter() for split in SPLITS}
    for s,gs in by_season.items():
        shuffled=gs.copy(); rng.shuffle(shuffled); q=quotas[s]
        partitions={'validation':shuffled[:q],'test':shuffled[q:2*q],'train':shuffled[2*q:]}
        for split,part in partitions.items():
            for g in part: assignment[g['game_pk']]=split
            for c in ('FF','SL'):
                observed=sum(int(g[c+'_bank']) for g in part)
                expected=season_totals[s][c]*len(part)/len(gs)
                score+=(observed-expected)**2/max(expected,1)
                global_counts[split][c]+=observed
    for split in SPLITS:
        share=(n-2*target_holdout)/n if split=='train' else target_holdout/n
        for c in ('FF','SL'):
            expected=global_totals[c]*share
            score+=2*(global_counts[split][c]-expected)**2/max(expected,1)
    if score<best_score:
        best_score=score; best_assignment=assignment
assert best_assignment is not None and len(best_assignment)==182
assign=[]
for g in sorted(eligible,key=lambda g:(g['game_date'],g['game_pk'])):
    assign.append({k:g[k] for k in ('game_pk','game_date','season','fps_class','FF_all','SL_all','FF_bank','SL_bank')} | {'split':best_assignment[g['game_pk']]})
fields=['pitch_uid','video_id','play_id','video_asset_id','game_pk','game_date','season','fps_class','pitch_type_raw','pitch_class','bank_included','bank_status','split']
manifest=[]; excluded=[]
for r in pitches:
    item={k:r[k] for k in fields if k!='split'}
    item['split']=best_assignment.get(r['game_pk'],'unassigned_no_bank_pitch')
    (manifest if r['game_pk'] in best_assignment else excluded).append(item)
manifest.sort(key=lambda r:(r['game_date'],r['game_pk'],r['video_id']))
write('game_assignment_v2.csv',assign,['game_pk','game_date','season','fps_class','FF_all','SL_all','FF_bank','SL_bank','split'])
write('split_manifest_v2.csv',manifest,fields)
write('unassigned_no_bank_pitch_v2.csv',excluded,fields)
for split in SPLITS:
    write(split+'_manifest_v2.csv',[r for r in manifest if r['split']==split and r['bank_included']=='True'],fields)
support=[]
for s in by_season:
    for split in SPLITS:
        gs=[g for g in assign if g['split']==split and g['season']==s]
        for c in ('FF','SL'):
            support.append({'split':split,'season':s,'pitch_class':c,'pitch_type_raw':'ST' if c=='SL' else 'FF','games':len(gs),'games_with_class':sum(int(g[c+'_bank'])>0 for g in gs),'bank_pitch_count':sum(int(g[c+'_bank']) for g in gs)})
write('season_pitch_support_v2.csv',support,['split','season','pitch_class','pitch_type_raw','games','games_with_class','bank_pitch_count'])
summary={}
for split in SPLITS:
    rr=[r for r in manifest if r['split']==split and r['bank_included']=='True']
    summary[split]={'games':sum(g['split']==split for g in assign),'pitches':len(rr),'classes':dict(collections.Counter(r['pitch_class'] for r in rr)),'seasons':sorted({r['season'] for r in rr}),'games_by_season':dict(sorted(collections.Counter(g['season'] for g in assign if g['split']==split).items()))}
assert sum(x['pitches'] for x in summary.values())==3232
info={'input_zip_sha256':sha(ZIP),'raw_manifest_sha256':sha(RAW),'seed':SEED,'candidates':CANDIDATES,'best_score':best_score,'eligibility':'bank_included=True; 182 games with at least one such pitch','unit':'game_pk','holdout_game_quota_each':target_holdout,'holdout_game_quota_by_season':quotas,'development':'train only','excluded_games_no_bank':len(games)-len(eligible),'unassigned_pitches_no_bank':len(excluded),'summary':summary}
(OUT/'split_summary_v2.json').write_text(json.dumps(info,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps(info,ensure_ascii=False,indent=2))
