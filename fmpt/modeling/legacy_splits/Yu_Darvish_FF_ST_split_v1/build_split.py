#!/usr/bin/env python3
"""Build the Darvish FF/ST season-held-out split from the supplied handoff ZIP."""
import collections
import csv
import hashlib
import io
import json
import os
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[4]
ZIP = Path(os.environ.get('FMPT_SPLIT_ARCHIVE', str(ROOT / 'data/darvish_pitch_list_for_split.zip')))
RAW = Path(os.environ.get('FMPT_RAW_MANIFEST', str(ROOT / 'data_extraction/timeseriesdataset/output/mlb_pitch_dataset_v2_yu_darvish_ff_st_fc_si_20261123/raw/manifest.csv')))
OUT = Path(__file__).resolve().parent
SEASONS = {'2016':'train','2017':'train','2018':'train','2019':'train','2020':'train','2021':'train','2022':'validation','2023':'test'}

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
assert len(raw_by_id)==len(raw)
assert len(pitches)==4061 and len(games)==183
for key in ('video_id','pitch_uid','play_id','video_asset_id'):
    assert all(r[key] for r in pitches) and len({r[key] for r in pitches})==len(pitches), key
assert len({r['game_pk'] for r in games})==len(games)
games_by_id={r['game_pk']:r for r in games}
counter=collections.Counter()
for r in pitches:
    assert r['video_id'] in raw_by_id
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
eligible={g['game_pk'] for g in games if int(g['FF_bank'])+int(g['SL_bank'])>0}
assert len(eligible)==182
assign=[]
for g in sorted(games,key=lambda x:(x['game_date'],x['game_pk'])):
    if g['game_pk'] in eligible:
        assert g['season'] in SEASONS and g['game_date'][:4]==g['season']
        assign.append({k:g[k] for k in ('game_pk','game_date','season','fps_class','FF_all','SL_all','FF_bank','SL_bank')} | {'split':SEASONS[g['season']]})
assignment={g['game_pk']:g['split'] for g in assign}
assert len(assignment)==182
fields=['pitch_uid','video_id','play_id','video_asset_id','game_pk','game_date','season','fps_class','pitch_type_raw','pitch_class','bank_included','bank_status','split']
manifest=[]; excluded=[]
for r in pitches:
    item={k:r[k] for k in fields if k!='split'}
    item['split']=assignment.get(r['game_pk'],'unassigned_no_bank_pitch')
    (manifest if r['game_pk'] in eligible else excluded).append(item)
manifest.sort(key=lambda r:(r['game_date'],r['game_pk'],r['video_id']))
write('game_assignment_v1.csv',assign,['game_pk','game_date','season','fps_class','FF_all','SL_all','FF_bank','SL_bank','split'])
write('split_manifest_v1.csv',manifest,fields)
write('unassigned_no_bank_pitch_v1.csv',excluded,fields)
for split in ('train','validation','test'):
    write(split+'_manifest_v1.csv',[r for r in manifest if r['split']==split and r['bank_included']=='True'],fields)
support=[]
for split in ('train','validation','test'):
    for season in sorted(s for s in SEASONS if SEASONS[s]==split):
        gs=[g for g in assign if g['split']==split and g['season']==season]
        for pc in ('FF','SL'):
            support.append({'split':split,'season':season,'pitch_class':pc,'pitch_type_raw':'ST' if pc=='SL' else 'FF','games':len(gs),'games_with_class':sum(int(g[pc+'_bank'])>0 for g in gs),'bank_pitch_count':sum(int(g[pc+'_bank']) for g in gs)})
write('season_pitch_support_v1.csv',support,['split','season','pitch_class','pitch_type_raw','games','games_with_class','bank_pitch_count'])
summary={}
for split in ('train','validation','test'):
    rr=[r for r in manifest if r['split']==split and r['bank_included']=='True']
    summary[split]={'games':sum(g['split']==split for g in assign),'pitches':len(rr),'classes':dict(collections.Counter(r['pitch_class'] for r in rr)),'seasons':sorted({r['season'] for r in rr}),'dates':[min(r['game_date'] for r in rr),max(r['game_date'] for r in rr)]}
assert sum(x['pitches'] for x in summary.values())==3232
info={'dataset':'Yu Darvish FF/ST; handoff SL class is sourced from raw ST','input_zip_sha256':sha(ZIP),'raw_manifest_sha256':sha(RAW),'eligibility':'bank_included=True; all 182 games with at least one such pitch','assignment':'chronological season holdout, train 2016-2021; validation 2022; test 2023','development':'train only','excluded_games_no_bank':len(games)-len(eligible),'unassigned_pitches_no_bank':len(excluded),'summary':summary}
(OUT/'split_summary_v1.json').write_text(json.dumps(info,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps(info,ensure_ascii=False,indent=2))
