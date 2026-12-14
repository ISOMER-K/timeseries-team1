"""원본 SHA·native frame/PTS를 확인하고 이벤트 부근의 무수정 영상 크롭을 PNG로 정리한다."""
import argparse,csv,hashlib,html,io,json,zipfile
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont


def review_font(size):
    try:
        return ImageFont.truetype("arial.ttf", size)
    except OSError:
        return ImageFont.load_default(size=size)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--video-dir',type=Path,required=True)
    p.add_argument('--run-dir',type=Path,required=True)
    p.add_argument('--raw-zip',type=Path,required=True)
    p.add_argument('--review-sheet',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    a=p.parse_args();out=a.output_dir.resolve();run=a.run_dir.resolve()
    import av

    if out.exists():raise FileExistsError('기존 검토 자료를 보존합니다. 새 출력 폴더를 지정하세요.')
    def rows(path):return list(csv.DictReader(path.open(encoding='utf-8-sig')))
    review=rows(a.review_sheet);vids=sorted({r['video_id'] for r in review})
    metadata={r['video_id']:r for r in rows(run.parents[1]/'raw/manifest_ids.csv')}
    events={r['video_id']:r for r in rows(run/'s4_events.csv')}
    out.mkdir(parents=True);(out/'figures').mkdir();(out/'frames').mkdir()
    font=review_font(18);small=review_font(14)
    integrity=[];event_records=[];links=[]
    with zipfile.ZipFile(a.raw_zip) as archive:
        for vid in vids:
            r=metadata[vid];e=events[vid];video=a.video_dir/(vid+'.mp4')
            video_hash=hashlib.sha256(video.read_bytes()).hexdigest()
            if video_hash!=r['video_sha256']:raise ValueError(f'원본 영상 해시 불일치: {vid}')
            raw_bytes=archive.read('raw/keypoints/'+vid+'.npz')
            if hashlib.sha256(raw_bytes).hexdigest()!=r['raw_sha256']:raise ValueError(f'원본 관절 파일 해시 불일치: {vid}')
            with np.load(io.BytesIO(raw_bytes),allow_pickle=False) as z:
                raw_frame=z['frame_indices'];raw_time=z['timestamps_sec'];raw_pts=z['pts'];boxes=z['pitcher_boxes_xyxy']
                raw_lookup={int(f):i for i,f in enumerate(raw_frame)}
                raw_joints=z['keypoint_names'].tolist();raw_score=z['keypoint_scores']
                direct_events={q['event'] for q in review if q['video_id']==vid}|{'br'}
                windows={}
                for event in sorted(direct_events):
                    center=int(float(e[event+'_frame']))
                    offsets=[-6,-4,-2,0,2,4,6,8,10] if event=='br' else [-8,-6,-4,-2,0,2,4,6,8]
                    windows[event]=[center+d for d in offsets]
                wanted={f for w in windows.values() for f in w if f>=0}
                decoded={};pts=[];stream_info={}
                with av.open(str(video)) as c:
                    stream=c.streams.video[0]
                    stream_info={'declared_frames':stream.frames,'time_base':str(stream.time_base),'average_rate':str(stream.average_rate),
                                 'width':stream.width,'height':stream.height}
                    for index,frame in enumerate(c.decode(video=0)):
                        stamp=float(frame.pts*frame.time_base) if frame.pts is not None else np.nan
                        pts.append(stamp)
                        if index in wanted:decoded[index]=frame.to_image()
                count=len(pts)
                assert count==int(float(r['original_frame_count'])),(vid,count,r['original_frame_count'])
                assert (np.diff(pts)>0).all()
                assert np.allclose(np.array(pts)[raw_frame],raw_time,atol=1e-8,rtol=0),(vid,'raw/video PTS mismatch')
                integrity.append({'video_id':vid,'video_file':str(video.resolve()),'sha256':video_hash,'video_sha_matches':True,
                                  'raw_npz_sha_matches':True,'decoded_frames':count,'original_frames':r['original_frame_count'],
                                  'source_segment_start_frame':r['segment_start_frame'],'raw_extraction_frames':len(raw_frame),
                                  'all_raw_source_frame_timestamps_match_decoded_video':True,**stream_info})
                for event,window in windows.items():
                    center=int(float(e[event+'_frame']));native_time=pts[center]
                    assert abs(native_time-float(e['t_'+event]))<=.000051
                    bxs=np.array([boxes[raw_lookup[f]] for f in window if f in raw_lookup])
                    good=np.isfinite(bxs).all(axis=1)&(bxs[:,2]>bxs[:,0])&(bxs[:,3]>bxs[:,1])
                    bxs=bxs[good]
                    if len(bxs):crop=(max(0,int(bxs[:,0].min())-90),max(0,int(bxs[:,1].min())-65),
                                      min(stream_info['width'],int(bxs[:,2].max())+160),min(stream_info['height'],int(bxs[:,3].max())+75))
                    else:crop=(0,0,stream_info['width'],stream_info['height'])
                    # 크롭에 점·관절선·공 위치를 합성하지 않는다. 보이는 공과 추정 마커의 혼동을 피한다.
                    panel=Image.new('RGB',(1500,1515),'white');d=ImageDraw.Draw(panel)
                    d.text((15,10),f'{vid} | {event.upper()} detected frame {center}',font=font,fill='black')
                    d.text((15,36),'Original video crop | red border = detected frame | native PTS times | no pose overlay',font=small,fill='#444444')
                    for n,fi in enumerate(window):
                        x=(n%3)*500;y=65+(n//3)*480
                        if fi not in decoded:continue
                        image=decoded[fi].crop(crop);image.thumbnail((490,430),Image.Resampling.LANCZOS)
                        # 확대·재표집은 표시용이며 원본 파일은 바꾸지 않는다.
                        panel.paste(image,(x+(500-image.width)//2,y+35))
                        if fi==center:d.rectangle((x+2,y+2,x+497,y+474),outline='#bd283a',width=4)
                        d.text((x+10,y+5),f'Frame {fi} | {pts[fi]:.4f}s | {(pts[fi]-native_time)*1000:+.1f}ms',font=small,fill='black')
                        decoded[fi].save(out/'frames'/f'{vid}_{fi:05d}.png')
                    name=f'{vid}_{event}_contact.png';panel.save(out/'figures'/name)
                    brj=raw_joints.index('right_wrist') if 'right_wrist' in raw_joints else 10
                    event_records.append({'video_id':vid,'event':event,'detected_original_frame':center,
                                          'decoded_pts_sec':native_time,'recorded_timestamp_sec':float(e['t_'+event]),
                                          'raw_right_wrist_score_at_frame':float(raw_score[raw_lookup[center],brj]),
                                          'contact_sheet':'figures/'+name,'crop_box':json.dumps(crop),
                                          'manual_review_status':'not_yet_adjudicated'})
                    links.append((vid,event,video.resolve().as_uri(),'figures/'+name,native_time))
            print(f'{vid}: source SHA/raw SHA/frame PTS checks passed; {count} decoded frames',flush=True)
    for name,data in [('source_integrity.csv',integrity),('event_review_index.csv',event_records)]:
        with (out/name).open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    esc=html.escape
    body=''.join(f'<section><h2>{esc(v)} — {esc(e.upper())}</h2><p><a href="{esc(uri,quote=True)}#t={max(0,t-.4):.3f}" target="_blank">원본 영상 열기</a> · 검출 PTS {t:.4f}초</p><img src="{esc(sheet,quote=True)}" style="max-width:100%"></section>' for v,e,uri,sheet,t in links)
    (out/'index.html').write_text('<!doctype html><html lang="ko"><meta charset="utf-8"><title>Cole 이벤트 원본 영상 대조</title><style>body{font:16px/1.5 system-ui;max-width:1500px;margin:25px auto}section{border-top:1px solid #aaa;margin-top:30px}h2{font-size:18px}</style><h1>Cole 이벤트 원본 프레임 검토</h1><p>SHA256과 native frame/PTS가 일치하는 원본입니다. 빨간 테두리는 기존 검출값이지 수동 정답이 아닙니다. 영상은 복사·변경하지 않고 사용자가 둔 파일을 연결합니다. 시각이 실제 재생 시작 이후 경과시간과 다를 수 있으므로 프레임표시의 native PTS를 기준으로 확인합니다.</p>'+body+'</html>',encoding='utf-8')
    summary={'videos':len(vids),'all_video_and_raw_sha_match':True,'all_raw_native_frames_PTS_match':True,
             'event_contact_sheets':len(event_records),'manual_ground_truth_completed':False,'av_version':av.__version__,
             'video_dir':str(a.video_dir.resolve()),'run_dir':str(run),'raw_zip':str(a.raw_zip.resolve()),
             'source_script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (out/'preparation_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
