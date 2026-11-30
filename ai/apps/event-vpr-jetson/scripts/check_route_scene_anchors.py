"""Cross-check event/GPS clock mapping with synchronized public consumer-video images."""
import argparse
import io
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
import struct
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import cv2
import numpy as np

from fetch_geo_windows import Bag, clock_us, field, parse_header, records
from fetch_route_windows import BAGS
from validate_route_representation import ROUTE, OUT, CACHE, OfflineCache

VIDEO = {
    'sunset2':('20200422_172431-sunset2_concat.mp4',895478679),
    'morning':('20200428_091154-morning_concat.mp4',1218201587),
}
MP4_CACHE=Path('/tmp/escal-mp4-anchors')
OFFSETS=(-2.0,-1.0,-0.5,0.0,0.5,1.0,2.0)


def fetch(source, size, start, stop):
    """Byte stop exclusive. Refuse full downloads or mismatched cached responses."""
    name=source.rsplit('/',1)[-1]
    cached=MP4_CACHE/f'{name}-{start}-{stop}.range'
    if cached.exists() and cached.stat().st_size==stop-start:
        return cached.read_bytes()
    if not 0 < stop-start <= 40_000_000: raise ValueError('Oversized MP4 range')
    for delay in (1,3,8):
        try:
            url=source+f'?download=1&start={start}&end={stop-1}'
            with urlopen(Request(url,headers={'Range':f'bytes={start}-{stop-1}'}),timeout=35) as r:
                if r.status!=206 or r.headers.get('Content-Range')!=f'bytes {start}-{stop-1}/{size}':raise ValueError('range response mismatch')
                data=r.read(stop-start+1)
            if len(data)!=stop-start:raise ValueError('truncated MP4 range')
            cached.write_bytes(data)
            return data
        except HTTPError as e:
            if e.code not in (429,500,502,503,504):raise
            time.sleep(max(delay,min(60,int(e.headers.get('retry-after','0')))))
    raise RuntimeError(f'Failed video range {name}:{start}-{stop}')


def atoms(buf):
    i=0
    while i+8<=len(buf):
        size,name=struct.unpack_from('>I4s',buf,i)
        if size==0:size=len(buf)-i
        if size<8 or i+size>len(buf):raise ValueError((name,size,len(buf),i))
        yield name,buf[i+8:i+size]
        i+=size


def parse_video_index(moov):
    for k,tr in atoms(moov):
        if k!=b'trak':continue
        ts=dict(atoms(tr));md=dict(atoms(ts[b'mdia']))
        if md[b'hdlr'][8:12]!=b'vide':continue
        tab=dict(atoms(dict(atoms(md[b'minf']))[b'stbl']))
        assert md[b'mdhd'][0]==0
        scale=struct.unpack_from('>I',md[b'mdhd'],12)[0]
        spans=np.frombuffer(tab[b'stts'][8:],'>u4').reshape(-1,2)
        dt=np.repeat(spans[:,1].astype(float),spans[:,0].astype(int))/scale
        stsz=tab[b'stsz']; unit,n=struct.unpack_from('>II',stsz,4)
        sizes=np.repeat(unit,n) if unit else np.frombuffer(stsz[12:],'>u4').astype(np.int64)
        stco=np.frombuffer(tab[b'stco'][8:],'>u4') if b'stco' in tab else np.frombuffer(tab[b'co64'][8:],'>u8')
        stsc=np.frombuffer(tab[b'stsc'][8:],'>u4').reshape(-1,3)
        keys=np.frombuffer(tab[b'stss'][8:],'>u4').astype(np.int64)-1
        pos=[]; i=0
        for j,chunk in enumerate(stco,1):
            ix=stsc[np.searchsorted(stsc[:,0],j,side='right')-1]
            o=int(chunk)
            for _ in range(int(ix[1])):
                pos.append(o);o+=int(sizes[i]);i+=1
        assert i==n==len(dt)
        decode_times=np.r_[0,np.cumsum(dt)]
        composition=np.zeros(n)
        if b'ctts' in tab:
            entries=np.frombuffer(tab[b'ctts'][8:],'>u4').reshape(-1,2)
            assert tab[b'ctts'][0]==0
            composition=np.repeat(entries[:,1].astype(float),entries[:,0].astype(int))/scale
        edit=0
        if b'edts' in ts:
            elst=dict(atoms(ts[b'edts']))[b'elst']
            assert elst[0]==0 and struct.unpack_from('>I',elst,4)[0]==1
            edit=struct.unpack_from('>i',elst,12)[0]/scale
        pts=decode_times[:-1]+composition-edit
        stsd=tab[b'stsd']; i=stsd.index(b'avcC')
        cfg=stsd[i+4:i-4+struct.unpack_from('>I',stsd,i-4)[0]]
        width=(cfg[4]&3)+1
        parameter_sets=[];o=6
        for _ in range(cfg[5]&31):
            ln=struct.unpack_from('>H',cfg,o)[0];o+=2;parameter_sets.append(cfg[o:o+ln]);o+=ln
        npps=cfg[o];o+=1
        for _ in range(npps):
            ln=struct.unpack_from('>H',cfg,o)[0];o+=2;parameter_sets.append(cfg[o:o+ln]);o+=ln
        return np.asarray(pos),sizes,keys,decode_times,len(stco),pts,width,parameter_sets
    raise ValueError('Missing video trak')


def consumer_sparse(label, targets):
    name,total=VIDEO[label]
    src=f'https://zenodo.org/records/4302805/files/{name}'
    first=fetch(src,total,0,128)
    offset=0
    while True:
        size,kind=struct.unpack_from('>I4s',first,offset)
        if kind==b'mdat':break
        offset+=size
    end_mdat=offset+size
    tail=fetch(src,total,end_mdat,total)
    moov=dict(atoms(tail))[b'moov']
    index=parse_video_index(moov)
    offsets,sizes,keys,stamps,nchunks,pts,width,parameter_sets=index
    ranges=[]
    for target in targets:
        begin=max(0,np.searchsorted(stamps,target+min(OFFSETS))-20)
        start=int(keys[max(0,np.searchsorted(keys,begin,side='right')-1)])
        stop=min(len(sizes)-1,np.searchsorted(stamps,target+max(OFFSETS))+20)
        ranges.append((int(offsets[start]),int(offsets[stop]+sizes[stop])))
    if sum(stop-start for start,stop in ranges)>110_000_000: raise ValueError('Per-traversal transfer cap exceeded')
    path=MP4_CACHE/name
    with path.open('wb') as f:
        f.truncate(total)
        f.seek(0);f.write(first);f.seek(end_mdat);f.write(tail)
        for start,stop in ranges:
            f.seek(start);f.write(fetch(src,total,start,stop))
    return path,index,dict(source=src,file_size=total,index_start=end_mdat,
                      media_range_bytes=sum(stop-start for start,stop in ranges),
                      media_ranges=ranges,video_sample_count=len(sizes),video_chunk_count=nchunks,
                      video_decode_duration_s=float(stamps[-1]))


def decode_region(video, index, targets):
    positions,sizes,keys,decode_times,_,pts,nal_width,psets=index
    ids=[int(np.argmin(np.abs(pts-target))) for target in targets]
    first=int(keys[np.searchsorted(keys,min(ids),side='right')-1])
    stop=min(len(sizes),max(ids)+15)
    presentation_order=sorted(range(first,stop),key=lambda j:pts[j])
    requested={j for j in ids}; pictures={}
    with TemporaryDirectory() as directory:
        es=Path(directory)/'gop.h264'
        with es.open('wb') as out, video.open('rb') as encoded:
            for param in psets: out.write(b'\0\0\0\1'+param)
            for i in range(first,stop):
                encoded.seek(int(positions[i]));buf=encoded.read(int(sizes[i]));o=0
                while o<len(buf):
                    ln=int.from_bytes(buf[o:o+nal_width],'big');o+=nal_width
                    if ln<=0 or o+ln>len(buf):raise ValueError(f'Invalid H264 NAL at sample {i}')
                    out.write(b'\0\0\0\1'+buf[o:o+ln]);o+=ln
        cap=cv2.VideoCapture(str(es),cv2.CAP_FFMPEG)
        if not cap.isOpened():raise ValueError('Could not open the selected raw GOP')
        for i in presentation_order:
            ok,image=cap.read()
            if not ok:break
            if i in requested:pictures[i]=image.copy()
            if len(pictures)==len(requested):break
        cap.release()
    if set(pictures)!=requested:raise ValueError('Failed to retrieve all requested video samples')
    return [(float(pts[j]),pictures[j]) for j in ids]


def ros_image(bag, window):
    raw=(CACHE/(bag.stem+'.idx')).read_bytes(); conn=None
    for h,d in records(io.BytesIO(raw)):
        if h.get('topic')==b'/dvs/image_raw':
            assert parse_header(d)['type']==b'sensor_msgs/Image'
            conn=h['conn'];break
    assert conn is not None
    pr=json.loads((ROUTE/'window_provenance'/(window['id']+'.json')).read_text())
    images=[]
    for i in range(pr['first_chunk'],pr['last_chunk']+1):
        source=(CACHE/f'{bag.stem}-{i}.chunk').read_bytes();outer=io.BytesIO(source);field(outer)
        for h,d in records(io.BytesIO(field(outer))):
            if h['op']!=b'\x02' or h['conn']!=conn:continue
            seq=struct.unpack_from('<I',d,0)[0]; stamp=clock_us(d[4:12]); p=16+struct.unpack_from('<I',d,12)[0]
            height,width,s=struct.unpack_from('<III',d,p); enc=d[p+12:p+12+s].decode();p+=12+s
            endian=d[p]; step,n=struct.unpack_from('<II',d,p+1);p+=9
            assert n==height*step and width==346 and height==260 and len(d[p:])==n
            pixels=np.frombuffer(d[p:],np.uint8).reshape(height,step)
            if enc=='mono8':image=pixels[:, :width]
            elif enc=='bgr8':image=cv2.cvtColor(pixels[:,:width*3].reshape(height,width,3),cv2.COLOR_BGR2GRAY)
            elif enc=='rgb8':image=cv2.cvtColor(pixels[:,:width*3].reshape(height,width,3),cv2.COLOR_RGB2GRAY)
            else:raise ValueError(enc)
            images.append((abs(stamp-window['mid_us']),dict(ros_image_stamp_us=stamp,bag_arrival_us=clock_us(h['time']),seq=seq,encoding=enc,chunk=i),image.copy()))
    if not images: raise ValueError(f'No APS frame for {window["id"]}')
    _,meta,img=min(images,key=lambda x:x[0])
    return meta,img


def keypoints(img,sift):
    img=cv2.createCLAHE(2.0,(8,8)).apply(img)
    return sift.detectAndCompute(img,None)


def agreement(aps_feats,target,sift):
    q,qd=aps_feats
    k,d=keypoints(target,sift)
    matched=cv2.BFMatcher(cv2.NORM_L2).knnMatch(qd,d,k=2)
    good=[a for pair in matched if len(pair)==2 for a,b in [pair] if a.distance<0.78*b.distance]
    if len(good)<4:return dict(tentative=len(good),inliers=0,aps_coverage=0.)
    src=np.float32([q[m.queryIdx].pt for m in good]);dst=np.float32([k[m.trainIdx].pt for m in good])
    _,inliers=cv2.findHomography(src,dst,cv2.RANSAC,3.0)
    valid=inliers.ravel()!=0 if inliers is not None else np.zeros(len(good),bool)
    area=cv2.contourArea(cv2.convexHull(src[valid]))/(346*260) if valid.sum()>=3 else 0.
    return dict(tentative=len(good),inliers=int(valid.sum()),aps_coverage=float(area))


def validate(label):
    bag=Bag(label,OfflineCache()); allw=json.loads((ROUTE/'selection.json').read_text())
    rows=[w for w in allw['windows'] if w['traversal']==label]
    origin=allw['traversals'][label]['event_clock_gps_origin_us']
    targets=[]; aps=[]
    for frac in (.15,.50,.85):
        w=rows[round(frac*(len(rows)-1))]
        meta,img=ros_image(bag,w)
        elapsed=(meta['ros_image_stamp_us']-origin)/1e6
        targets.append(elapsed);aps.append((w,meta,img))
    video,index,receipt=consumer_sparse(label,targets)
    cv2.setNumThreads(1);cv2.setRNGSeed(17)
    sift=cv2.SIFT_create(nfeatures=1800)
    results=[];crops=[]
    for sec,(w,meta,img) in zip(targets,aps):
        results_for_frame=[];row=[cv2.resize(img,(346,260))]
        inp=keypoints(img,sift)
        for delta,(pts,pic) in zip(OFFSETS,decode_region(video,index,[sec+d for d in OFFSETS])):
            if abs(pts-sec-delta)>0.1: raise ValueError(f'wrong decoded time {pts} for {sec}+{delta}')
            h,wid=pic.shape[:2];target=cv2.resize(cv2.cvtColor(pic,cv2.COLOR_BGR2GRAY),(560,round(560*h/wid)),interpolation=cv2.INTER_AREA)
            results_for_frame.append(dict(offset_s=delta,consumer_video_pts_s=pts,**agreement(inp,target,sift)))
            if delta in (-2,0,2):
                row.append(cv2.resize(target,(346,260)))
        strip=cv2.hconcat(row)
        for i,title in enumerate((w['id']+' DAVIS','consumer -2s','consumer mapped','consumer +2s')):
            cv2.putText(strip,title,(i*346+5,22),cv2.FONT_HERSHEY_SIMPLEX,.57,255,2,cv2.LINE_AA)
        crops.append(strip)
        results.append(dict(id=w['id'],traversal=label,mid_us=w['mid_us'],aps_to_midpoint_us=meta['ros_image_stamp_us']-w['mid_us'],
                            expected_consumer_video_s=sec,**meta,comparisons=results_for_frame))
        print(label,w['id'],[(x['offset_s'],x['inliers']) for x in results_for_frame],flush=True)
    cv2.imwrite(str(OUT/f'{label}_scene_anchors.jpg'),cv2.vconcat(crops))
    return dict(traversal=label,receipt=receipt,anchors=results)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--traversal',required=True,choices=list(VIDEO))
    label=parser.parse_args().traversal
    MP4_CACHE.mkdir(exist_ok=True);OUT.mkdir(parents=True,exist_ok=True)
    report=validate(label)
    report.update(method='Select 15/50/85% time-ranked frozen IDs before image matching. Nearest cached DAVIS APS image by ROS header timestamp; projected consumer PTS = (ROS header - authors video_beginning). SIFT 0.78 nearest-neighbor ratio test and 3 px RANSAC homography in consumer image coordinates (560 px wide), with APS inlier hull area fraction. Candidate offsets fixed at -2,-1,-0.5,0,+0.5,+1,+2 s. Counts are a relative scene-consistency diagnostic, not a calibrated timing error or absolute GPS accuracy.')
    (OUT/f'{label}_scene_validation.json').write_text(json.dumps(report,indent=2)+'\n')

if __name__=='__main__':main()
