"""Compare human-transcribed original video overlays to original RMC date/time and speed."""
from datetime import datetime, timedelta, timezone
from functools import reduce
from operator import xor
import hashlib
import json

import cv2
import numpy as np

from check_route_scene_anchors import OUT, ROUTE, VIDEO, consumer_sparse, decode_region
from select_route_eval import NMEA, coordinate, distance

# Direct reading of consumer_time_overlays.png (GPS has only 3 decimals; speed shown as integer km/h).
OVERLAYS = {
    'sunset2':[('r0046','2020-04-22T17:26:03',57,-27.512,152.917),
               ('r0156','2020-04-22T17:29:44',54,-27.506,152.935),
               ('r0266','2020-04-22T17:33:23',28,-27.500,152.914)],
    'morning':[('q0015','2020-04-28T09:16:10',54,-27.512,152.917),
               ('q0048','2020-04-28T09:19:51',24,-27.507,152.938),
               ('q0083','2020-04-28T09:23:47',39,-27.500,152.915)],
}
BRISBANE=timezone(timedelta(hours=10))

def read_fixes(label):
    fixes={}
    for line in NMEA[label].read_text().splitlines():
        if not line.startswith('$GPRMC,'):continue
        message,checksum=line[1:].split('*')
        if reduce(xor,message.encode(),0)!=int(checksum,16):raise ValueError('invalid RMC checksum')
        f=message.split(',')
        if f[2]!='A':continue
        stamp=datetime.strptime(f[9]+f[1],'%d%m%y%H%M%S.%f').replace(tzinfo=timezone.utc).astimezone(BRISBANE)
        fixes[stamp]=dict(local=stamp.isoformat(),lat=coordinate(f[3],f[4]),lon=coordinate(f[5],f[6]),
                          speed_kmh=float(f[7])*1.852)
    return fixes

def main():
    crops=[];anchors=[]
    cv2.setNumThreads(1)
    for label in VIDEO:
        fixes=read_fixes(label)
        scene=json.loads((OUT/(label+'_scene_validation.json')).read_text())['anchors']
        secs=[a['expected_consumer_video_s'] for a in scene]
        video,index,_=consumer_sparse(label,secs)
        for a,sec,(ident,observed,speed,lat,lon) in zip(scene,secs,OVERLAYS[label]):
            assert a['id']==ident
            pts,img=decode_region(video,index,[sec])[0]
            displayed=datetime.fromisoformat(observed).replace(tzinfo=BRISBANE)
            nominal=next(iter(fixes)) + timedelta(seconds=pts)
            nearest=min(fixes,key=lambda key:abs((key-nominal).total_seconds()))
            band=img[-64:]; header=np.zeros((38,img.shape[1],3),np.uint8)
            cv2.putText(header,f'{label} {ident} consumer PTS {pts:.3f}s', (8,25),cv2.FONT_HERSHEY_SIMPLEX,.8,(255,255,255),2,cv2.LINE_AA)
            crops.extend((header,band))
            local=[fixes[t] for t in fixes if abs((displayed-t).total_seconds())<=1]
            anchors.append(dict(id=ident,traversal=label,consumer_pts_s=pts,
                                selection_midpoint_us=a['mid_us'],davis_image_header_us=a['ros_image_stamp_us'],
                                video_overlay_local=displayed.isoformat(), nominal_rmc_clock_local=nominal.isoformat(),
                                displayed_minus_nominal_seconds=(displayed-nominal).total_seconds(),
                                video_overlay_speed_kmh=speed,video_overlay_lat=lat,video_overlay_lon=lon,
                                raw_rmc_at_displayed_clock_and_adjacent=local,raw_rmc_nearest_nominal=fixes[nearest],
                                rmc_ground_distance_between_nearest_nominal_and_displayed_clock_m=distance(fixes[nearest],fixes[displayed])))
    sheet=OUT/'consumer_time_overlays.png'
    cv2.imwrite(str(sheet),np.concatenate(crops,axis=0))
    result=dict(anchors=anchors,timezone='Australia/Brisbane, UTC+10 for both dates',
                method='At the actual MP4 presentation timestamp nearest the projection of each DAVIS image, read the original burned-in consumer-camera local clock, speed and GPS coordinates. Compare with original GPS first timestamp plus that PTS, independently of EventGeM predictions. Rows preserve adjacent RMC seconds for speed comparison.',
                interpretation='Coarse agreement in scenes supports route and approximate timing. The GPS files and recording are from the original dataset, not independent surveyed positions. Video overlay updates, camera clock and display latency, playback edits, and subsecond timing remain uncertain. Coordinates have only 3 decimals and speed is an integer. Sampled display-time differences cannot uniquely estimate a global optical-to-GPS correction. Distances are observed displacement between two candidate RMC clock readings, not measured GPS error.',
                montage=sheet.name,montage_sha256=hashlib.sha256(sheet.read_bytes()).hexdigest())
    (OUT/'gps_video_clock_evidence.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    for a in anchors:
        print(a['id'],a['displayed_minus_nominal_seconds'],a['rmc_ground_distance_between_nearest_nominal_and_displayed_clock_m'])

if __name__=='__main__':main()
