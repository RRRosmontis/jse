
from datetime import datetime,timedelta
import xml.etree.ElementTree as ET
import math,re
def text(e,path):return e.findtext('/'.join('{*}'+x for x in path.split('/')))
def date(s):return datetime.fromisoformat(s.replace('Z','+00:00'))
def read_xml(path):
 root=ET.parse(path).getroot()
 if root.tag.split('}')[-1]=='Acknowledgement_MarketDocument':raise ValueError(f'No data/error acknowledgement: {path.name}')
 rows=[]
 for s in root.findall('{*}TimeSeries'):
  role='generation' if text(s,'inBiddingZone_Domain.mRID') else ('consumption' if text(s,'outBiddingZone_Domain.mRID') else 'flow')
  code=text(s,'MktPSRType/psrType') or 'FLOW';curve=text(s,'curveType')
  assert curve in ('A01','A03') and text(s,'quantity_Measure_Unit.name')=='MAW'
  vals={}
  for p in s.findall('{*}Period'):
   a,b=date(text(p,'timeInterval/start')),date(text(p,'timeInterval/end'))
   match=re.fullmatch(r'PT(15|30|60)M',text(p,'resolution') or '')
   if not match:raise ValueError('Unsupported resolution: review rather than assume hourly.')
   step=int(match[1]);n=(b-a).total_seconds()/(step*60);assert n==int(n)
   points=[(int(text(q,'position')),float(text(q,'quantity'))) for q in p.findall('{*}Point')]
   assert [p[0] for p in points]==sorted(set(p[0] for p in points))
   for j,(pos,value) in enumerate(points):
    assert 1<=pos<=n and math.isfinite(value)
    stop=(points[j+1][0] if j+1<len(points) else int(n)+1) if curve=='A03' else pos+1
    for k in range(pos,stop):
     ts=a+timedelta(minutes=step*(k-1));v=(value,step)
     if ts in vals and vals[ts]!=v:raise ValueError('Conflicting native interval; revision selection required.')
     vals[ts]=v
  meta={c.tag.split('}')[-1]:c.text for c in s if len(c)==0}
  rows.append((role,code,vals,meta))
 return rows
def hourly(native):
 buckets={}
 for ts,(value,minutes) in native.items():
  assert ts.second==0 and ts.microsecond==0
  remaining=minutes;now=ts
  while remaining:
   hour=now.replace(minute=0);duration=min(remaining,60-now.minute)
   occupied=buckets.setdefault(hour,{})
   for minute in range(now.minute,now.minute+duration):
    if minute in occupied:raise ValueError('Overlapping intervals; cannot silently sum.')
    occupied[minute]=value
   remaining-=duration;now+=timedelta(minutes=duration)
 return {ts:sum(minutes.values())/60 for ts,minutes in buckets.items() if len(minutes)==60}
