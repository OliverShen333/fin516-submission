"""Build fee research deliverables from explicitly inspected public sources.
Only creates new files; refuses to overwrite any existing deliverable.
"""
from stage_io import frame as _atomic_frame, text as _atomic_text, exclusive_file
from pathlib import Path
from decimal import Decimal as D
import csv,json,random,hashlib,re
import sys
PACKAGE=next(p for p in Path(__file__).resolve().parents if (p/'config.py').is_file())
sys.path.insert(0,str(PACKAGE))
import config
SPEC=json.loads((Path(__file__).parent/'inputs/fee_specification_v1.json').read_text())
P=config.RESULTS_DIR/'2026-12-04_binance_fees'
P.mkdir(parents=True,exist_ok=True)
(P/'evidence').mkdir(parents=True,exist_ok=True)
(P/'tables').mkdir(parents=True,exist_ok=True)
import shutil
EVIDENCE=Path(__file__).parent/'inputs/fee_evidence_v1'
evidence_inputs=[]
for evidence_path in sorted(EVIDENCE.glob('*.txt')):
 assert evidence_path.stat().st_size>0, evidence_path
 destination=P/'evidence'/evidence_path.name
 _atomic_text(destination,evidence_path.read_text())
 evidence_inputs.append(dict(path='evidence/'+evidence_path.name,sha256=hashlib.sha256(destination.read_bytes()).hexdigest()))
_atomic_text(P/'evidence/input_manifest.json',json.dumps(dict(specification_sha256=hashlib.sha256((Path(__file__).parent/'inputs/fee_specification_v1.json').read_bytes()).hexdigest(),inputs=evidence_inputs,extract_metadata_sha256=hashlib.sha256((EVIDENCE/'extract_metadata.json').read_bytes()).hexdigest()),indent=2))
READ='2026-12-03'
S={}
def src(key,title,url,quote,archive='UNKNOWN',evidence='web reader',note=''):
 assert len(quote.split())<=25
 S[key]=dict(id=key,title=title,url=url,archive_url=archive,quote=quote,read_date=READ,evidence=evidence,note=note)
def ann(k,title,aid,q,lang='en',note=''):
 src(k,title,f'https://www.binance.com/{lang}/support/announcement/detail/{aid}',q,note=note)
src('A0','Spot fee schedule, archived 2019-12-11','https://www.binance.com/en/fee/schedule','Maker / Taker BNB 25% off','https://web.archive.org/web/20191211100242id_/https://www.binance.com/en/fee/schedule','evidence/schedule_20191211.txt')
src('A1','Spot fee schedule, archived 2020-01-04','https://www.binance.com/en/fee/schedule','Maker / Taker BNB 25% off','https://web.archive.org/web/20200104084532id_/https://www.binance.com/en/fee/schedule','evidence/schedule_20200104.txt')
src('A2','Spot fee schedule, archived 2020-11-06','https://www.binance.com/en/fee/trading','Maker / Taker BNB 25% off','https://web.archive.org/web/20201106001704id_/https://www.binance.com/en/fee/trading','evidence/spot_20201106.txt')
src('A3','Spot fee schedule, archived 2021-11-03','https://www.binance.com/en/fee/trading','Maker / Taker BNB 25% off','https://web.archive.org/web/20211103151428id_/https://www.binance.com/en/fee/trading','evidence/spot_20211103.txt')
ann('F19','Futures fee update effective 2019-12-20','360037673592','Updated Binance Futures Fee Structure')
ann('V21','VIP program upgrade effective 2021-12-21','88ee9834fef947de96e01b77e888414e','Updated VIP structure:')
ann('V22','VIP4+ receive VIP9 spot fees','40669f3da342426c87b083b659673316','Validity Period: 2022-06-01 08:00 AM (UTC) until further notice')
ann('Z22','Zero-fee BTC spot launch','10435147c55d4a40b64fcbf43cb46329','All users will enjoy zero maker and taker fees for all 13 BTC spot trading pairs.')
ann('Z23','BTCUSDT zero-fee termination','be13a645cca643d28eab5b9b34f2dc36','Validity Period: 2023-03-22 00:00 (UTC) until further notice',lang='es',note='Official announcement served through locale es; updated 2023-11-22; BTCUSDT termination unchanged.')
ann('V23','VIP3+ 40% spot fee reduction','28356ec3f2e241eeb8aa0d9c5c524df5','At any point between 2023-06-29 02:00 (UTC) and 2023-06-29 06:00 (UTC)')
ann('V24','VIP3-9 spot fee update','024a848244a84511a70e6e6f60ba4c85','before 2024-10-14 06:00 (UTC).',note='Announcement published 2024-10-07; exact account switch time UNKNOWN.')
src('FA20','USD-M fee snapshot 2020-10-03','https://www.binance.com/en/fee/futureFee','Maker/Taker BNB BNB 10% off','https://web.archive.org/web/20201003083922id_/https://www.binance.com/en/fee/futureFee','evidence/futures_20201003.txt')
src('FA23','USD-M fee snapshot 2023-05-31','https://www.binance.com/en/fee/futureFee','USDT Maker / Taker USDT Maker/Taker BNB 10% off','https://web.archive.org/web/20230531224744id_/https://www.binance.com/en/fee/futureFee','evidence/futures_20230531.txt')
src('FAQ24','Futures calculation FAQ snapshot 2024-02-20','https://www.binance.com/en/support/faq/binance-futures-fee-structure-fee-calculations-360033544231','regular user\'s maker commission: 0.02%; taker commission: 0.05%','https://web.archive.org/web/20240220064115id_/https://www.binance.com/en/support/faq/binance-futures-fee-structure-fee-calculations-360033544231','evidence/new_faq_20240220.txt',note='Quote is from USD-M section. Calculation example, not a complete tier schedule.')
src('FAQ24D','Futures calculation FAQ snapshot 2024-12-05','https://www.binance.com/en/support/faq/binance-futures-fee-structure-fee-calculations-360033544231','regular user\'s maker commission: 0.02%; taker commission: 0.05%','https://web.archive.org/web/20241205112302id_/https://www.binance.com/en/support/faq/binance-futures-fee-structure-fee-calculations-360033544231','evidence/new_faq_20241205.txt')
ann('B19','25% BNB spot discount retained 2019-2020','360030778631','the trading fee discount will remain at 25%')
ann('B21','25% BNB spot discount retained to 2022','2af5831727164545b8a2c665fae8bc04','The 25% discount will now be valid through 2022-07-13 at 23:59:59 (UTC).')
ann('B22','25% BNB spot discount retained until further notice','844f0bae047d4be4903303cb743734e1','The 25% discount will now be valid until further notice.',note='Current official text differs from older secondary copies ending 2023-07-13; original revision date UNKNOWN.')
ann('SM20','Spot market maker rebates introduced','777646dadd8846dab8a84ce32c9b7cc4','Market Maker fees are assigned based on the score rankings.')
ann('FM20','Futures market maker negative fees','360039449551','Negative maker fees for selected market making pairs')
ann('SM22','Spot LP upgrade 2022','0a24d83ea978466a9525c603e89368ce','The maker fees rebates will be updated at: 2022-03-01 00:00 (UTC)')
ann('FM22M','USD-M LP upgrade March 2022','9ad4e7c30713433f9ebd355567f0d60c','The maker fee rebates will be updated on: 2022-03-15 04:00 (UTC)')
ann('FM22A','USD-M LP upgrade August 2022','5d3a662d3ace4132a95e77f6ab0f5422','the maker fee rebates will be updated on 2022-08-02 04:00 (UTC).')
ann('FM23P','Postponed April 3 upgrade','c50d545525b04592aec0b14536a790fa','This upgrade has been postponed until further notice.')
ann('FM23','Actual April 4 USD-M LP upgrade','01007356e6514df3811b0c80ab8c83bf','The maker fee rebates will be updated on: 2023-04-04 04:00 (UTC).')
ann('FM24J','January 2024 USD-M LP upgrade','f5d3200b65104308b8349cee59a2296e','With effect from 2024-01-03 12:30 (UTC)')
ann('FM24U','June 2024 USD-M LP upgrade','fefc6aa25e0947e2bf745c1c56bea13e','Maker fee rebates will be updated at approximately 2024-06-11 12:00 (UTC)')
ann('SM24','Spot LP threshold and rebate update','6311b67d26804bf48c5d62f5beb91202','The new Maker Fee (Rebate) ratio change will take effect from 2024-09-17 00:00 UTC.',lang='en-IA')
ann('FM25M','March 2025 USD-M LP promotion','1b1ce5a98e91435aac13d078fe1a94ed','from approximately 2025-03-11 04:00 (UTC) to 2025-06-09 23:59 (UTC)')
ann('FM25N','November 2025 USD-M LP upgrade','cde392fe431a4045a951d40d7498abbc','from approximately 2025-11-11 04:00 (UTC) to 2026-02-02 23:59 (UTC)')
ann('TK24','Futures taker discount program 2024','0342dcd0f85044a59bd545bfe6508092','The taker fee discounts are applied on top of the BNB fee discount and VIP tier rates.')
ann('TK25','Futures taker discount program 2025','bec831262e4b4a49b021e6f4030921be','The new Taker Fee Discounts will take effect starting from approximately 2025-08-12 07:00 (UTC)')
ann('FUND25','Funding interval adjustment mechanism 2025','3243c81a35bd4f0c86a37315c3dc96cc','Effective from 2025-05-02 08:00 (UTC)',lang='en-TR',note='Examples dated April 22 precede effective date; examples are hypothetical, not historical BTC events.')
src('FUND20','Funding FAQ archived text','https://www.binance.com/en/support/faq/360033525031','Funding occurs every 8 hours at 00:00 UTC; 08:00 UTC and 16:00 UTC.',evidence='evidence/funding_faq_2020.txt',note='Archive timestamp unresolved from prior worker files; local content inspected, historical snapshot URL UNKNOWN.')
ann('TUSD','BTC/TUSD taker zero-fee ends 2023-09-07','9f438c4249ff45deb34cb9f727f99f83','effective from 2023-09-07 00:00 (UTC).')
ann('FDUSD','BTC/FDUSD zero-fee begins','0e4155610e6f4e8bbaaa332545dc43a2','From 2023-08-04 08:00 (UTC) until further notice')
ann('ALT25','Altcoin LiquidityBoost launch, BTCUSDT outside listed pairs','a3df928f353c4893907a26544cd33d99','The qualification period for this new program will commence from 2025-06-09 00:00 (UTC).')
src('LIVE','Current spot fee page, context only','https://www.binance.com/en/fee/trading','Maker / Taker',note='Read in 2026; excluded from historical tier calibration.')
COLUMNS='date_from,date_to,venue,pair_scope,tier,maker_pct,taker_pct,maker_bp,taker_bp,bnb_discount_pct,conditions,source_url,archive_url,quote,confidence,notes'.split(',')
rows=[]
def fmt(v):
 if v=='UNKNOWN':return v
 return format(D(str(v)).normalize(),'f')
def row(start,end,venue,tier,m,t,discount,cond,key,notes='',confidence='high',scope='BTCUSDT'):
 s=S[key]; rid=f'F{len(rows)+1:04d}'
 rows.append(dict(zip(COLUMNS,[start,end,venue,scope,tier,fmt(m),fmt(t),fmt(D(str(m))*100) if m!='UNKNOWN' else m,fmt(D(str(t))*100) if t!='UNKNOWN' else t,str(discount),cond,s['url'],s['archive_url'],s['quote'],confidence,f'{rid}; source_id={key}; read_date={READ}; '+notes])))
 return rid
oldspot=SPEC['oldspot']
oldfut=SPEC['oldfut']
newspot=SPEC['newspot']
lastspot=SPEC['lastspot']
oldbnb=SPEC['oldbnb']
newbnb=SPEC['newbnb']
spotbtc=SPEC['spotbtc']
futbtc=SPEC['futbtc']
spot21=SPEC['spot21']
fut21=SPEC['fut21']
spot23=SPEC['spot23']
spot24=SPEC['spot24']
def conditions(i,vol,bnb,unit):
 if i==0:return f'Regular/VIP0; no VIP minimum; volume qualification comparator in source; BNB pay opt-in required for discount; volume_unit={unit}'
 return f'30D volume >= {int(vol[i])} {unit} AND BNB >= {bnb[i]}; alternate spot/futures VIP pathway may qualify; BNB pay opt-in required for discount'
def block(start,end,venue,rates,vol,bnb,unit,key,note='',conf='high'):
 out={}
 for i,(m,t) in enumerate(rates):
  out[i]=row(start,end,venue,f'VIP{i}',m,t,25 if venue=='spot' else 10,conditions(i,vol,bnb,unit),key,note,conf)
 return out
START='2020-01-01T00:00:00Z'; END='2026-01-01T00:00:00Z'
d21='2021-12-21T06:00:00Z'; d22='2022-06-01T08:00:00Z'
zs='2022-07-08T14:00:00Z'; ze='2023-03-22T00:00:00Z'
v23a='2023-06-29T02:00:00Z'; v23b='2023-06-29T06:00:00Z'
v24a='2024-10-07T09:00:00Z'; v24b='2024-10-14T06:00:00Z'
base0=block(START,d21,'spot',oldspot,spotbtc,oldbnb,'BTC','A0','Reconstruction: same table observed 2019-12-11, 2020-01-04, 2020-11-06, 2021-11-03; exact start/continuous validity UNVERIFIED_TIME; use as sensitivity assumption.','low')
base21=block(d21,d22,'spot',oldspot,spot21,newbnb,'BUSD','V21','Published regime; carried forward to next documented event.')
promo=oldspot[:4]+[('.02','.04')]*6
base22=block(d22,zs,'spot',promo,spot21,newbnb,'BUSD','V22','VIP4+ promotion requires genuine volume/BNB qualification; voucher-only upgrades excluded.')
zero={}
for i in range(10):
 zero[i]=row(zs,ze,'spot',f'VIP{i}',0,0,0,'All users; fee/rebate/BNB adjustments excluded; BTC pair volume excluded from VIP and LP volume.','Z22','End source Z23; interval end exclusive. Underlying VIP qualification can use other eligible pairs.')
postzero=block(ze,v23a,'spot',promo,spot21,newbnb,'BUSD','V22','BTCUSDT fee restoration per Z23; VIP4+ promotion until V23 switch. Thresholds anchored V22; later threshold-change date UNKNOWN.')
transition={}
for i in range(10):
 vals=oldspot[i] if i<3 else ('UNKNOWN','UNKNOWN')
 transition[i]=row(v23a,v23b,'spot',f'VIP{i}',*vals,25,'Individual account switch occurs within this four-hour window.','V23','Old and new candidate rates available from adjacent regimes.','high' if i<3 else 'UNKNOWN')
post23=block(v23b,v24a,'spot',newspot,spot23,newbnb,'BUSD equivalent','V23','40% VIP3+ reduction already embedded in gross rates; additional BNB 25% multiplies by 0.75.')
for i in range(10):
 vals=newspot[i] if i<3 else ('UNKNOWN','UNKNOWN')
 row(v24a,v24b,'spot',f'VIP{i}',*vals,25,'Announcement gives completion deadline; actual account switch time UNKNOWN.','V24','Conservative transition uncertainty from publication to deadline.','high' if i<3 else 'UNKNOWN')
post24=block(v24b,END,'spot',lastspot,spot24,newbnb,'USD equivalent','V24','Known completion deadline; carried forward to research endpoint as stated schedule assumption; exact intervening account history UNKNOWN.')
fut0=block(START,d21,'usdm_perp',oldfut,futbtc,oldbnb,'BTC','F19','Effective 2019-12-20; matched 2020-10-03 snapshot FA20; carried forward to V21.')
fut1=block(d21,'2023-06-01T00:00:00Z','usdm_perp',oldfut,fut21,newbnb,'BUSD','V21','Same rates confirmed in FA23 through 2023-05-31 22:47:44; daily June 1 cutoff is a coverage boundary, not a known fee change.')
for i in range(10):
 row('2023-06-01T00:00:00Z','2024-01-01T00:00:00Z','usdm_perp',f'VIP{i}','UNKNOWN','UNKNOWN','UNKNOWN','Complete contemporaneous table/change date unresolved.','FA23','Last known full table May31; later retail FAQ shows 0.02/0.05 by Feb20 2024; exact change date UNKNOWN.','UNKNOWN')
for year in (2024,2025):
 for i in range(10):
  row(f'{year}-01-01T00:00:00Z',f'{year+1}-01-01T00:00:00Z','usdm_perp',f'VIP{i}','UNKNOWN','UNKNOWN','UNKNOWN','Historical complete VIP rates/thresholds and within-year continuity unresolved.','FAQ24' if year==2024 else 'FAQ24D','Retail point observations in separate OBS rows; use these only as explicitly labelled scenario anchors.','UNKNOWN')
obs1=row('2024-02-20T06:41:15Z','2024-02-20T06:41:16Z','usdm_perp','VIP0_OBS','.02','.05',10,'Point observation from USD-M BTCUSDT calculation example; no VIP qualification minimum.','FAQ24','One-second interval encodes archived observation only, not fee-change time.')
obs2=row('2024-12-05T11:23:02Z','2024-12-05T11:23:03Z','usdm_perp','VIP0_OBS','.02','.05',10,'Point observation from USD-M BTCUSDT calculation example; no VIP qualification minimum.','FAQ24D','One-second interval encodes archived observation only; 2025 extrapolation is an assumption.')
programs=[]
def mm(key,venue,start,end,makers,shares,note='',qualification='UNKNOWN'):
 for j,(m,share) in enumerate(zip(makers,shares),1):
  tier=f'LP_{key}_T{j}'
  cond=f'Weekly maker share >= {share}%; '+qualification
  fid=row(start,end,venue,tier,m,'UNKNOWN','UNKNOWN',cond,key,'LP rebate replaces maker rate; VIP taker rate selected separately; BNB-on-negative-fee stacking UNKNOWN. '+note)
  s=S[key]
  programs.append(dict(program_id=f'M{len(programs)+1:03d}',venue=venue,pair_scope='BTCUSDT within eligible spot/USDT-M scope',announcement_date='UNKNOWN',qualification_from='UNKNOWN',rebate_from=start,rebate_to=end,tier=tier,maker_pct=fmt(m),maker_bp=fmt(D(str(m))*100),taker_rule='Standard VIP taker; numeric value selected from fee_schedule by VIP/date',requirements=cond,source_url=s['url'],archive_url=s['archive_url'],quote=s['quote'],read_date=READ,confidence='high',notes=f'fee_row={fid}; '+note))
# Explicit documented rebate periods; zero BTCUSDT override takes precedence.
mm('SM22','spot','2022-03-01T00:00:00Z',zs,['0','-.004','-.006','-.010'],['.05','.15','.50','2.00'],'Pre-zero-fee period; continuation after initial programme inferred.', 'Automatic weekly qualification; manual trial requires >20m BUSD spot volume and yields Tier1 only.')
mm('SM22','spot',ze,'2024-09-09T00:00:00Z',['0','-.004','-.006','-.010'],['.05','.15','.50','2.00'],'Rebates resume at ze per Z23; unchanged numeric table reconstructed to SM24.', 'Automatic weekly qualification; trial Tier1.')
mm('SM24','spot','2024-09-09T00:00:00Z','2024-09-17T00:00:00Z',['0','-.004','-.006','-.010'],['.05','.15','.50','1.00'],'Qualifications change Sep9; top rebate changes Sep17.', 'Tier1 alternative weekly maker volume >=25m USD; four-week trial Tier1.')
mm('SM24','spot','2024-09-17T00:00:00Z',END,['0','-.004','-.006','-.008'],['.05','.15','.50','1.00'],'Carry-forward of documented programme to endpoint is conditional.', 'Tier1 alternative weekly maker volume >=25m USD; four-week trial Tier1.')
mm('FM22M','usdm_perp','2022-03-15T04:00:00Z','2022-08-02T04:00:00Z',['-.001','-.002','-.003'],['.35','.50','2.00'],'13 selected USDT-M pairs have separate terms; BTC inclusion in that separate list UNKNOWN; use standard USDT-M rates.', 'Alternative quoting rank top50-75/top25-50/top25%; >=100m BUSD external futures volume for trial; trial Tier3.')
mm('FM22A','usdm_perp','2022-08-02T04:00:00Z','2023-04-04T04:00:00Z',['-.001','-.002','-.003','-.004','-.005'],['.05','.10','.50','1.00','2.50'],'Qualification starts Jul25; rebates Aug2; standard USDT-M programme.', 'Alternative quoting ranks top60-75/top40-60/top25-40/top10-25/top10%; trial Tier3.')
mm('FM23','usdm_perp','2023-04-04T04:00:00Z','2024-01-03T12:30:00Z',['-.001','-.002','-.003','-.004','-.005'],['.04','.08','.20','.60','1.50'],'Supersedes postponed April3 proposal; calculations start Mar27.', 'Alternative quoting rank; >=100m BUSD futures or >=20m BUSD spot over30D; trial Tier3 for3weeks.')
mm('FM24J','usdm_perp','2024-01-03T12:30:00Z','2024-06-11T12:00:00Z',['-.003','-.004','-.005'],['.20','.60','1.50'],'USDC promotional 0.008% rebate excluded from BTCUSDT.', 'Whole market maker share OR share excludingBTC/ETH OR quoting rank; trial Tier1 for3weeks.')
mm('FM24U','usdm_perp','2024-06-11T12:00:00Z','2025-03-11T04:00:00Z',['-.003','-.004','-.005'],['.20','.60','1.50'],'Qualification change Jun3, fee update Jun11; conditional carry-forward.', 'Whole market maker share OR share excludingBTC/ETH; quoting rank removed; trial Tier1.')
mm('FM25M','usdm_perp','2025-03-11T04:00:00Z','2025-06-10T00:00:00Z',['-.001','-.003','-.004','-.005'],['.10','.20','.60','1.50'],'Approximate start; qualification promotion Mar3-Jun1; rebate window through Jun9 23:59 UTC; seconds after displayed minute unresolved.', 'Whole market maker share OR share excludingBTC/ETH; >=100m USD futures OR >=20m USD spot30D; trial Tier2 for4weeks.')
mm('FM25N','usdm_perp','2025-11-11T04:00:00Z',END,['-.001','-.003','-.004','-.005'],['.10','.20','.60','1.50'],'Approximate start; qualification starts Nov3; actual review schedule weekly.', 'Whole share OR excludingBTC/ETH share (Tier1 .05%) OR BTC/ETH share; trial Tier2 for4weeks.')
for k,venue in [('SM20','spot'),('FM20','usdm_perp')]:
 s=S[k]
 programs.append(dict(program_id=f'M{len(programs)+1:03d}',venue=venue,pair_scope='Selected market making pair list; historical BTCUSDT membership UNKNOWN',announcement_date='2020-07-22' if k=='SM20' else '2020-02-03',qualification_from='UNKNOWN',rebate_from='UNKNOWN',rebate_to='UNKNOWN',tier='UNKNOWN',maker_pct='UNKNOWN',maker_bp='UNKNOWN',taker_rule='UNKNOWN',requirements='Application with >1000BTC30D volume and quality strategies; composite weekly score',source_url=s['url'],archive_url=s['archive_url'],quote=s['quote'],read_date=READ,confidence='UNKNOWN',notes='Existence verified; numeric rebate and date/pair specificity UNKNOWN.'))
def csvnew(name,data,cols):
 with exclusive_file(P/'tables'/name,newline='') as f:
  w=csv.DictWriter(f,fieldnames=cols);w.writeheader();w.writerows(data)
# stable ID retained in notes; globally chronological order as requested
rows.sort(key=lambda x:(x['date_from'],x['venue'],x['tier']))
csvnew('fee_schedule.csv',rows,COLUMNS)
for program in programs:
 match=re.match(r'LP_(.+)_T',program['tier'])
 if match and match[1] in SPEC['program_dates']:
  program['announcement_date'],program['qualification_from']=SPEC['program_dates'][match[1]]
csvnew('market_maker_programs.csv',programs,list(programs[0]))
windows=[]
def window(scope,start,end,key,cond,confidence='high'):
 s=S[key];windows.append(dict(venue='spot',pair_scope=scope,start=start,end=end,conditions=cond,announcement_url=s['url'],archive_url=s['archive_url'],confidence=confidence))
window('BTCUSDT',zs,ze,'Z22','All users; maker=0 and taker=0; end confirmed by Z23; volume excluded fromVIP/LP; BNB discounts and rebates suspended. Observed date-only window starts14h early if treated as00:00; last full UTC day2023-03-21 matches exclusive endMar22.')
window('BTC/AUD;BTC/BIDR;BTC/BRL;BTC/BUSD;BTC/EUR;BTC/GBP;BTC/RUB;BTC/TRY;BTC/TUSD;BTC/UAH;BTC/USDC;BTC/USDP;BTC/USDT',zs,'UNKNOWN','Z22','Original announced13-pair launch scope; individual delistings and later pair-specific changes apply; this row establishes launch, not simultaneous continuous availability. BTCUSDT end in preceding row.')
window('BTC/TUSD','2023-03-22T00:00:00Z','2023-09-07T00:00:00Z','TUSD','Spot maker/taker=0 continuation; BTCUSDT outside scope; September7 restores standard taker and keeps zero maker. Start corroborated by updated Z22; Linked announcement detail currently redirects, search-index source consulted.','low')
window('BTC/FDUSD','2023-08-04T08:00:00Z','UNKNOWN','FDUSD','Spot/margin maker/taker=0; published untilfurthernotice; actual termination through2025 UNKNOWN; BTCUSDT outside scope.')
csvnew('zero_fee_windows.csv',windows,list(windows[0]))
with exclusive_file(P/'evidence'/'source_registry.json') as f:json.dump(S,f,indent=2,ensure_ascii=False)
# Rate/source coverage and scenario selections.
def rid(r):return r['notes'].split(';')[0]
def pick(ids,i):return next(r for r in rows if rid(r)==ids[i])
def pairvalue(r):return (r['maker_bp'],r['taker_bp']) if r else ('UNKNOWN','UNKNOWN')
periods=[
('2020-01-01 to 2021-12-21 06:00',base0,fut0,'UNKNOWN','UNKNOWN'),
('2021-12-21 06:00 to 2022-06-01 08:00',base21,fut1,'UNKNOWN','UNKNOWN'),
('2022-06-01 08:00 to 2022-07-08 14:00',base22,fut1,'-1','-0.3'),
('2022-07-08 14:00 to 2022-08-02 04:00',zero,fut1,'0','-0.3'),
('2022-08-02 04:00 to 2023-03-22 00:00',zero,fut1,'0','-0.5'),
('2023-03-22 to 2023-06-01',postzero,fut1,'-1','-0.5'),
('2023-06-01 to 2023-06-29 02:00',postzero,None,'-1','-0.5'),
('2023-06-29 02:00 to 06:00',transition,None,'-1','-0.5'),
('2023-06-29 06:00 to 2024-01-01',post23,None,'-1','-0.5'),
('2024-01-01 to 2024-09-17',post23,None,'-1','-0.5'),
('2024-09-17 to 2024-10-07 09:00',post23,None,'-0.8','-0.5'),
('2024-10-07 09:00 to 2024-10-14 06:00',None,None,'-0.8','-0.5'),
('2024-10-14 06:00 to 2025-01-01',post24,None,'-0.8','-0.5'),
('2025-01-01 to 2026-01-01',post24,None,'-0.8','UNKNOWN')]
lines=['# BTCUSDT backtest fee scenarios','',
'BTCUSDT spot zero-fee window is **2022-07-08 14:00 UTC ≤ t < 2023-03-22 00:00 UTC**. Retail spot is 10/10 bp outside that window; a full historical USD-M VIP schedule after May 2023 remains UNKNOWN.','',
'## Units and construction','',
'Each pair of values is maker/taker, in bp of the executed notional **per fill**. 1%=100bp; 1bp=0.01%=0.0001 as a multiplier. The baseline uses gross rates with BNB payment off. fee_schedule.csv bnb_discount_pct is an available relative discount, so positive eligible spot fees multiply by0.75 and USD-M fees by0.90 after opting in with sufficient BNB. Zero fees and negative rebates have their own programme terms.','',
'For equal leg notionals N and equal opening/closing notionals, four-fill costs relative to **one leg N** are C_TT=2(spot_taker+perp_taker) and C_MM=2(spot_maker+perp_maker). Relative to gross paired notional2N, divide these numbers by2. Actual implementation sums each execution notional times its own fee. Funding, spread, slippage, financing, BNB acquisition/carry and partial fills are separate costs.','',
'Retail=VIP0; middle VIP=VIP3, chosen for an illustrative established trader; highest VIP=VIP9. “Market maker” uses the highest documented LP maker tier and leaves taker costs UNKNOWN when the underlying VIP tier is unspecified. This is a sensitivity assumption about already-qualified accounts, not a claim that a new account can obtain those rates.','',
'## Period table','',
'Each cell explicitly contains a number or UNKNOWN. 2024/2025 retail perp anchors from archived FAQ rows '+obs1+' and '+obs2+' are supplied in the second table, not silently inserted into unobserved intervals.','',
'| Period (UTC; end exclusive) | Account | Spot M/T bp | Perp M/T bp | Four fills TT bp | Four fills MM bp | Basis / limits |',
'|---|---|---|---|---|---|---|']
scenario_data=[]
for period,sp,fu,sm,fm in periods:
 for label,i in [('Retail',0),('Middle VIP3',3),('Highest VIP9',9),('Market maker',None)]:
  if i is None:
   s=(sm,'UNKNOWN');f=(fm,'UNKNOWN');refs='LP rows in fee_schedule and market_maker_programs; see qualification/actual-rebate dates'
  else:
   sr=pick(sp,i) if sp else None;fr=pick(fu,i) if fu else None
   s=pairvalue(sr);f=pairvalue(fr);refs='/'.join(rid(r) for r in [sr,fr] if r) or 'UNKNOWN'
  def cost(j):
   return fmt(2*(D(s[j])+D(f[j]))) if s[j]!='UNKNOWN' and f[j]!='UNKNOWN' else 'UNKNOWN'
  lines.append(f"| {period} | {label} | {' / '.join(s)} | {' / '.join(f)} | {cost(1)} | {cost(0)} | {refs} |")
  scenario_data.append(dict(period=period,account=label,spot_maker_bp=s[0],spot_taker_bp=s[1],perp_maker_bp=f[0],perp_taker_bp=f[1],roundtrip_tt_bp=cost(1),roundtrip_mm_bp=cost(0),basis=refs))
lines += ['','## Retail anchors and usable sensitivity runs','',
'| Period | Spot M/T bp | Perp M/T bp | Four fills TT bp | Four fills MM bp | Status |',
'|---|---|---|---|---|---|',
'| Pre-zero-fee observed schedules | 10 / 10 | 2 / 4 | 28 | 24 | Historical schedule reconstruction; exact early continuity conditional |',
'| Spot zero-fee window | 0 / 0 | 2 / 4 | 8 | 4 | Spot precise UTC window; perp documented through May2023 |',
'| 2023-03-22 to 2023-05-31 | 10 / 10 | 2 / 4 | 28 | 24 | Last complete perp schedule anchor '+fut1[0]+' |',
'| 2023-06-01 to 2023-12-31 | 10 / 10 | UNKNOWN | UNKNOWN | UNKNOWN | Run sensitivity with2/4 and2/5 only as explicit assumptions, not dated history |',
'| 2024 | 10 / 10 | 2 / 5 | 30 | 24 | Retail FAQ point anchors '+obs1+', '+obs2+'; applying to full year is inference |',
'| 2025 | 10 / 10 | 2 / 5 | 30 | 24 | Carry December2024 anchor forward as explicit sensitivity inference; actual full-year rate UNKNOWN |','',
'BNB-on sensitivity for documented retail schedules: pre-zero TT=22.2bp and MM=18.6bp; spot-zero TT=7.2bp and MM=3.6bp; retail2/5 anchor TT=24bp and MM=18.6bp. These follow the relative-discount formula and assume sufficient BNB at every fill.','',
'## Market maker dates and interpretation','',
'Before March2022 the numeric LP rebate and exact BTCUSDT eligible-list membership remain UNKNOWN. From2022-03-01 spot top LP is -1bp; spot BTCUSDT becomes0 during its zero-fee window; -1bp resumes on2023-03-22; top rebate becomes -0.8bp on2024-09-17. Source SM24 changes qualification onSep9 and payment rate onSep17.','',
'USD-M top documented standard-USDT rebates are -0.3bp from2022-03-15 04:00, and -0.5bp from2022-08-02 04:00. The April2023 proposal was postponed; the actual April4 programme is represented. Programmes in2024 retain a -0.5bp top tier. In2025 the March11-June9 and November11-yearend windows document -0.5bp; extension continuity between June10 and November11 remains UNKNOWN here. At both highest LP tiers, hypothetical four-maker costs are -3bp with spot-1/perp-0.5, and -2.6bp with spot-0.8/perp-0.5, conditional on both qualifications and correct programme windows.','',
'## Five-second execution: inferences','',
'- Retail gross and opt-in BNB schedules are plausible starting assumptions for an eligible ordinary account. BNB balance sufficiency and wallet location remain operational requirements.','- VIP3 and VIP9 require sustained trailing volume plus BNB, or documented alternative VIP qualification. Signal frequency alone establishes neither qualification nor execution volume. Use account tier known before the trade, including the venue update lag.','- LP fees require independent weekly market-share/quoting qualification. Applying rebates to all five-second signals is optimistic without documented account eligibility, passive fills, adverse-selection and queue modelling. A resting limit order earns maker status only when it adds liquidity; a marketable limit can incur taker fees.','',
'## Historical gaps carried into these scenarios','',
'The fee table records exact official event times where supplied and marks account-switch windows UNKNOWN. Rows from archive snapshots and until-further-notice programmes use explicit carry-forward notes. Every inferred full-period setting must be a named scenario input. A strict historical-only run skips UNKNOWN periods or reports them separately.']
with exclusive_file(P/'scenarios.md') as f:f.write('\n'.join(lines)+'\n')
csvnew('scenario_values.csv',scenario_data,list(scenario_data[0]))
# Save deterministic random acceptance sample before independently reopening its sources.
sample=random.Random(5162025).sample(list(enumerate(rows,start=2)),10)
with exclusive_file(P/'evidence'/'acceptance_sample.json') as f:json.dump([dict(csv_line=n,**r) for n,r in sample],f,indent=2)
with exclusive_file(P/'evidence'/'build_summary.json') as f:
 from collections import Counter
 json.dump(dict(fee_rows=len(rows),fee_confidence=dict(Counter(r['confidence'] for r in rows)),zero_rows=len(windows),zero_confidence=dict(Counter(r['confidence'] for r in windows)),market_maker_rows=len(programs),market_maker_confidence=dict(Counter(r['confidence'] for r in programs)),scenario_rows=len(scenario_data),sample_csv_lines=[n for n,r in sample]),f,indent=2)
print((P/'evidence'/'build_summary.json').read_text())
print('SAMPLE')
for n,r in sample:print(n,rid(r),r['tier'],r['maker_pct'],r['taker_pct'],r['notes'].split('source_id=')[1].split(';')[0])

