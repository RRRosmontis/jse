
from pathlib import Path
import json
import os

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
OUT = HERE / 'data_readiness' / '20261109'
RAW = HERE / 'data' / 'raw' / 'local_inputs_20261109'

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    eics = json.loads((HERE / 'source_areas.json').read_text(encoding='utf-8'))['country_eic']
    tasks = []
    for area in ['FR', 'DE', 'BE']:
        for year in range(2019, 2024):
            periods = [(f'{year}01010000', f'{year + 1}01010000')]
            for start, end in periods:
                tasks.append(dict(id=f'load_{area}_{start}_{end}',
                    file=os.path.relpath(RAW / 'load' / f'{area}_{start}_{end}.xml', ROOT / 'CFCG复现'),
                    parameters=dict(documentType='A65', processType='A16',
                        outBiddingZone_Domain=eics[area], periodStart=start, periodEnd=end)))
        for year in [2022, 2023]:
            periods = [(f'{year}01010000', f'{year+1}01010000')]
            if area == 'DE':
                periods = [(f'{year}{m:02}010000',
                    f'{year}{m+1:02}010000' if m < 12 else f'{year+1}01010000') for m in range(1, 13)]
            for start, end in periods:
                tasks.append(dict(id=f'generation_{area}_{start}_{end}',
                    file=os.path.relpath(RAW / 'generation' / f'{area}_{start}_{end}.xml', ROOT / 'CFCG复现'),
                    parameters=dict(documentType='A75', processType='A16',
                        in_Domain=eics[area], periodStart=start, periodEnd=end)))
    p = OUT / 'local_input_tasks.json'
    p.write_text(json.dumps(tasks, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'{len(tasks)} requests; targets end before 2024; plan: {p}')

if __name__ == '__main__':
    main()
