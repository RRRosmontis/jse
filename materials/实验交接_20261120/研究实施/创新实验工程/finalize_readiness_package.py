
from pathlib import Path
import json
import zipfile
import xml.etree.ElementTree as ET
import pandas as pd
from build_data_readiness import HERE, ROOT, sha, write_json

BASE=HERE/'data_readiness/20261109'
DATA=BASE/'prepared_v1'
DOC=BASE/'交付材料'

def main():
    tasks=json.loads((BASE/'local_input_tasks.json').read_text(encoding='utf-8-sig'))
    initial=json.loads((BASE/'local_input_tasks_manifest.json').read_text(encoding='utf-8-sig'))
    retries=json.loads((BASE/'local_input_retry_tasks_manifest.json').read_text(encoding='utf-8-sig'))
    if isinstance(retries,dict):retries=[retries]
    merged={r['id']:r for r in initial}
    merged.update({r['id']:r for r in retries})
    assert len(tasks)==len(merged)==43
    for t in tasks:
        r=merged[t['id']]
        path=(ROOT/'CFCG复现'/t['file']).resolve()
        assert r['status']=='downloaded'
        assert sha(path)==r['sha256']
        assert ET.parse(path).getroot().tag.split('}')[-1]!='Acknowledgement_MarketDocument'
    write_json(BASE/'local_input_final_manifest.json',list(merged.values()))
    sources=json.loads((DATA/'source_manifest.json').read_text(encoding='utf-8'))
    assert all(sha(r['file'])==r['sha256'] for r in sources)
    book=BASE/'outputs/variables-data-readiness/变量与数据口径.xlsx'
    ns={'m':'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
    with zipfile.ZipFile(book) as z:
        assert z.testzip() is None
        workbook=ET.fromstring(z.read('xl/workbook.xml'))
        assert len(workbook.findall('m:sheets/m:sheet',ns))==4
        s=ET.fromstring(z.read('xl/worksheets/sheet2.xml'))
        formulas=s.findall('.//m:f',ns)
        assert len(formulas)==315
        cells={c.attrib['r']:c for c in s.findall('.//m:c',ns)}
        expected=pd.read_csv(DOC/'06_年度覆盖.csv')['完整率'].tolist()
        for i,target in enumerate(expected,start=2):
            value=float(cells[f'G{i}'].find('m:v',ns).text)
            assert abs(value-target)<1e-12
        assert not s.findall('.//m:c[@t="e"]',ns)
    named_scripts=['prepare_local_input_tasks.py','build_data_readiness.py','test_data_readiness.py',
        'check_readiness.py','make_readiness_deliverables.py','finalize_readiness_package.py',
        'xml_data.py','run_experiments.py','source_areas.json','requirements-lock.txt','README.md']
    outputs=list(DATA.glob('*'))+list(DOC.glob('*'))
    outputs += [BASE/n for n in ['local_input_tasks.json','local_input_tasks_manifest.json',
        'local_input_retry_tasks.json','local_input_retry_tasks_manifest.json','local_input_final_manifest.json',
        'prepare_console.log','tests_console.log','build_variable_workbook.mjs','workbook_data.json']]
    outputs += [book]
    scripts=[HERE/n for n in named_scripts]
    all_files=[p for p in outputs+scripts if p.is_file()]
    audit=dict(raw_source_hashes_unchanged=True,final_downloads=43,
        workbook_archive_valid=True,workbook_sheets=4,coverage_formulas_and_cached_values_checked=315,
        unit_tests=5,independent_raw_day_checks=9,holdout_2024_scored=False,
        files=[dict(path=str(p.relative_to(ROOT)),bytes=p.stat().st_size,sha256=sha(p)) for p in all_files])
    write_json(DOC/'最终交付文件清单.json',audit)
    all_files.append(DOC/'最终交付文件清单.json')
    archive=ROOT/'研究实施/变量与数据准备_三国开发包_20261110.zip'
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in all_files:z.write(p,str(p.relative_to(ROOT)))
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        assert all(not n.lower().endswith('.xml') for n in z.namelist())
        assert all('entsoe-api' not in n.lower() for n in z.namelist())
    print(json.dumps(dict(archive=str(archive),bytes=archive.stat().st_size,
        included_files=len(all_files),raw_xml_included=False,source_hashes_match=True,
        workbook_export_checked=True),ensure_ascii=False,indent=2))

if __name__=='__main__':main()
