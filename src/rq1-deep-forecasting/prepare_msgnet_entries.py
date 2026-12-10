
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    entries = {}
    for previous,current in [('run_itransformer_smoke.py','run_msgnet_smoke.py'),
                             ('predict_itransformer.py','predict_msgnet.py'),
                             ('verify_itransformer_run.py','verify_msgnet_run.py')]:
        text = (ROOT/previous).read_text(encoding='utf-8')
        text = text.replace('DailyITransformer','DailyMSGNet').replace('iTransformer','MSGNet').replace('itransformer','msgnet')
        entries[current] = text
    config = json.loads((ROOT/'configs/smoke/itransformer_fra.json').read_text(encoding='utf-8'))
    config['experiment'] = 'msgnet_fra_smoke_v1'
    native = config['native_model']
    native.pop('class_strategy')
    native.update(d_model=64,d_ff=128,label_len=0,top_k=2,conv_channel=8,skip_channel=8,
                  gcn_depth=2,propalpha=0.3,node_dim=10,individual=False)
    config['adapter']['version'] = 'msgnet_daily_gap2_calendar_individual_eval_v1'
    config['adapter']['selected_native_channel'] = 'last input/output channel, local_ci'
    config['evaluation_policy'] = 'one forecast origin per native call; FFT period selection uses only its own 28-day history'
    config['dimension_constraint'] = 'native enc_in=c_out=input_channels; native d_model>=input_channels; pilot d_model64 for both L/C'
    entries['configs/smoke/msgnet_fra.json'] = json.dumps(config,ensure_ascii=False,indent=2)+'\n'
    for name,text in entries.items():
        path = ROOT/name
        if path.exists():
            assert path.read_text(encoding='utf-8')==text, f'Refusing to replace changed entry: {name}'
        else:
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_text(text,encoding='utf-8')
    print('MSGNet entries prepared with dimension constraint and per-origin evaluation.')


if __name__=='__main__':
    main()
