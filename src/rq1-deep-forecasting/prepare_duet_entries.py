
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    produced = {}
    for previous, current in [('run_itransformer_smoke.py','run_duet_smoke.py'),
                              ('predict_itransformer.py','predict_duet.py'),
                              ('verify_itransformer_run.py','verify_duet_run.py')]:
        text = (ROOT/previous).read_text(encoding='utf-8')
        text = text.replace('DailyITransformer','DailyDUET').replace('iTransformer','DUET').replace('itransformer','duet')
        if previous == 'run_itransformer_smoke.py':
            text = text.replace('        seen = 0\n', '        seen = 0\n        running_aux = 0.\n        running_total = 0.\n')
            text = text.replace('            loss = torch.nn.functional.l1_loss(prediction, y)',
                '            supervised = torch.nn.functional.l1_loss(prediction, y)\n'
                '            auxiliary = model.last_auxiliary_loss\n'
                '            loss = supervised + config["auxiliary_loss_weight"] * auxiliary')
            text = text.replace('            running_loss += float(loss.item()) * len(y)',
                '            running_loss += float(supervised.item()) * len(y)\n'
                '            running_aux += float(auxiliary.detach().item()) * len(y)\n'
                '            running_total += float(loss.item()) * len(y)')
            text = text.replace('online_train_mae_label_scaled=running_loss/seen,',
                'online_train_mae_label_scaled=running_loss/seen,\n'
                '                      online_native_auxiliary=running_aux/seen,\n'
                '                      online_total_loss=running_total/seen,')
            text = text.replace('native_prediction_length=2,',
                'native_prediction_length=2, auxiliary_loss_weight=config["auxiliary_loss_weight"],\n'
                '                   eval_seed=config["evaluation_seed"], eval_policy=config["evaluation_policy"],')
        produced[current] = text
    config = json.loads((ROOT/'configs/smoke/itransformer_fra.json').read_text(encoding='utf-8'))
    config['experiment'] = 'duet_fra_smoke_v1'
    config['loss'] = 'Target standardized MAE plus author native importance/load CV-squared loss'
    config['auxiliary_loss_weight'] = 1.
    config['evaluation_seed'] = 11
    config['evaluation_policy'] = 'one fixed Gumbel draw per sample; CPU RNG fork and restore; invariant to batch order and size'
    native = config['native_model']
    native.pop('class_strategy')
    native.update(hidden_size=32, moving_avg=7, num_experts=2, k=1, noisy_gating=True, CI=True, fc_dropout=0.1)
    config['adapter']['version'] = 'duet_daily_gap2_calendar_fixed_eval_v1'
    produced['configs/smoke/duet_fra.json'] = json.dumps(config,ensure_ascii=False,indent=2)+'\n'
    for name, text in produced.items():
        path = ROOT/name
        if path.exists():
            assert path.read_text(encoding='utf-8') == text, f'Refusing to replace changed entry: {name}'
        else:
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_text(text,encoding='utf-8')
    print('DUET entries prepared. Native auxiliary loss retained; earlier files unchanged.')


if __name__ == '__main__':
    main()
