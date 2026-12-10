

import argparse
import csv
import json
from pathlib import Path
from statistics import mean

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


def read_rows(run, name):
    with (run / name).open(encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    run = args.run
    verification = json.loads((run / 'verification.json').read_text(encoding='utf-8'))
    assert verification['decision_constraints_pass'] and not verification['holdout_2024_scored']
    metrics = read_rows(run, 'forecast_metrics_by_country.csv')
    estimates = read_rows(run, 'paired_mae_intervals.csv')
    decisions = read_rows(run, 'decision_metrics.csv')
    weights = read_rows(run, 'fusion_weights_2022.csv')
    names = {'FRA': '法国', 'DEU': '德国', 'BEL': '比利时'}
    scenarios = {'clean': '自然可用输入', 'random30': '随机缺失30%', 'block7': '连续中断7天',
                 'delay7': '额外延迟7天'}
    assert all(float(w['adaptive_cross_weight']) == float(w['fixed_cross_weight']) == 0
               for w in weights if w['horizon'] == '1')
    mae = {(r['scenario'], r['country'], r['model']): float(r['MAE'])
           for r in metrics if r['horizon'] == '1'}
    paired = {(r['scenario'], r['country'], r['model'], r['reference']): r for r in estimates}
    emissions = {(s, c, model): mean(float(r['emissions_kg']) for r in decisions
                 if (r['scenario'], r['country'], r['model']) == (s, c, model))
                 for s in scenarios for c in names
                 for model in ('local_energy', 'cross_all', 'cross_augmented', 'fixed_blend', 'adaptive_blend')}

    pdfmetrics.registerFont(TTFont('Body', 'C:/Windows/Fonts/msyh.ttc'))
    pdfmetrics.registerFont(TTFont('Strong', 'C:/Windows/Fonts/msyhbd.ttc'))
    pdfmetrics.registerFontFamily('Body', normal='Body', bold='Strong')
    navy = colors.HexColor('#213447')
    muted = colors.HexColor('#476174')
    styles = {
        'title': ParagraphStyle('title', fontName='Strong', fontSize=22, leading=30, textColor=navy, wordWrap='CJK'),
        'meta': ParagraphStyle('meta', fontName='Body', fontSize=9.1, leading=14, textColor=muted, wordWrap='CJK'),
        'section': ParagraphStyle('section', fontName='Strong', fontSize=13, leading=19,
                                  spaceBefore=13, spaceAfter=5, textColor=navy, wordWrap='CJK'),
        'body': ParagraphStyle('body', fontName='Body', fontSize=10, leading=17, spaceAfter=7,
                               textColor=navy, wordWrap='CJK'),
        'note': ParagraphStyle('note', fontName='Body', fontSize=8.6, leading=14, spaceBefore=6,
                               spaceAfter=5, textColor=muted, wordWrap='CJK'),
    }
    content = []

    def paragraph(text, kind='body'):
        content.append(Paragraph(text, styles[kind]))

    def table(rows, widths, size=9.0):
        item = Table(rows, colWidths=widths, repeatRows=1, hAlign='LEFT')
        item.setStyle(TableStyle([
            ('FONTNAME', (0, 0), (-1, -1), 'Body'),
            ('FONTNAME', (0, 0), (-1, 0), 'Strong'),
            ('FONTSIZE', (0, 0), (-1, -1), size),
            ('BACKGROUND', (0, 0), (-1, 0), navy),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
            ('TEXTCOLOR', (0, 1), (-1, -1), navy),
            ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#eff3f6')]),
            ('ALIGN', (1, 0), (-1, -1), 'RIGHT'),
            ('TOPPADDING', (0, 0), (-1, -1), 6),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
            ('LINEBELOW', (0, -1), (-1, -1), 0.5, colors.HexColor('#b7c5d0')),
        ]))
        content.append(item)

    paragraph('跨境电力信息与碳强度预测实验', 'title')
    paragraph('导师汇报简报　2026年11月14日', 'meta')
    content.append(Spacer(1, 9))
    paragraph('本轮在法国、德国、比利时加入历史负荷与分能源发电，再分别检验邻国碳强度、跨境物理流及两者同时加入的效果。'
              '训练期为2019—2021年，验证期为2022年，2023年用于开发评价。每国使用363个共同预测起日，2024年留作最终测试。')
    paragraph('正常输入下的第1天预测', 'section')
    configs = {
        'latest': '最近可用值', 'weekly': '同星期历史值',
        'local_history': '历史碳强度与日历', 'local_energy': '再加本地负荷与发电',
        'neighbor_only': '本地增强后加邻国碳强度', 'flow_only': '本地增强后加跨境物理流',
        'cross_all': '本地增强后加全部跨境信息',
    }
    rows = [['输入方案', *names.values(), '三国等权']]
    for model, label in configs.items():
        values = [mae['clean', c, model] for c in names]
        rows.append([label, *(f'{value:.2f}' for value in values), f'{mean(values):.2f}'])
    table(rows, [205, 69, 69, 69, 83])
    paragraph('表中为MAE（kg CO2/MWh），越低越好。“自然可用输入”保留源数据原有缺口。七行对照使用相同样本日期，各学习模型使用相同的LightGBM参数和早停预算。', 'note')
    def describe_difference(model, reference):
        row = paired['clean', 'equal_country_mean', model, reference]
        point, low, high = [float(row[key]) for key in ('mae_difference', 'ci95_low', 'ci95_high')]
        return f'{point:+.2f}，配对95%区间为 [{low:.2f}, {high:.2f}]'

    paragraph('加本地负荷与发电后，法国和德国的MAE下降，比利时上升。三国等权差为 '
              + describe_difference('local_energy', 'local_history') + '。'
              '在增强后的本地模型上加入全部跨境信息，三国等权差为 '
              + describe_difference('cross_all', 'local_energy') + '。'
              '在现有样本内，跨境信息的平均增量尚不明确。')
    paragraph('跨境数据缺失和延迟', 'section')
    stress_models = ['local_energy', 'cross_all', 'cross_augmented', 'fixed_blend', 'adaptive_blend']
    rows = [['情形', '本地增强', '普通跨境', '扰动训练', '固定融合', '自适应融合']]
    for scenario, label in scenarios.items():
        rows.append([label, *(f'{mean(mae[scenario, c, m] for c in names):.2f}' for m in stress_models)])
    table(rows, [108, 76, 76, 76, 76, 83])
    paragraph('第1天MAE，三国和同情形下的种子分别等权。每28天中断7天。随机缺失和中断各用3个种子，延迟为确定性情形。配对区间按14日时间块重抽样。', 'note')
    paragraph('两种融合在2022年选出的第1天跨境权重均为0，因此它们在第1天都给出增强本地模型的预测。'
              '普通跨境模型在三种扰动下的三国平均MAE均高于同一模型在自然可用输入下的MAE。')

    content.append(PageBreak())
    paragraph('三日滚动用能安排', 'title')
    paragraph('每天重算未来三日的用电安排并执行当日分配。每国共361 MWh，任务在到达当日及其后两日内完成，'
              '每天容量1.5 MWh。已经按相同的任务、期限和容量核对各策略，并使用事后参考碳强度核算排放。')
    rows = [['国家', '输入情形', '本地增强', '普通跨境', '扰动训练', '固定融合', '自适应融合']]
    for country, name in names.items():
        for scenario, label in scenarios.items():
            base = emissions[scenario, country, 'local_energy']
            rows.append([name, label, f'{base:,.1f}', *(
                f'{emissions[scenario, country, model]-base:+,.1f}' for model in stress_models[1:])])
    table(rows, [35, 93, 75, 73, 73, 73, 73], size=8.8)
    paragraph('本地增强列为核算排放总量，其余各列为相对本地增强方案的变化，单位均为 kg CO2，负值为更低。'
              '随机缺失和连续中断分别对三次模拟的排放结果取平均。', 'note')
    germany = emissions['random30', 'DEU', 'adaptive_blend'] - emissions['random30', 'DEU', 'fixed_blend']
    belgium = emissions['delay7', 'BEL', 'adaptive_blend'] - emissions['delay7', 'BEL', 'fixed_blend']
    paragraph(f'自适应融合相对固定融合的调度结果随国家和场景变化。德国随机缺失时平均排放低 {abs(germany):.1f} kg CO2，'
              f'比利时延迟时排放高 {belgium:.1f} kg CO2。两种融合的第1天预测相同，'
              '德国和比利时第2天或第3天的权重差异仍会改变滚动安排。')
    paragraph('结果适用范围与下一步', 'section')
    paragraph('本轮使用修订后的历史数据，按目标日前第二天作为常规输入截止日，采用UTC日量与碳强度日期标签对齐。'
              '历史首次发布时间与碳强度切日时区仍待核实。跨境输入限于18个入境方向。调度排放是日度情景核算值。')
    paragraph('建议和老师确认是否以“跨境信息的增量与可靠性边界”为主线，并讨论三国范围是否足够。'
              '在正式评价前，按数据覆盖和互联特征确定样本，对切日方式、滞后以及不同开发年份做有针对性的比较。')
    paragraph('结果索引　逐日预测 predictions_2023.csv · 逐国误差 forecast_metrics_by_country.csv · '
              '配对区间 paired_mae_intervals.csv · 决策结果 decision_metrics.csv', 'note')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(str(args.output), pagesize=A4, leftMargin=50, rightMargin=50,
                            topMargin=43, bottomMargin=45,
                            title='跨境电力信息与碳强度预测实验')
    doc.build(content)


if __name__ == '__main__':
    main()
