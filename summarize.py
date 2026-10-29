"""Read the released CSVs and verify the 180-cell accuracy aggregation (stdlib)."""
import csv
from pathlib import Path

ROOT=Path(__file__).resolve().parent


def rows(name):
    with (ROOT/'results'/name).open(encoding='utf-8-sig',newline='') as stream:
        return list(csv.DictReader(stream))


def validate():
    detail=rows('detail/accuracy_by_unit.csv')
    categories={r['category'] for r in detail}
    expected={(c,s,v,str(seed)) for c in categories for s in ('lrsa_q16','global_sdpa','swin_t') for v in ('G640','L640') for seed in (42,7,123)}
    keys=[(r['category'],r['system'],r['view'],r['seed']) for r in detail]
    assert len(categories)==10 and len(keys)==180 and set(keys)==expected and len(set(keys))==len(keys)
    for row in rows('accuracy.csv'):
        group=[r for r in detail if (r['system'],r['view'])==(row['system'],row['view'])]
        mean=sum(float(r['pixel_ap']) for r in group)/len(group)*100
        assert abs(mean-float(row['pixel_ap_percent']))<1e-10
    timing=rows('detail/timing_by_block.csv')
    tkeys=[(r['category'],r['system'],r['view'],r['block']) for r in timing]
    assert len(tkeys)==360 and len(set(tkeys))==360
    assert set(tkeys)=={(c,s,v,str(b)) for c in categories for s in ('lrsa_q16','global_sdpa','swin_t') for v in ('G640','L640') for b in range(6)}
    return dict(accuracy_units=len(detail),timing_records=len(timing),status='PASS')


def main():
    print(validate())
    efficiency={(r['system'],r['view']):r for r in rows('efficiency.csv')}
    print('| System | View | Pixel AP (%) | Pixel AUROC (%) | AUPRO@0.3 (%) | Image AUROC (%) |')
    print('| --- | --- | ---: | ---: | ---: | ---: |')
    for r in rows('accuracy.csv'):
        print('| %s | %s | %.2f | %.2f | %.2f | %.2f |' % (r['system'],r['view'],float(r['pixel_ap_percent']),float(r['pixel_auroc_percent']),float(r['aupro_30_percent']),float(r['image_auroc_percent'])))
    print('\nTiming fields:', ', '.join(next(iter(efficiency.values())).keys()))


if __name__=='__main__':
    main()
