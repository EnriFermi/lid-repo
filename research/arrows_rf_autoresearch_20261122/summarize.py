"""Collect runs/*/{train,eval,test}.json into results.json and print a compact table (selection images only, plus
test where it exists)."""
import json
from pathlib import Path

import common as C


def main():
    rows = []
    for d in sorted((C.HERE/'runs').iterdir()):
        if not (d/'eval.json').exists():
            continue
        tr = json.loads((d/'train.json').read_text()); ev = json.loads((d/'eval.json').read_text())
        te = json.loads((d/'test.json').read_text()) if (d/'test.json').exists() else None
        hl = ev['heldout_loss']
        r = dict(name=d.name, arch=tr['arch'], batch=tr['batch'], steps=tr['steps'], params_per_head=tr['params']//2,
                 train_seconds=tr['train_seconds'], samples_per_s=tr['samples_per_s'],
                 lr=tr['args'].get('lr'), ema_decay=tr['args'].get('ema_decay'), ema_start=tr['args'].get('ema_start'),
                 selected_lambda=ev['selected_lambda'], holdout_full_mae=ev['holdout_full_mae'],
                 val_full_mae=ev['val_full_mae'], val_response_mae=ev['val_response_mae'],
                 val_full_mae_per_k=ev['val_full_mae_per_k'], val_response_mae_per_k=ev['val_response_mae_per_k'],
                 response_selected_lambda=ev['response_selected_lambda'],
                 val_response_mae_own_selection=ev['val_response_mae_own_selection'],
                 loss_v_uniform=hl['v_uniform'], loss_s_uniform=hl['s_uniform'], loss_t=hl['t'], loss_v=hl['v'],
                 loss_s=hl['s'], samples=ev['samples'], eval_seconds=ev['eval_seconds'], test=te)
        rows.append(r)
    (C.HERE/'results.json').write_text(json.dumps(rows, indent=1))
    print(f"{'run':28s} {'lam*':>6s} {'valF':>6s} {'valR':>6s} {'R(own)':>7s} {'Lv':>7s} {'Ls':>7s} "
          f"{'Lv.99':>6s} {'Ls.99':>6s} {'cntL1':>5s} {'zero%':>5s} {'train_s':>7s}")
    for r in rows:
        s = r['samples']
        print(f"{r['name']:28s} {r['selected_lambda']:6.3g} {r['val_full_mae']:6.2f} {r['val_response_mae']:6.2f} "
              f"{r['val_response_mae_own_selection']:7.2f} {r['loss_v_uniform']:7.4f} {r['loss_s_uniform']:7.4f} "
              f"{r['loss_v'][-1]:6.3f} {r['loss_s'][-1]:6.3f} {s['count_l1']:5.2f} "
              f"{100*s['count_hist_gen'][0]/sum(s['count_hist_gen']):5.1f} {r['train_seconds']:7.0f}")


if __name__ == '__main__':
    main()
