"""Recompute the paper's financial contrasts using retained experiment outputs."""
import argparse
import csv
import io
import math
from pathlib import Path
from zipfile import ZipFile

def save(folder, name, rows):
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / (name + '.csv')).open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def interval(n, total, squared_total, unit=1.0):
    mean = total / n / unit
    se = math.sqrt(max(0.0, (n*squared_total-total*total)/(n*n*(n-1)))) / unit
    return dict(mean=mean, se=se, low=mean-1.96*se, high=mean+1.96*se)


def from_values(values):
    se = values.std(ddof=1) / math.sqrt(len(values))
    mean = values.mean()
    return dict(mean=mean, se=se, low=mean-1.96*se, high=mean+1.96*se)


def interactions(folder, name, cells):
    result = []
    for outcome in dict.fromkeys(c['outcome'] for c in cells):
        q = [c for c in cells if c['outcome'] == outcome]
        mean = q[3]['mean'] - q[2]['mean'] - q[1]['mean'] + q[0]['mean']
        se = math.sqrt(sum(cell['se']**2 for cell in q))
        result.append(dict(outcome=outcome, mean=mean, low=mean-1.96*se, high=mean+1.96*se))
    save(folder, name+'_interactions', result)


def probability_proxy(folder, table):
    import numpy as np
    import pyarrow.compute as pc

    def dictionary_indices(name):
        arr = table[name].combine_chunks().dictionary_encode()
        return arr.indices.to_numpy().astype(int), len(arr.dictionary)

    income, n_income = dictionary_indices('income_band')
    cover, n_cover = dictionary_indices('opening_cash_months_band')
    group = n_cover*income + cover
    options = []
    for name in ['baseline_choice','intervention_choice']:
        assert set(table[name].unique().to_pylist()) == {'C0','C1'}
        options.append(pc.equal(table[name],'C1').to_numpy(zero_copy_only=False).astype(int))
    pair = 2*options[0] + options[1]
    fit = np.zeros(len(pair), dtype=bool)
    fit[np.random.default_rng(2603).choice(len(pair),100_000,replace=False)] = True

    def counts(mask):
        return np.bincount(4*group[mask]+pair[mask], minlength=4*n_income*n_cover).reshape(-1,4)

    train, test = counts(fit), counts(~fit)
    assert np.all(train.sum(axis=1)>0) and np.all(test.sum(axis=1)>0)
    test_mass = test.sum(axis=1)
    frequencies = test/test_mass[:,None]
    output = []
    for label, probs in [('pooled',np.broadcast_to(train.sum(axis=0)/train.sum(),train.shape)),
                         ('grouped',train/train.sum(axis=1,keepdims=True))]:
        brier_by_class = 1 + np.sum(probs**2,axis=1,keepdims=True) - 2*probs
        tv = np.sum(np.abs(probs-frequencies),axis=1)/2
        agreement = test[np.arange(len(test)),probs.argmax(axis=1)].sum()/test.sum()
        output.append(dict(model=label,joint_modal_agreement=agreement,
            brier=np.sum(brier_by_class*test)/test.sum(),
            mean_tv=np.average(tv,weights=test_mass),worst_tv=tv.max()))
    save(folder,'proxy',output)


def credit(path, folder):
    import numpy as np
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    measures = dict(shock='delta_consumption_shock_cents',
                    total='delta_consumption_total_cents',cash='delta_final_cash_cents')
    keys = ['income_band','opening_cash_months_band','baseline_choice','intervention_choice']
    extra = ['delta_final_old_debt_cents','delta_cash_exhausted']
    t = pq.read_table(path, columns=keys+list(measures.values())+extra)
    assert t.num_rows == 2_000_000 and all(c.null_count == 0 for c in t.columns)
    income, cover = t['income_band'], t['opening_cash_months_band']
    assert set(income.unique().to_pylist()) == {'under_2000','2000_to_under_5000','5000_to_under_10000',
                                              '10000_to_under_20000','at_least_20000'}
    assert set(cover.unique().to_pylist()) == {'under_1','1_to_under_3','3_to_under_6','at_least_6'}
    def flag(column, label):
        return pc.equal(column,label).to_numpy(zero_copy_only=False)
    high = flag(income,'10000_to_under_20000') | flag(income,'at_least_20000')
    reserve = ~flag(cover,'under_1')
    v = {k:t[col].to_numpy()/100 for k,col in measures.items()}
    rows = []
    for h in (0,1):
        for c in (0,1):
            mask = (high==h) & (reserve==c)
            for outcome, amounts in v.items():
                rows.append(dict(high_income=h,reserve=c,n=int(mask.sum()),outcome=outcome,**from_values(amounts[mask])))
    save(folder,'credit_cells',rows)
    interactions(folder,'credit',rows)
    save(folder,'credit_overall',[dict(outcome=k,**from_values(x)) for k,x in v.items()])
    fine = flag(income,'at_least_20000') & flag(cover,'1_to_under_3')
    fine_outcomes = {**v,'old_debt':t['delta_final_old_debt_cents'].to_numpy()/100}
    save(folder,'credit_fine',[dict(outcome=k,n=int(fine.sum()),**from_values(x[fine])) for k,x in fine_outcomes.items()])
    events = t['delta_cash_exhausted'].to_numpy()[fine]
    save(folder,'credit_fine_cash_events',[dict(avoided=int(np.sum(events==-1)),added=int(np.sum(events==1)))])
    y = v['total']
    sizes = np.array([1_000,10_000,100_000,500_000])
    draws = np.empty((200,len(sizes)))
    interaction_draws = np.empty_like(draws)
    cell_index = 2*high.astype(int) + reserve.astype(int)
    signs = np.array([1,-1,-1,1])
    full_means = np.bincount(cell_index,weights=v['cash'])/np.bincount(cell_index)
    full_interaction = signs @ full_means
    rng = np.random.default_rng(1701)
    for j in range(len(draws)):
        ids = rng.choice(len(y), int(sizes[-1]), replace=False, shuffle=True)
        draws[j] = np.cumsum(y[ids])[sizes-1]/sizes
        sampled_cells = cell_index[ids]
        sampled_cash = v['cash'][ids]
        counts, totals = np.zeros(4,dtype=int), np.zeros(4)
        start = 0
        for k, stop in enumerate(sizes):
            cells = sampled_cells[start:stop]
            counts += np.bincount(cells,minlength=4)
            totals += np.bincount(cells,weights=sampled_cash[start:stop],minlength=4)
            assert np.all(counts > 0)
            interaction_draws[j,k] = signs @ (totals/counts)
            start = stop
    rows = []
    for size, estimates in zip(sizes,draws.T):
        rows.append(dict(n=int(size),rmse=np.sqrt(np.mean((estimates-y.mean())**2)),
            p05=np.quantile(estimates,.05),p95=np.quantile(estimates,.95),
            design_se=y.std(ddof=1)*math.sqrt((1-size/len(y))/size)))
    save(folder,'subsampling',rows)
    interaction_rows = []
    for size, estimates in zip(sizes,interaction_draws.T):
        interaction_rows.append(dict(n=int(size),full_panel_cny=full_interaction,
            rmse_cny=np.sqrt(np.mean((estimates-full_interaction)**2)),
            positive_draws=int(np.sum(estimates>0)),draws=len(estimates)))
    save(folder,'interaction_subsampling',interaction_rows)
    probability_proxy(folder,t)


def purchase(path, folder):
    with path.open(encoding='utf-8-sig',newline='') as f:
        source = list(csv.DictReader(f))
    assert sum(int(c['households']) for c in source)==12_000_000
    lower_income = {'b1', 'b2', 'b3', 'below_100k'}
    higher_income = {'b4', 'b5', 'b6', '100k_or_more'}
    known = [c for c in source if c['income_bracket'] in lower_income | higher_income
             and c['debt_amount_bracket'] not in {'unknown',''}]
    out = []
    for high in (0,1):
        for debt in (0,1):
            selected = [c for c in known if (c['income_bracket'] in higher_income)==high
                        and (c['debt_amount_bracket']!='none')==debt]
            n = sum(int(c['households']) for c in selected)
            for label,field in [('spend','total_consumption_cents'),('cash','final_cash_cents')]:
                s = sum(int(c[field+'_sum']) for c in selected)
                q = sum(int(c[field+'_sum_sq']) for c in selected)
                out.append(dict(high_income=high,debt=debt,n=n,outcome=label,**interval(n,s,q,100)))
    save(folder,'purchase_cells',out)
    interactions(folder,'purchase',out)


def forecasts(path, folder):
    import numpy as np

    with ZipFile(path) as archive:
        def read(member):
            return list(csv.DictReader(io.TextIOWrapper(archive.open(member),encoding='utf-8-sig')))
        households = read('households.csv')
        annual = read('annual_forecasts.csv')
        months = read('monthly_policy_deltas.csv')
    ids = {h['household']:i for i,h in enumerate(households)}
    assert len(ids)==len(households)==1060
    w = np.array([float(h['weight']) for h in households])
    w /= w.sum()
    stats = []
    for rule in sorted({r['decision_rule'] for r in annual}):
        group = sorted([r for r in annual if r['decision_rule']==rule],key=lambda r:ids[r['household']])
        assert [ids[r['household']] for r in group]==list(range(len(ids)))
        y = np.array([float(r['annual_policy_cny']) for r in group])
        m = w@y
        stats.append(dict(policy=rule,predicted_mean_cny=m,predicted_sd_cny=math.sqrt(w@((y-m)**2))))
    save(folder,'forecast_dispersion',stats)
    response = {}
    for rule in ['Rational benchmark (D)','Standalone YN-master-9B (D)']:
        spending, cash = np.zeros(len(ids)), np.zeros(len(ids))
        group = [r for r in months if r['decision_rule']==rule]
        assert len({(r['household'],r['month']) for r in group})==len(group)==4*len(ids)
        for row in group:
            j = ids[row['household']]
            spending[j] += float(row['consumption_delta_cny'])
            if int(row['month'])==12:
                cash[j] = float(row['ending_cash_delta_cny'])
        response[rule] = np.array([spending,cash])
    delta = response['Standalone YN-master-9B (D)']-response['Rational benchmark (D)']
    draw = np.random.default_rng(9461).integers(0,len(w),size=(2000,len(w)))
    ww = w[draw]
    rows = []
    for metric,values in zip(['four_month_consumption','closing_cash'],delta):
        boot = (ww*values[draw]).sum(axis=1)/ww.sum(axis=1)
        lo,hi = np.quantile(boot,[.025,.975])
        rows.append(dict(outcome=metric,weighted_mean=w@values,lo=lo,hi=hi))
    save(folder,'policy_response_comparison',rows)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--credit-pairs',type=Path,help='Archived household-pair Parquet')
    parser.add_argument('--purchase-moments',type=Path,help='Archived paired first and second moments CSV')
    parser.add_argument('--forecast-zip',type=Path,help='Archived household forecast tables ZIP')
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    if not any((args.credit_pairs,args.purchase_moments,args.forecast_zip)):
        parser.error('Supply at least one input.')
    if args.credit_pairs: credit(args.credit_pairs,args.output)
    if args.purchase_moments: purchase(args.purchase_moments,args.output)
    if args.forecast_zip: forecasts(args.forecast_zip,args.output)
