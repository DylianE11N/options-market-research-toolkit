"""课程教学模拟：Delta 对冲收益 -> 管理组合 -> 分开/联合 PCA。

只处理本文件生成的虚构数据；并非实证工具或原论文算法。
运行: python demo.py    输出写入本目录的 output_simulated/。
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "output_simulated"
FEATURES = ["constant", "delta", "maturity_scaled", "moneyness"]
MARKETS = ["index", "equity"]


def simulate(seed=31, weeks=180):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2018-01-05", periods=weeks, freq="W-FRI")
    rows = []
    # 日期只是教学用周五网格，未应用美国交易日历。
    for t, date in enumerate(dates):
        common, spread = rng.normal(0, 0.015, 2)
        for market in MARKETS:
            for j in range(32):
                put = market == "index" and j % 2 == 1
                maturity = int(rng.integers(15, 340))
                delta = rng.uniform(-0.8, -0.2) if put else rng.uniform(0.2, 0.8)
                money = rng.uniform(-0.2, 0.2)
                spot = rng.uniform(80, 150)
                spot_end = spot * (1 + rng.normal(0, 0.025))
                mid = rng.uniform(5, 14)
                signal = common * (0.6 + 0.5 * delta) + spread * (maturity / 365 - 0.45)
                signal *= 1 if market == "index" else 0.7
                mid_end = max(0.1, mid + delta * (spot_end - spot) + spot * (signal + rng.normal(0, 0.004)))
                width0 = min(mid * 0.1, 0.2)
                width1 = min(mid_end * 0.1, 0.2)
                rows.append(dict(data_source="SIMULATED", contract_id=f"{market}_{t}_{j}",
                    market=market, option_type="put" if put else "call", entry_date=date,
                    exit_date=date + pd.Timedelta(days=7), maturity_days=maturity,
                    delta=delta, moneyness=money, spot_entry=spot, spot_exit=spot_end,
                    option_bid_entry=mid-width0/2, option_ask_entry=mid+width0/2,
                    option_bid_exit=mid_end-width1/2, option_ask_exit=mid_end+width1/2,
                    multiplier=100, volume_entry=int(rng.integers(1, 200)),
                    dividend_per_share=0.0, cash_interest=0.0))
    return pd.DataFrame(rows)


def construct_returns(df):
    """仅处理模拟期权；保留退出缺失的记录，不作前瞻筛选。"""
    if not (df.data_source == "SIMULATED").all():
        raise ValueError("教学演示只允许模拟数据，真实数据需单独建立适配与核验流程")
    df = df.copy()
    entry = ["delta", "spot_entry", "option_bid_entry", "option_ask_entry", "maturity_days", "multiplier"]
    exit_cols = ["spot_exit", "option_bid_exit", "option_ask_exit"]
    df["status"] = "eligible"
    bad_entry = df[entry].isna().any(axis=1) | (df.spot_entry <= 0) | (df.multiplier <= 0)
    bad_entry |= (df.option_bid_entry < 0) | (df.option_ask_entry < df.option_bid_entry)
    bad_entry |= (df.maturity_days <= 7) | (df.volume_entry <= 0)
    df.loc[bad_entry, "status"] = "entry_ineligible"
    exit_missing = df[exit_cols].isna().any(axis=1)
    exit_bad = (df.option_bid_exit < 0) | (df.option_ask_exit < df.option_bid_exit) | (df.spot_exit <= 0)
    df.loc[(df.status == "eligible") & (exit_missing | exit_bad), "status"] = "exit_unresolved"
    start = (df.option_bid_entry + df.option_ask_entry) / 2
    end = (df.option_bid_exit + df.option_ask_exit) / 2
    # 买入一份期权、卖出 delta 个标的单位；分母为期初标的名义价值。
    df["option_pnl"] = df.multiplier * (end - start)
    df["hedge_pnl"] = -df.multiplier * df.delta * (df.spot_exit - df.spot_entry + df.dividend_per_share)
    df["pnl_mid"] = df.option_pnl + df.hedge_pnl + df.cash_interest
    df["notional"] = df.multiplier * df.spot_entry
    df["return_mid"] = df.pnl_mid / df.notional
    # 仅期权往返价差，标的对冲交易成本、融资、行权和冲击没有模拟。
    option_spread_cost = df.multiplier * ((df.option_ask_entry-start) + (end-df.option_bid_exit))
    df["option_spread_cost"] = option_spread_cost
    df["return_option_spread_scenario"] = (df.pnl_mid-option_spread_cost) / df.notional
    fields = ["option_pnl", "hedge_pnl", "pnl_mid", "return_mid", "option_spread_cost", "return_option_spread_scenario"]
    df.loc[df.status != "eligible", fields] = np.nan
    return df


def managed(df):
    good = df[df.status == "eligible"].copy()
    good["constant"] = 1.0
    good["maturity_scaled"] = good.maturity_days / 365
    rows, diag = [], []
    for (date, market), group in good.groupby(["entry_date", "market"], sort=True):
        z = group[FEATURES].to_numpy(float)
        y = group.return_mid.to_numpy(float)
        rank = np.linalg.matrix_rank(z)
        if rank < len(FEATURES):
            raise ValueError(f"特征矩阵秩不足: {date} {market}; rank={rank}")
        coeff, _, _, _ = np.linalg.lstsq(z, y, rcond=None)
        rows.append(dict(entry_date=date, market=market, **dict(zip(FEATURES, coeff))))
        diag.append(dict(entry_date=date, market=market, contracts=len(group), rank=rank,
                         condition_number=float(np.linalg.cond(z))))
    return pd.DataFrame(rows), pd.DataFrame(diag)


def fit_pca(train, k):
    mu = train.mean(axis=0)
    _, _, vt = np.linalg.svd(train-mu, full_matrices=False)
    return mu, vt[:k].T


def reconstruct(data, model):
    mu, loading = model
    return mu + ((data-mu) @ loading) @ loading.T


def losses(actual, predicted, train_mean):
    # 测试期以训练均值为分母参照；不使用测试期均值。
    sse = float(np.square(actual-predicted).sum())
    denom = float(np.square(actual-train_mean).sum())
    return sse, (1-sse/denom if denom else np.nan)


def models(coeff):
    pivot = coeff.pivot(index="entry_date", columns="market", values=FEATURES).sort_index()
    if pivot.isna().any().any():
        raise ValueError("演示模型要求每周两市场均有完整管理组合，真实缺失需专门处理")
    matrices = {m: pivot.xs(m, axis=1, level="market")[FEATURES].to_numpy() for m in MARKETS}
    n = len(pivot); ntrain = int(n*.60); nvalid = int(n*.20)
    slices = {"train": slice(0,ntrain), "validation": slice(ntrain,ntrain+nvalid), "test": slice(ntrain+nvalid,n)}
    split = {name: {"first": str(pivot.index[sl][0].date()), "last": str(pivot.index[sl][-1].date()),
                    "weeks": len(pivot.index[sl])} for name, sl in slices.items()}
    # 每市场在拼接向量中等权；各特征不额外按方差缩放。
    scale = 1 / np.sqrt(2)
    both = np.hstack([scale * matrices[m] for m in MARKETS])
    fitsets = {"index_separate": matrices["index"], "equity_separate": matrices["equity"], "joint": both}
    candidates = [1, 2, 3]
    rows = []
    for name, x in fitsets.items():
        train = x[slices["train"]]
        for k in candidates:
            model = fit_pca(train, k)
            for period in ["train", "validation"]:
                sl = slices[period]
                sse, score = losses(x[sl], reconstruct(x[sl], model), model[0])
                rows.append(dict(model=name, k=k, period=period, sse=sse, reconstruction_r2=score))
    scores = pd.DataFrame(rows)
    selected = {}
    for name in fitsets:
        val = scores[(scores.model == name) & (scores.period == "validation")]
        # 验证集误差接近最优（不超过训练均值基准误差的2%）时优先选小K。
        x = fitsets[name]; valid = x[slices["validation"]]; train_mean = x[slices["train"]].mean(axis=0)
        baseline_sse = float(np.square(valid-train_mean).sum())
        cutoff = float(val.sse.min()) + 0.02 * baseline_sse
        selected[name] = int(val[val.sse <= cutoff].k.min())
    # 仅验证集选择 K 后，联合模型按市场分别报告测试期重构误差。
    rows_market, loadings, factor_scores = [], [], []
    for name, x in fitsets.items():
        model = fit_pca(x[slices["train"]], selected[name])
        feature_names = ([f"{m}_{f}" for m in MARKETS for f in FEATURES] if name == "joint" else FEATURES)
        for col, feature in enumerate(feature_names):
            loadings.append(dict(model=name, feature=feature, **{f"factor_{k+1}": float(model[1][col,k]) for k in range(selected[name])}))
        for i, values in enumerate((x-model[0]) @ model[1]):
            period = "train" if i < ntrain else "validation" if i < ntrain+nvalid else "test"
            factor_scores.append(dict(model=name, entry_date=pivot.index[i], period=period,
                                      **{f"factor_{k+1}": float(v) for k,v in enumerate(values)}))
        y = x[slices["test"]]; pred = reconstruct(y, model)
        ranges = [("index", slice(0,4)), ("equity", slice(4,8))] if name == "joint" else [(name.split("_")[0], slice(None))]
        for market, col in ranges:
            a, p, mu = y[:,col], pred[:,col], model[0][col]
            if name == "joint":
                a, p, mu = a/scale, p/scale, mu/scale
            sse, score = losses(a,p,mu)
            rows_market.append(dict(model=name, market=market, k=selected[name], test_sse=sse, test_reconstruction_r2=score))
    return scores, pd.DataFrame(rows_market), pd.DataFrame(loadings), pd.DataFrame(factor_scores), selected, split


def checks():
    base = dict(data_source="SIMULATED", contract_id="check", market="equity", option_type="call",
        entry_date=pd.Timestamp("2020-01-03"), exit_date=pd.Timestamp("2020-01-10"), maturity_days=30,
        delta=.5, moneyness=0, spot_entry=100., spot_exit=104., option_bid_entry=4.8,
        option_ask_entry=5.2, option_bid_exit=7.8, option_ask_exit=8.2, multiplier=100,
        volume_entry=10, dividend_per_share=0., cash_interest=0.)
    row = construct_returns(pd.DataFrame([base])).iloc[0]
    assert np.isclose(row.pnl_mid, 100) and np.isclose(row.return_mid, .01)
    assert np.isclose(row.option_spread_cost, 40) and np.isclose(row.return_option_spread_scenario, .006)
    missing = dict(base, option_bid_exit=np.nan)
    row = construct_returns(pd.DataFrame([missing])).iloc[0]
    assert row.status == "exit_unresolved" and pd.isna(row.return_mid)
    bad = dict(base, data_source="REAL")
    try:
        construct_returns(pd.DataFrame([bad]))
    except ValueError:
        pass
    else:
        raise AssertionError("应当拒绝真实数据直接进入模拟流程")


def main():
    checks()
    OUT.mkdir(exist_ok=True)
    raw = simulate(); result = construct_returns(raw); coeff, diag = managed(result)
    scores, market_scores, loadings, factors, selected, split = models(coeff)
    result.to_csv(OUT / "SIMULATED_合约与收益.csv", index=False, encoding="utf-8-sig")
    coeff.to_csv(OUT / "SIMULATED_特征管理组合.csv", index=False, encoding="utf-8-sig")
    diag.to_csv(OUT / "SIMULATED_矩阵诊断.csv", index=False, encoding="utf-8-sig")
    scores.to_csv(OUT / "SIMULATED_各K同期重构.csv", index=False, encoding="utf-8-sig")
    market_scores.to_csv(OUT / "SIMULATED_测试期分市场.csv", index=False, encoding="utf-8-sig")
    loadings.to_csv(OUT / "SIMULATED_因子载荷.csv", index=False, encoding="utf-8-sig")
    factors.to_csv(OUT / "SIMULATED_同期因子得分.csv", index=False, encoding="utf-8-sig")
    report = {"data": "SIMULATED - NOT EMPIRICAL", "rows": len(result),
              "status_counts": result.status.value_counts().to_dict(), "split": split,
              "selected_k_validation_only": selected, "test": "hand-calculated PnL, missing exit, reject real input: passed",
              "metric_warning": "contemporaneous reconstruction using realized same-period returns, not forecasting"}
    (OUT / "SIMULATED_运行摘要.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
