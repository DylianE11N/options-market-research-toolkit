"""Pre-specified course exercise; repeated test evaluation is exploratory."""
import importlib.util
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('course_model', ROOT / '01_特征管理组合与三模型.py')
model = importlib.util.module_from_spec(spec)
spec.loader.exec_module(model)

def main():
    data = pd.read_csv(model.SRC, parse_dates=['entry_date', 'exit_date', 'expiration'], low_memory=False)
    cases = [
        ('基准_未计成本和融资', None, False),
        ('期权价差情景', 'option_spread_scenario_return', False),
        ('融资简化情景', 'return_plus_financing_sensitivity', False),
        ('初始剩余期限不超过180天', None, True),
    ]
    outputs = []
    validation = []
    for label, column, short_only in cases:
        sample = data.copy()
        if short_only:
            sample = sample.loc[sample.maturity_days <= 180].copy()
        if column:
            sample['gross_return_spot_notional'] = sample[column]
        coefficients = model.portfolio_coefficients(sample)
        val, test, _, _, _ = model.evaluate(coefficients)
        test.insert(0, 'scenario', label)
        test['n_eligible_matched_all_splits'] = int(((sample.status == 'ok_provisional') & sample.split.isin(['train', 'validation', 'test'])).sum())
        val.insert(0, 'scenario', label)
        outputs.append(test)
        validation.append(val)
    result = pd.concat(outputs, ignore_index=True)
    result.to_csv(model.OUT / '真实数据_探索性敏感性比较.csv', index=False, encoding='utf-8-sig')
    pd.concat(validation, ignore_index=True).to_csv(model.OUT / '真实数据_敏感性验证期K比较.csv', index=False, encoding='utf-8-sig')
    print(result.to_string(index=False))

if __name__ == '__main__':
    main()
