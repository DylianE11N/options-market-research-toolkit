# 期权金融研究工具箱

本项目整理了两条课程研究流程：

1. **双市场共同因子**：可以先根据已配对的报价计算简化的固定Delta对冲收益，再对合约收益做特征加权回归，比较指数单独、个股单独与联合PCA的同期重构。
2. **事件与期权报价变化**：将事件前一交易日与事件当日的同一合约匹配，按期权类型均衡汇总买卖价差变化，并计算事件层面的描述性回归。

`src/` 提供可换数据的简化入口；`legacy/原始研究脚本/` 保存两条研究线的历史分析程序供对照。它们是不同版本：简化入口**不承诺与原论文全部筛选、控制变量、统计口径和结果相同**，尤其事件研究入口只做单变量HC3回归，不实现原研究全部控制变量、子样本和稳健性表。示例是程序生成的虚构数据，不可用于声称真实市场结论。

## 快速开始

需要 Python 3.10 或更新版本（本次在 Windows 上使用 Python 3.12 测试；其他系统未验证）。在项目根目录执行：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python examples/generate_demo.py
python src/hedged_return.py --input examples/synthetic_data/paired_quote_example.csv --output outputs/demo_paired_returns.csv
python src/factor_model.py --input examples/synthetic_data/factor_contract_returns.csv --output outputs/demo_factor --k 2
python src/event_study.py --options examples/synthetic_data/event_options.csv --events examples/synthetic_data/events.csv --calendar examples/synthetic_data/calendar.csv --actions examples/synthetic_data/actions.csv --output outputs/demo_event --min-symbols 2
python -m unittest discover -s tests -v
```

macOS/Linux 使用 `source .venv/bin/activate`。如果 PowerShell 禁止执行激活脚本，也可以直接调用 `.venv\Scripts\python.exe`。输出在 `outputs/`；该目录默认由 `.gitignore` 排除。生成器的日期、价格和代码都是模拟数据，事件日期不代表实际交易日历或真实会议。

## 替换为自己的数据

详细格式见[数据字典与准备说明](docs/数据格式与替换.md)。将已获授权的数据放在项目外或被忽略的 `local_data/`，按以下例子指定路径：

```powershell
python src/factor_model.py --input local_data/my_contract_returns.csv --output outputs/my_factor --k 2
python src/event_study.py --options local_data/options.csv --events local_data/events.csv --calendar local_data/calendar.csv --actions local_data/actions.csv --output outputs/my_event --min-symbols 3
```

- 若已有正确配对的入场/退出报价、Delta、对冲工具价格和股息，可以先运行 `python src/hedged_return.py --input local_data/paired_quotes.csv --output local_data/my_contract_returns.csv`，再运行上述因子入口。该程序不会替你完成原始行情的配对或验证交割物。
- 各入口接收**不同的标准化输入**，不是直接读取任意供应商的原始压缩包。用户须先自行完成字段映射、单位统一和数据许可检查。
- 事件代码根据提供的交易日历找事件前一个交易日，并按 `contract_id` 做事后匹配；企业行动表是必填项，即使已确认无事件也要提供表头。事件前后数据必须为相互可比的报价时点，合约调整、提前行权和快照时区须由使用者核查。
- 缺失退出报价会造成条件匹配选择偏差。事件回归是小样本描述性关系，不会自动排除并发公告，也不自动证明因果。冲击标准化使用全部入选事件，是事后描述性分析。
- 共同因子得分使用待解释时段的实际收益，仅用于**同期重构**；不是事前预测或可执行策略。训练/验证/测试必须按时间顺序排列，程序要求前段退出日期严格早于后段入场日期。
- 代码不提供金融建议，也不代表原研究的严格复现。变量定义、权重、时间边界、交易成本和许可均须根据新研究重新制定。

## 目录

```text
src/                 两条可传入数据的简化分析入口
examples/            虚构示例数据及生成代码
tests/               输入、时序及计算一致性检查
docs/                数据字段、替换步骤、范围和原数据来源
legacy/原始研究脚本/  保留的原研究执行脚本，包含原研究固定样本假设
requirements.txt     两个简化入口依赖
requirements-legacy.txt  历史脚本可能需要的额外依赖
```

关于原研究代码和私人数据如何对应，见[历史脚本使用与范围](docs/历史脚本使用说明.md)。历史脚本并非通用API，部分依赖特定历史目录、文件名、事件日期、交易日历或供应商格式；直接换个CSV路径不一定能运行。

## 数据与许可

项目**不包含第三方真实原始行情、基于真实行情生成的逐笔文件、私人材料或课程论文**。因数据提供方可能限制再分发，运行真实数据须由使用者自行从来源获取并确认其许可；公开可下载不必然意味着可重新上传。来源及链接见[数据来源与许可](docs/数据来源与许可.md)。

本项目代码开源许可尚未由权利人指定，因此没有自动添加 MIT 或其他许可证；是否公开授权及具体条款请由权利人确定。第三方数据、第三方库和历史研究材料各自受相应许可约束，不因代码仓库而获得再分发授权。上传前请检查将要提交的文件，尤其 `git status`、输出、配置、路径与个人信息。
