# 仅供 QuantConnect 云端 Research Notebook 手动运行；本机尚未验证、未登录。
# 文档：https://www.quantconnect.com/docs/v2/research-environment/datasets/index-options/universes
# 文档：https://www.quantconnect.com/docs/v2/research-environment/datasets/equity-options/universes
# 这是字段探测，不是完整研究，不会下单、自动下载全量数据或报告实证结果。
from AlgorithmImports import *
from datetime import datetime

qb = QuantBook()
start = datetime(2020, 1, 6)
end = datetime(2020, 1, 11)
spx = qb.add_index("SPX", Resolution.MINUTE).symbol
spx_option = qb.add_index_option(spx)
aapl_option = qb.add_option("AAPL")

for label, option in [("SPX index option", spx_option), ("AAPL equity option", aapl_option)]:
    try:
        history = qb.history(option.symbol, start, end, flatten=True)
        print("\n", label, "shape:", history.shape)
        print("columns:", list(history.columns))
        print("index names:", history.index.names)
        print(history.head(3))
    except Exception as exc:
        print(label, "retrieval error:", type(exc).__name__, str(exc))

# 如需 bid/ask，按官方文档对选定合约另请求 quote history；本例未验证。
# 请先确认希腊字母数据的时点，尤其官方文档说明某些 universe Greeks 取前一交易日。
