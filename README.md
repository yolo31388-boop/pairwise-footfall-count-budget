# pairwise-footfall-count-budget

## 场景

门店摄像头做客流统计，门口两个人并排走过只算了一个

## 说明

这是一个业务项目，入口在 ai/pipeline.py。请根据需求修复现有实现，并保持现有目录结构与接口约定。

## 接口

- prepare(items)：可选的批量预处理。
- process(batch, options=None)：处理一批业务记录，返回与 batch 等长的结果列表。
- reset()：清理跨批状态。
