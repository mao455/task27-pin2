# Pin2 使用指引

1. 用装好 requirements.txt 的 Python 执行 `python probe.py selftest`。无历史库时会报告 synthetic。用 `python probe.py fields` 查看可计算的指标。
2. 先写下希望检查的可见变化、观察区间和会改变研究决定的证据。按 [输入格式](README.md) 准备同协议顶视片段，运行 `python probe.py analyze clip.npz`。
3. 按拍号检查两端和中间帧。必要时用 `python pair.py clip.npz` 诊断参考中心改变时结果是否敏感。若有合法第二机位，独立核对身份、遮挡和运动方向。
4. 若有兼容的本地历史库，可用 `python probe.py analyze clip.npz --nearest 3` 找其他片段，参考帧每五拍一张、跨度 5 至 240 拍。相似性按八个二维几何量的均方根差排序。外部片段只自动排除解码像素完全相同的已知来源。每族最多返回一条，按结果的 review_args 和 --out 新目录导出证据。
5. 记录版本、输入、时间、复核情况与反例。unknown 保留为缺测，unsupported 表示输入或所需数据不适用。单次排名、重叠窗口和几像素差异都不能用来断言动作因果。
