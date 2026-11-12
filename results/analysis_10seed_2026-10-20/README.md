# 主結果の10シード化(2026-10-20)

主結果4条件(負荷0.6・再エネ25/50/100%、負荷0.8・再エネ50%)にシード5〜9を追加した。シード0〜4は analysis_2026-10-17、シード5〜9の比較(baselines_*.json)と最適解(oracle_*.json)はこのフォルダ。学習済みモデルは各 results/realistic_fluid_xyear_* に seed5〜9 として追加。

- seeds10_full.csv: 10シード全部の各方法のCO2と違反率(待つ貪欲法・予測つき待つ貪欲法は学習時の評価 eval.json から。炭素貪欲法とMAPPOの値は baselines と一致を確認)
- seeds10_table.csv: 検定に使った表
- 検定の結果: /mnt/project-files/thesis-results/significance_2026-10-20.md
- 回数は事前に10と決め、追加分もすべて含めた。

| 条件 | MAPPO対貪欲法 | Holm補正後p | 勝ち | 最適解対貪欲法 | 埋めた割合 |
|---|---|---|---|---|---|
| 負荷0.6・再エネ25% | −1.6% | 0.019 | 8/10 | −7.8% | 20% |
| 負荷0.6・再エネ50% | −1.9% | 0.012 | 9/10 | −13.9% | 13% |
| 負荷0.6・再エネ100% | −3.4% | 0.0003 | 10/10 | −22.7% | 15% |
| 負荷0.8・再エネ50% | −1.2% | 0.007 | 8/10 | −9.2% | 14% |

再現: scratchpad の train_s59.sh(学習・比較)、oracle10.sh(最適解)と同じコマンド。`python -m src.run_baselines_xyear --load 0.6 --res 0.5 --seeds 5,6,7,8,9 --out <dir>`、`python -m src.oracle_lp --load 0.6 --res 0.5 --seed 5 --out <dir>`。
