# 拠点を差し替えた再実験(2026-10-17)

季節によって最も低炭素な拠点が入れ替わる3拠点(`config/sites_v2.yaml`)で、2023年学習 → 2024年通年評価をやり直した。
DC1 Spokane, WA(AVA)・DC2 Santa Clara, CA(CISO)・DC3 Charlotte, NC(DUK)。条件は主結果と同じ(`--realistic --hourly`、再エネ50%、違反ペナルティ5、800エピソード)。
データ: `data/processed_v2/`(EIA-930 一括CSVから `src/data/eia_bulk.py` で作成)。学習済みモデル: `results/v2_xyear_load06`, `results/v2_xyear_load08`。

## 結果(完了タスクあたりCO2 [kg]、3シード平均)
| 負荷 | 発生地域で実行 | ラウンドロビン | 炭素貪欲法 | MAPPO | 先読みあり最適解 | MAPPO対貪欲法 | 最適解対貪欲法 | 違反率 貪欲法/MAPPO |
|---|---|---|---|---|---|---|---|---|
| 0.6 | 56.94 | 57.42 | 54.92 | 55.28 | 49.52 | +0.7%(+0.1〜+1.3) | −9.8% | 0.02% / 0.02% |
| 0.8 | 49.64 | 49.90 | 48.70 | 48.55 | 45.82 | −0.3%(−0.7〜+0.0) | −5.9% | 0.43% / 0.32% |

(旧3拠点では MAPPO対貪欲法 −3.0%(負荷0.6)/ −1.5%(負荷0.8)。`results/analysis_2026-10-17/README.md`)

## 季節性(`season_v2_load*.json`, `season_v2_load*.png`)
- 最も低炭素な拠点は月で入れ替わる: 5月はSpokaneが100%の時間、3月はSanta Clara 60%、11月はCharlotte 64%
- 炭素貪欲法・MAPPO・最適解の月別割当先はどれも同じように季節で動く(例: 負荷0.6でSpokaneへの割合 3月 28/23/27% → 5月 66/57/60%)
- その時間に最も低炭素なDCへ割り当てた割合: 負荷0.6 貪欲法60%・MAPPO61%・最適解62%、負荷0.8 47%・50%・49%
- つまり季節の入れ替わりには貪欲法も自然についていく。最適解との差(約6〜10%)は「どの拠点か」ではなく、1日の中の時間ずらしと各DCの再エネ余剰の使い方から来ていると考えられる(推測、未検証)
- 旧3拠点でMAPPOが勝っていたのは「常に最も低炭素なDC1が空くのを待つ」動きで、拠点の順位が毎時入れ替わる組では待つ価値が小さくなる

## 再現方法
```
SITES_CONFIG=config/sites_v2.yaml DATA_RAW=raw_v2 DATA_PROCESSED=processed_v2 ...   # データ作成
python -m src.train --algo mappo --hourly --realistic --reward relative --violation-penalty 5 --lr 1e-3 --episodes 800 --res-coverage 0.5 --load 0.6 --env-glob "data/processed_v2/env_DC{}_2023.csv" --test-env-glob "data/processed_v2/env_DC{}_2024.csv" --eval-start 0 --eval-hours 8784 --seed 0 --out results/v2_xyear_load06
python -m src.run_baselines_xyear --sites v2 --load 0.6 --res 0.5 --out results/analysis_v2_2026-10-17
python -m src.oracle_lp --sites v2 --load 0.6 --res 0.5 --seed 0 --out results/analysis_v2_2026-10-17
python -m src.season_v2 --dir results/analysis_v2_2026-10-17 --load 0.6
```
