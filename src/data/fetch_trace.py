"""実ワークロードトレース(Alibaba cluster-trace-v2018 の batch_task)から、
ジョブの実行時間と規模の分布を取り出す。

公開トレースは8日分しかなく、締切の情報もない。そこで「1年分のタスク列」をそのまま使うのではなく、
ジョブの実行時間と規模(コア数)の実際の分布を取り出し、合成ワークロードの分布をそれで置き換える
(到着の時間変動と締切は合成のまま。論文ではこの点を明記する)。

使い方(Colab、約125MBのダウンロード):
  python -m src.data.fetch_trace
出力: data/processed/trace_alibaba2018_jobs.csv(列 duration_h, cores)
学習時: python -m src.train ... --realistic --trace data/processed/trace_alibaba2018_jobs.csv

ダウンロード先URLは公式リポジトリの fetchData.sh に書かれているもの。公式にはアンケート回答後に
ダウンロードすることになっている: https://github.com/alibaba/clusterdata/tree/master/cluster-trace-v2018
"""
import tarfile

import numpy as np
import pandas as pd
import requests

from .common import PROCESSED, RAW

URL = "http://aliopentrace.oss-cn-beijing.aliyuncs.com/v2018Traces/batch_task.tar.gz"
COLS = ["task_name", "instance_num", "job_name", "task_type", "status", "start_time", "end_time", "plan_cpu", "plan_mem"]


def download(dest):
    if dest.exists():
        return
    with requests.get(URL, stream=True, timeout=120) as r:
        r.raise_for_status()
        with open(dest, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)


def jobs_from_tasks(df):
    """タスク表 → ジョブごとの実行時間 [h] と最大同時コア数。正常終了したジョブだけ。"""
    df = df[(df.status == "Terminated") & (df.end_time > df.start_time) & (df.start_time > 0)].copy()
    df["cores"] = df.instance_num.clip(lower=1) * df.plan_cpu.fillna(100) / 100
    g = df.groupby("job_name").agg(start=("start_time", "min"), end=("end_time", "max"), cores=("cores", "max"))
    g["duration_h"] = (g.end - g.start) / 3600
    return g.loc[(g.duration_h > 0) & (g.cores > 0), ["duration_h", "cores"]].reset_index(drop=True)


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    tgz = RAW / "batch_task.tar.gz"
    download(tgz)
    with tarfile.open(tgz) as t:
        member = [m for m in t.getmembers() if m.name.endswith(".csv")][0]
        df = pd.read_csv(t.extractfile(member), header=None, names=COLS)
    jobs = jobs_from_tasks(df)
    out = PROCESSED / "trace_alibaba2018_jobs.csv"
    jobs.to_csv(out, index=False)
    q = jobs.duration_h.quantile([0.5, 0.9, 0.99])
    print(f"ジョブ {len(jobs):,} 件。実行時間 中央値 {q[0.5]*60:.1f}分, 90% {q[0.9]:.2f}h, 99% {q[0.99]:.2f}h, "
          f"平均 {jobs.duration_h.mean():.2f}h。コア数 中央値 {jobs.cores.median():.0f}, 平均 {jobs.cores.mean():.0f}")
    print(f"保存: {out}")


if __name__ == "__main__":
    main()
