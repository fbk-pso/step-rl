from abc import ABC
from pathlib import Path
import pandas as pd


class TracesLoader:

    def __init__(self, csv_path: Path):
        self._csv_path = csv_path
        self._raw_traces: pd.DataFrame = None

    @property
    def traces(self):
        if self._raw_traces is None:
            df = pd.read_csv(self._csv_path)
            df.columns = df.columns.str.strip()
            df["solved"] = df["solved"].astype(str).str.strip().str.lower() == "true"
            df = df[["problem_id", "solved", "trace"]].astype({
                "problem_id": "int64",
                "solved": "bool"
            })
            print(df.dtypes)
            print(type(df["solved"].dtype))

            df["trace"] = df["trace"].str.strip().str.split("|").apply(tuple)
            self._raw_traces = df[["problem_id", "solved", "trace"]]
            #print(self._raw_traces)

        return self._raw_traces
