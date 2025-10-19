# app.py — Shiny for Python dashboard for your CSV
import re
import time
import traceback
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # <--- add this line
import matplotlib.pyplot as plt
from shiny import App, ui, render, reactive



# ========= helpers =========
def _clean_names(cols):
    # "Log upload date" -> "log_upload_date"; "Flight duration [min]" -> "flight_duration_min"
    cleaned = []
    for c in cols:
        c = str(c).strip().lower()
        c = re.sub(r"\s+", "_", c)               # spaces -> _
        c = re.sub(r"[^\w]+", "_", c)            # punctuation -> _
        c = re.sub(r"_+", "_", c).strip("_")     # collapse repeats / trim
        cleaned.append(c)
    return cleaned

def _parse_dt(col: pd.Series) -> pd.Series:
    # Try common formats first; fall back to generic parsing.
    fmts = [
        "%B %d, %Y, %H:%M",
        "%B %d, %Y, %H:%M:%S",
        "%Y-%m-%d %H:%M",
        "%Y-%m-%d %H:%M:%S",
        "%d-%m-%Y %H:%M",
        "%d.%m.%Y %H:%M",
    ]
    for fmt in fmts:
        s = pd.to_datetime(col, format=fmt, errors="coerce")
        if s.notna().sum() >= max(1, int(0.6 * len(s))):
            return s
    return pd.to_datetime(col, errors="coerce")

def read_csv_safely(path: str) -> pd.DataFrame:
    """
    Robust CSV reader for fields that contain commas (e.g. 'September 29, 2025, 14:48').
    - respects quoted fields
    - cleans column names
    - parses datetime columns if present
    - coerces numeric columns heuristically
    """
    df = pd.read_csv(
        path,
        quotechar='"',
        skipinitialspace=True,
        dtype=str,
        encoding_errors="ignore",
    )
    df.columns = _clean_names(df.columns)
    # strip whitespace in all string cells
    df = df.apply(lambda col: col.map(lambda x: x.strip() if isinstance(x, str) else x))



    for candidate in ["flight_date", "log_upload_date", "upload_date", "date", "timestamp"]:
        if candidate in df.columns:
            df[candidate] = _parse_dt(df[candidate])

    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            continue
        sample = df[col].dropna().astype(str).head(60)
        if len(sample) and sample.str.match(r"^-?\d+([.,]\d+)?$").mean() > 0.6:
            df[col] = pd.to_numeric(df[col].str.replace(",", ".", regex=False), errors="coerce")

    return df

# ========= UI =========
app_ui = ui.page_fluid(
    ui.h3("Flight Logs Dashboard"),
    ui.input_file("csv", "Upload CSV", multiple=False, accept=[".csv"]),
    ui.row(
        ui.column(6, ui.input_date_range("dater", "Flight date range")),
        ui.column(6, ui.input_text("search", "Search (kite / uploader)", placeholder="type to filter…")),
    ui.input_checkbox("only_ntp", "Show only rows with tag: no_tether_power", value=False),

    ),
    ui.hr(),

    # KPIs
    ui.layout_column_wrap(
        
        ui.card(ui.h4("Flights"), ui.output_text("kpi_flights")),
        ui.card(ui.h4("Avg duration (min)"), ui.output_text("kpi_avg_dur")),
        ui.card(ui.h4("Unique kites"), ui.output_text("kpi_kites")),
        ui.card(ui.h4("Rows shown"), ui.output_text("kpi_rows")),
        width=3,

    ),

    ui.hr(),

    # >>> Big scrollable Data preview
    ui.card(
    ui.h4("Data preview"),
    ui.div(
        ui.output_data_frame("preview"),
        style="width:100%; height:600px; overflow:auto;"
    ),
),


    ui.hr(),
    ui.h4("Plots"),
    ui.output_plot("ts_plot"),
    ui.output_plot("dur_hist"),
    ui.output_plot("scatter"),

    ui.hr(),
    ui.h4("Summaries"),
    ui.output_data_frame("summary_kite"),
    ui.output_data_frame("summary_uploader"),

    ui.hr(),
    ui.download_button("dl_clean", "Download cleaned CSV"),
    ui.output_data_frame("na_report"),
    ui.hr(),
    ui.output_text_verbatim("info"),
)



# ========= server =========

def server(input, output, session):
    # ---- single reactive data source ----------------------------------------
    @reactive.Calc
    def filtered_df():
        t0 = time.time()
        try:
            file = input.csv()
            if not file:
                print("[filtered_df] no file")
                return pd.DataFrame()

            df = read_csv_safely(file[0]["datapath"])

            # Normalize headers so SCF/GSE/OGF -> scf/gse/ogf, etc.
            df.columns = df.columns.str.strip().str.lower()
            print(f"[filtered_df] loaded: {df.shape}, cols={list(df.columns)[:12]}")

            # --- tag filter: SHOW ONLY rows containing 'no_tether_power' in scf/gse/ogf
            only_ntp = bool(input.only_ntp())  # checkbox in UI
            if only_ntp:
                tag_cols = [c for c in ["scf", "gse", "ogf"] if c in df.columns]
                print(f"[filtered_df] only_ntp ON; tag_cols={tag_cols}")
                if tag_cols:
                    sep = r"[,\s;|/]+"

                    def norm_token(tok: str) -> str:
                        t = str(tok).strip().lower().replace("\u00A0", " ")
                        t = re.sub(r"[\s_]+", "_", t)
                        t = re.sub(r"^_+|_+$", "", t)
                        return t

                    target = "no_tether_power"
                    has_any = pd.Series(False, index=df.index)
                    for col in tag_cols:
                        s = df[col].fillna("").astype(str)
                        col_has = s.str.split(sep).apply(
                            lambda toks: any(norm_token(t) == target for t in toks if t)
                        )
                        has_any |= col_has

                    before = len(df)
                    df = df[has_any]
                    print(f"[filtered_df] ntp rows: {len(df)} / {before}")

            # --- date filter (apply only if picker overlaps data)
            start_end = input.dater()
            if (
                start_end and len(start_end) == 2
                and "flight_date" in df.columns
                and df["flight_date"].notna().any()
            ):
                start, end = start_end
                data_min = df["flight_date"].min().date()
                data_max = df["flight_date"].max().date()
                s = pd.to_datetime(start).date()
                e = pd.to_datetime(end).date()
                if not (e < data_min or s > data_max):
                    mask = df["flight_date"].between(
                        pd.to_datetime(start), pd.to_datetime(end), inclusive="both"
                    )
                    before = len(df); df = df[mask]
                    print(f"[filtered_df] date filter: {before} -> {len(df)}")
                else:
                    print("[filtered_df] date filter skipped (no overlap)")

            # --- text search
            q = (input.search() or "").strip().lower()
            if q:
                cols = [c for c in ["kite", "uploader_gs", "uploader", "pilot"] if c in df.columns]
                if cols:
                    before = len(df)
                    df = df[
                        df[cols]
                        .apply(lambda r: r.astype(str).str.lower().str.contains(q, na=False))
                        .any(axis=1)
                    ]
                    print(f"[filtered_df] text '{q}': {before} -> {len(df)}")
                else:
                    print(f"[filtered_df] text '{q}' but no searchable cols")

            print(f"[filtered_df] done in {time.time()-t0:.3f}s -> {df.shape}")
            return df.reset_index(drop=True)

        except Exception as e:
            print("[filtered_df] ERROR:", e)
            traceback.print_exc()
            return pd.DataFrame()

    # ---- KPIs ---------------------------------------------------------------
    @render.text
    def kpi_flights():
        df = filtered_df()
        return "—" if df.empty else f"{len(df):,}"

    @render.text
    def kpi_rows():
        df = filtered_df()
        return "—" if df.empty else f"{len(df):,}"

    @render.text
    def kpi_avg_dur():
        df = filtered_df()
        col = next((c for c in ["flight_duration_min", "duration_min", "duration"] if c in df.columns), None)
        if df.empty or not col:
            return "n/a"
        return f"{pd.to_numeric(df[col], errors='coerce').mean():.1f}"

    @render.text
    def kpi_kites():
        df = filtered_df()
        if df.empty or "kite" not in df:
            return "n/a"
        return f"{df['kite'].nunique()}"

    # ---- Data preview -------------------------------------------------------
    @render.data_frame
    def preview():
        try:
            return filtered_df()
        except Exception as e:
            print("[preview] ERROR:", e); traceback.print_exc()
            return pd.DataFrame()

    # ---- Plots --------------------------------------------------------------
    @render.plot
    def ts_plot():
        try:
            df = filtered_df()
            col_dur = next((c for c in ["flight_duration_min", "duration_min", "duration"] if c in df.columns), None)
            if df.empty or "flight_date" not in df or not col_dur:
                fig, ax = plt.subplots(); ax.text(0.5,0.5,"No time series",ha="center"); ax.axis("off"); return fig
            d = df.dropna(subset=["flight_date"]).sort_values("flight_date")
            y = pd.to_numeric(d[col_dur], errors="coerce"); x = d["flight_date"]
            fig, ax = plt.subplots(); ax.plot(x, y, marker="o", linewidth=1)
            ax.set_title("Flight duration over time"); ax.set_xlabel("Flight date"); ax.set_ylabel("Duration (min)")
            fig.autofmt_xdate(); return fig
        except Exception as e:
            print("[ts_plot] ERROR:", e); traceback.print_exc()
            fig, ax = plt.subplots(); ax.text(0.5,0.5,"Plot error",ha="center"); ax.axis("off"); return fig

    @render.plot
    def dur_hist():
        try:
            df = filtered_df()
            col = next((c for c in ["flight_duration_min", "duration_min", "duration"] if c in df.columns), None)
            if df.empty or not col:
                fig, ax = plt.subplots(); ax.text(0.5,0.5,"No histogram",ha="center"); ax.axis("off"); return fig
            x = pd.to_numeric(df[col], errors="coerce").dropna()
            fig, ax = plt.subplots(); ax.hist(x, bins=20)
            ax.set_title("Distribution of flight durations"); ax.set_xlabel("Minutes"); ax.set_ylabel("Count")
            return fig
        except Exception as e:
            print("[dur_hist] ERROR:", e); traceback.print_exc()
            fig, ax = plt.subplots(); ax.text(0.5,0.5,"Plot error",ha="center"); ax.axis("off"); return fig

    @render.plot
    def scatter():
        try:
            df = filtered_df()
            xcol = next((c for c in ["flight_gs", "gs", "ground_speed"] if c in df.columns), None)
            ycol = next((c for c in ["flight_duration_min", "duration_min", "duration"] if c in df.columns), None)
            if df.empty or not xcol or not ycol:
                fig, ax = plt.subplots(); ax.text(0.5,0.5,"No scatter",ha="center"); ax.axis("off"); return fig
            x = pd.to_numeric(df[xcol], errors="coerce"); y = pd.to_numeric(df[ycol], errors="coerce")
            m = x.notna() & y.notna(); x, y = x[m], y[m]
            fig, ax = plt.subplots(); ax.scatter(x, y, alpha=0.7)
            if len(x) >= 2:
                b1, b0 = np.polyfit(x, y, 1); xs = np.linspace(x.min(), x.max(), 100); ax.plot(xs, b1*xs + b0)
            ax.set_title("Duration vs Ground Speed"); ax.set_xlabel(xcol); ax.set_ylabel(ycol)
            return fig
        except Exception as e:
            print("[scatter] ERROR:", e); traceback.print_exc()
            fig, ax = plt.subplots(); ax.text(0.5,0.5,"Plot error",ha="center"); ax.axis("off"); return fig

    # ---- Summaries ----------------------------------------------------------
    @render.data_frame
    def summary_kite():
        df = filtered_df()
        col = "kite"
        dur = next((c for c in ["flight_duration_min", "duration_min", "duration"] if c in df.columns), None)
        if df.empty or col not in df or not dur:
            return pd.DataFrame()
        tmp = (
            df.assign(**{dur: pd.to_numeric(df[dur], errors="coerce")})
              .groupby(col, dropna=False)
              .agg(flights=(col, "count"), avg_duration=(dur, "mean"), total_duration=(dur, "sum"))
              .reset_index()
              .sort_values("flights", ascending=False)
        )
        return tmp

    @render.data_frame
    def summary_uploader():
        df = filtered_df()
        col = next((c for c in ["uploader_gs", "uploader", "pilot"] if c in df.columns), None)
        dur = next((c for c in ["flight_duration_min", "duration_min", "duration"] if c in df.columns), None)
        if df.empty or not col or not dur:
            return pd.DataFrame()
        tmp = (
            df.assign(**{dur: pd.to_numeric(df[dur], errors="coerce")})
              .groupby(col, dropna=False)
              .agg(flights=(col, "count"), avg_duration=(dur, "mean"))
              .reset_index()
              .sort_values("flights", ascending=False)
        )
        return tmp

    # ---- Download & NA report ----------------------------------------------
    @render.download(filename="cleaned.csv")
    def dl_clean():
        file = input.csv()
        if not file:
            yield ""
            return
        df = filtered_df()
        yield df.to_csv(index=False)

    @render.data_frame
    def na_report():
        df = filtered_df()
        if df.empty:
            return pd.DataFrame()
        rep = df.isna().mean().rename("pct_missing").to_frame()
        rep["pct_missing"] = (rep["pct_missing"] * 100).round(1)
        rep = rep.sort_values("pct_missing", ascending=False).reset_index().rename(columns={"index": "column"})
        return rep

    @render.text
    def info():
        file = input.csv()
        if not file:
            return "No file uploaded yet."
        df = filtered_df()
        cols = ", ".join(df.columns)
        dts = [c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c])]
        return (
            f"Rows: {len(df):,}  |  Columns: {df.shape[1]}\n"
            f"Columns: {cols}\n"
            f"Detected datetimes: {dts}"
        )


app = App(app_ui, server)


