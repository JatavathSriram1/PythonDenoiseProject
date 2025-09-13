"""
Dynamic CSV Dashboard - Streamlit (with CLI fallback)

This single-file script was updated to *gracefully handle environments where Streamlit is not installed*.

Behavior:
- If `streamlit` is available the original interactive dashboard runs unchanged (Streamlit UI).
- If `streamlit` is NOT available the script falls back to a CLI mode that:
  - Loads a CSV file provided with `--csv` (or uses a small sample if not provided)
  - Writes `summary_stats.csv` (descriptive statistics)
  - Writes `schema.csv` (dtypes, non-null counts, unique counts)
  - Writes `corr_heatmap.png` (correlation heatmap when numeric columns exist)
  - Writes several Plotly HTML charts (histogram, bar, scatter) into an `outputs/` folder
  - Optionally generates a profiling HTML report if `ydata_profiling` is installed

This makes the file runnable in environments that do not have Streamlit installed.  The CLI mode also prints clear instructions on how to install missing dependencies if any import fails.

Usage (GUI):
    pip install streamlit
    streamlit run streamlit_dynamic_csv_dashboard.py

Usage (CLI fallback):
    python streamlit_dynamic_csv_dashboard.py --csv path/to/data.csv --outdir outputs

"""

from __future__ import annotations
import sys
import os
import argparse
from io import BytesIO
import traceback

# Attempt to import Streamlit. If unavailable, continue in CLI mode.
try:
    import streamlit as st
    STREAMLIT_AVAILABLE = True
except Exception:
    st = None
    STREAMLIT_AVAILABLE = False

# Common imports used by both modes. If any of these are missing we'll provide a helpful message.
_missing_modules = []
try:
    import pandas as pd
except Exception:
    pd = None
    _missing_modules.append('pandas')
try:
    import numpy as np
except Exception:
    np = None
    _missing_modules.append('numpy')
try:
    import plotly.express as px
    import plotly.graph_objects as go
except Exception:
    px = None
    go = None
    _missing_modules.append('plotly')
try:
    import matplotlib.pyplot as plt
except Exception:
    plt = None
    _missing_modules.append('matplotlib')
try:
    import seaborn as sns
except Exception:
    sns = None
    _missing_modules.append('seaborn')

# Optional modules
try:
    from ydata_profiling import ProfileReport
except Exception:
    ProfileReport = None

# Provide a compatibility cache decorator: use st.cache_data if available, otherwise a no-op decorator.
def _no_op_cache(func):
    return func

if STREAMLIT_AVAILABLE:
    cache_data = getattr(st, 'cache_data', _no_op_cache)
else:
    cache_data = _no_op_cache

# Helpers
@cache_data
def load_csv_from_path(path: str | os.PathLike):
    """Load CSV robustly from a filesystem path."""
    if pd is None:
        raise ImportError('pandas is required to load CSV files.')
    return pd.read_csv(path)

@cache_data
def basic_stats(df: 'pd.DataFrame') -> 'pd.DataFrame':
    return df.describe(include='all').transpose()

def detect_datetime_cols(df: 'pd.DataFrame') -> list:
    dt_cols = []
    for c in df.columns:
        try:
            if np.issubdtype(df[c].dtype, np.datetime64):
                dt_cols.append(c)
                continue
        except Exception:
            pass
        # try parse small sample
        try:
            sample = df[c].dropna().astype(str).head(20)
            if len(sample) == 0:
                continue
            parsed = pd.to_datetime(sample, infer_datetime_format=True, errors='coerce')
            if parsed.notnull().sum() > 0:
                dt_cols.append(c)
        except Exception:
            pass
    return list(dict.fromkeys(dt_cols))

def save_dataframe_csv(df: 'pd.DataFrame', path: str):
    df.to_csv(path, index=False)

def ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)

def save_plotly_html(fig, path: str):
    try:
        fig.write_html(path, include_plotlyjs='cdn')
    except Exception as e:
        print(f"Failed to write interactive HTML for chart to {path}: {e}")

def save_corr_heatmap_png(df: 'pd.DataFrame', path: str):
    if plt is None or sns is None:
        print("matplotlib or seaborn not available; cannot save correlation heatmap PNG.")
        return
    num_df = df.select_dtypes(include=[np.number])
    if num_df.shape[1] < 2:
        print("Not enough numeric columns for correlation heatmap.")
        return
    corr = num_df.corr()
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(corr, annot=True, fmt='.2f', cmap='vlag', ax=ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)

# ------------------ CLI fallback mode ------------------

def run_cli_mode(args: argparse.Namespace):
    """Non-interactive fallback that generates files instead of a Streamlit app."""
    print("Running in CLI fallback mode (Streamlit not available).\n")

    # Check for required modules
    if _missing_modules:
        print("The following Python modules appear to be missing:")
        for m in _missing_modules:
            print(f"  - {m}")
        print("\nPlease install the required dependencies, e.g.:\n  pip install pandas numpy plotly matplotlib seaborn\n")
        # We continue to attempt to run where possible, but many operations will fail without these packages.

    outdir = args.outdir or 'outputs'
    ensure_dir(outdir)

    # Load data
    if args.csv:
        if not os.path.exists(args.csv):
            print(f"CSV path does not exist: {args.csv}")
            return
        try:
            df = load_csv_from_path(args.csv)
        except Exception as e:
            print(f"Failed to load CSV: {e}")
            traceback.print_exc()
            return
    else:
        # Provide a small sample dataset when not supplied
        if sns is not None:
            try:
                df = sns.load_dataset('iris')
                print("Loaded sample 'iris' dataset from seaborn.")
            except Exception:
                df = None
        else:
            df = None
        if df is None:
            # minimal handmade sample
            print("No CSV provided and seaborn not available — creating a tiny sample dataset.")
            import random
            df = pd.DataFrame({
                'id': list(range(1, 51)),
                'value': [random.gauss(50, 15) for _ in range(50)],
                'category': ["A" if i%3==0 else ("B" if i%3==1 else "C") for i in range(50)],
                'date': pd.date_range('2020-01-01', periods=50, freq='D')
            })

    print(f"Data loaded: {len(df)} rows, {len(df.columns)} columns\n")

    # Clean column names
    df.columns = [str(c) for c in df.columns]

    # Basic fixes: convert numeric-like columns
    for c in df.select_dtypes(include=['object']).columns:
        try:
            sample = df[c].dropna().astype(str).head(100)
            if len(sample) > 0:
                numeric_like = sample.str.replace(',', '').str.match(r"^-?\\d+(\\.\\d+)?$")
                if len(numeric_like) > 0 and numeric_like.mean() > 0.9:
                    df[c] = pd.to_numeric(df[c].astype(str).str.replace(',', ''), errors='coerce')
        except Exception:
            pass

    # Try convert datetime-like
    for c in df.columns:
        if df[c].dtype == 'object':
            try:
                parsed = pd.to_datetime(df[c], infer_datetime_format=True, errors='coerce')
                non_null = parsed.notnull().sum()
                if non_null / max(1, len(df)) > 0.5:
                    df[c] = parsed
            except Exception:
                pass

    # Save schema
    schema = pd.DataFrame({
        'dtype': df.dtypes.apply(lambda x: getattr(x, 'name', str(x))),
        'non_null_count': df.notnull().sum(),
        'unique_count': df.nunique(dropna=True)
    })
    schema_path = os.path.join(outdir, 'schema.csv')
    save_dataframe_csv(schema.reset_index().rename(columns={'index': 'column'}), schema_path)
    print(f"Wrote schema -> {schema_path}")

    # Descriptive stats
    stats = basic_stats(df)
    stats_path = os.path.join(outdir, 'summary_stats.csv')
    save_dataframe_csv(stats.reset_index().rename(columns={'index': 'column'}), stats_path)
    print(f"Wrote descriptive statistics -> {stats_path}")

    # Save full dataset copy
    filtered_path = os.path.join(outdir, 'filtered_data.csv')
    save_dataframe_csv(df, filtered_path)
    print(f"Wrote dataset copy -> {filtered_path}")

    # Correlation heatmap
    corr_path = os.path.join(outdir, 'corr_heatmap.png')
    save_corr_heatmap_png(df, corr_path)
    if os.path.exists(corr_path):
        print(f"Wrote correlation heatmap -> {corr_path}")

    # Create a few interactive charts (HTML)
    charts = []
    # Histogram for first numeric column
    try:
        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        cat_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()

        if num_cols and px is not None:
            hcol = num_cols[0]
            fig = px.histogram(df, x=hcol, nbins=40, marginal='box', title=f'Histogram of {hcol}')
            html_path = os.path.join(outdir, f'hist_{hcol}.html')
            save_plotly_html(fig, html_path)
            charts.append(html_path)

        if cat_cols and px is not None:
            ccol = cat_cols[0]
            fig = px.bar(df[c].value_counts().reset_index().rename(columns={'index': ccol, ccol: 'count'}), x=ccol, y='count', title=f'Distribution of {ccol}')
            html_path = os.path.join(outdir, f'bar_{ccol}.html')
            save_plotly_html(fig, html_path)
            charts.append(html_path)

        # If at least 2 numeric columns create a scatter
        if len(num_cols) >= 2 and px is not None:
            xcol = num_cols[0]
            ycol = num_cols[1]
            fig = px.scatter(df, x=xcol, y=ycol, title=f'{ycol} vs {xcol}', trendline='ols')
            html_path = os.path.join(outdir, f'scatter_{xcol}_vs_{ycol}.html')
            save_plotly_html(fig, html_path)
            charts.append(html_path)
    except Exception as e:
        print(f"Failed to build charts: {e}")
        traceback.print_exc()

    if charts:
        print('\nGenerated interactive charts:')
        for c in charts:
            print(f"  - {c}")

    # Optional profiling
    if ProfileReport is not None:
        try:
            prof = ProfileReport(df, minimal=True)
            pf_path = os.path.join(outdir, 'profiling_report.html')
            prof.to_file(pf_path)
            print(f"Wrote profiling report -> {pf_path}")
        except Exception as e:
            print(f"Failed to write profiling report: {e}")

    print('\nCLI run complete.')
    print(f"Output files written to: {os.path.abspath(outdir)}")
    print('\nIf you want the Streamlit GUI instead, install streamlit and run:')
    print('  pip install streamlit')
    print('  streamlit run streamlit_dynamic_csv_dashboard.py')

# ------------------ Streamlit interactive app ------------------

def run_streamlit_app():
    # We import streamlit at top only when available; use local "st" reference.
    st.set_page_config(page_title="Dynamic CSV Dashboard", layout="wide")

    st.title("📊 Dynamic CSV Dashboard — Analyst Toolkit")
    st.markdown("Upload a CSV and explore data interactively. Built for Analysts: profiling, charts, filtering, pivoting, and exports.")

    with st.sidebar:
        st.header("Upload & Settings")
        uploaded_file = st.file_uploader("Upload CSV file", type=["csv"], accept_multiple_files=False)
        sample_data = st.checkbox("Load sample dataset (Iris)", value=False)
        if sample_data and uploaded_file is None:
            try:
                sample_df = sns.load_dataset('iris') if sns is not None else None
            except Exception:
                sample_df = None
            if sample_df is not None:
                df = sample_df
                st.sidebar.success("Loaded iris sample dataset")
            else:
                df = None
        else:
            df = None

        st.markdown("---")
        st.subheader("Visualization Defaults")
        max_rows_display = st.number_input("Max rows to display (preview)", min_value=5, max_value=5000, value=200)
        enable_profile = st.checkbox("Enable profiling report (requires ydata_profiling)")

    # load file
    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)
        except Exception:
            uploaded_file.seek(0)
            df = pd.read_csv(uploaded_file, encoding='latin1')

    if df is None:
        st.info("Upload a CSV file from the sidebar or check 'Load sample dataset'.")
        st.stop()

    # Clean column names
    df.columns = [str(c) for c in df.columns]

    # Convert object columns that look like numbers
    for c in df.select_dtypes(include=['object']).columns:
        try:
            sample = df[c].dropna().astype(str).head(100)
            numeric_like = sample.str.replace(',', '').str.match(r"^-?\\d+(\\.\\d+)?$")
            if len(numeric_like) > 0 and numeric_like.mean() > 0.9:
                df[c] = pd.to_numeric(df[c].astype(str).str.replace(',', ''), errors='coerce')
        except Exception:
            pass

    # Try convert datetime-like
    for c in df.columns:
        if df[c].dtype == 'object':
            try:
                parsed = pd.to_datetime(df[c], infer_datetime_format=True, errors='coerce')
                non_null = parsed.notnull().sum()
                if non_null / max(1, len(df)) > 0.5:  # if conversion works for >50%
                    df[c] = parsed
            except Exception:
                pass

    # ---------- Top info ----------
    col1, col2, col3 = st.columns([2, 1, 1])
    with col1:
        st.subheader("Data Preview")
        st.dataframe(df.head(max_rows_display))

    with col2:
        st.subheader("Schema Summary")
        info = pd.DataFrame({
            'dtype': df.dtypes.apply(lambda x: getattr(x, 'name', str(x))),
            'non_null_count': df.notnull().sum(),
            'unique_count': df.nunique(dropna=True)
        })
        st.dataframe(info)

    with col3:
        st.subheader("Overview")
        st.metric("Rows", len(df))
        st.metric("Columns", len(df.columns))
        missing_pct = df.isnull().mean().mean() * 100
        st.metric("Avg Missing %", f"{missing_pct:.2f}%")

    # ---------- Profiling option ----------
    if enable_profile:
        if ProfileReport is None:
            st.warning("ydata_profiling (pandas-profiling) not available. Install via: pip install ydata-profiling")
        else:
            if st.button("Generate profiling report"):
                prof = ProfileReport(df, minimal=True)
                prof_html = prof.to_html()
                st.components.v1.html(prof_html, height=800, scrolling=True)

    st.markdown("---")

    # ---------- Filters ----------
    st.sidebar.header("Filters & Drill-down")
    filter_state = {}
    for c in df.columns:
        if pd.api.types.is_numeric_dtype(df[c]):
            minv = float(df[c].min(skipna=True)) if df[c].dropna().shape[0] > 0 else 0.0
            maxv = float(df[c].max(skipna=True)) if df[c].dropna().shape[0] > 0 else 1.0
            rng = st.sidebar.slider(f"{c} range", min_value=minv, max_value=maxv, value=(minv, maxv), key=f"rng_{c}")
            filter_state[c] = ('numeric', rng)
        elif pd.api.types.is_datetime64_any_dtype(df[c]):
            minv = df[c].min()
            maxv = df[c].max()
            rng = st.sidebar.date_input(f"{c} date range", value=(minv, maxv) if pd.notnull(minv) and pd.notnull(maxv) else None, key=f"date_{c}")
            filter_state[c] = ('datetime', rng)
        else:
            vals = df[c].dropna().unique().tolist()
            if len(vals) <= 50:
                sel = st.sidebar.multiselect(f"{c} (multi) ", options=vals, default=None, key=f"sel_{c}")
                filter_state[c] = ('categorical', sel)
            else:
                q = st.sidebar.text_input(f"Search {c}", key=f"search_{c}")
                filter_state[c] = ('search', q)

    # Apply filters
    filtered = df.copy()
    for c, (t, v) in filter_state.items():
        try:
            if t == 'numeric' and v is not None:
                filtered = filtered[filtered[c].between(v[0], v[1])]
            elif t == 'datetime' and v is not None and len(v) == 2:
                start, end = pd.to_datetime(v[0]), pd.to_datetime(v[1])
                filtered = filtered[(filtered[c] >= start) & (filtered[c] <= end)]
            elif t == 'categorical' and v:
                filtered = filtered[filtered[c].isin(v)]
            elif t == 'search' and v:
                filtered = filtered[filtered[c].astype(str).str.contains(v, case=False, na=False)]
        except Exception:
            # skip filter if it errors
            pass

    st.markdown(f"**Filtered rows:** {len(filtered)} (from {len(df)})")

    # ---------- Statistics ----------
    st.header("Descriptive Statistics")
    stats = basic_stats(filtered)
    st.dataframe(stats)

    # Download summary csv
    st.download_button("Download summary stats (CSV)", data=stats.reset_index().to_csv(index=False).encode('utf-8'), file_name="summary_stats.csv")

    st.markdown("---")

    # ---------- Visualizations ----------
    st.header("Interactive Visualizations")
    vis_col1, vis_col2 = st.columns(2)

    with vis_col1:
        st.subheader("Single variable")
        col = st.selectbox("Choose column", options=filtered.columns, key='single_col')
        if pd.api.types.is_numeric_dtype(filtered[col]):
            bins = st.slider("Bins", 5, 200, 30)
            fig = px.histogram(filtered, x=col, nbins=bins, marginal="box", title=f'Histogram of {col}')
            st.plotly_chart(fig, use_container_width=True)
            try:
                img_bytes = fig.to_image(format='png')
            except Exception:
                img_bytes = None
            if img_bytes:
                st.download_button("Download chart (PNG)", data=img_bytes, file_name=f"hist_{col}.png")
        elif pd.api.types.is_datetime64_any_dtype(filtered[col]):
            grp = filtered.groupby(pd.Grouper(key=col, freq='D')).size().reset_index(name='count')
            fig = px.line(grp, x=col, y='count', title=f'Time series counts by {col}')
            st.plotly_chart(fig, use_container_width=True)
        else:
            vc = filtered[col].value_counts().reset_index().rename(columns={'index': col, col: 'count'})
            fig = px.bar(vc, x=col, y='count', title=f'Distribution of {col}')
            st.plotly_chart(fig, use_container_width=True)

    with vis_col2:
        st.subheader("Two variables")
        x_col = st.selectbox("X axis", options=filtered.columns, index=0, key='xcol')
        y_col = st.selectbox("Y axis", options=filtered.columns, index=1, key='ycol')
        kind = st.selectbox("Plot type", options=['scatter', 'line', 'box', 'violin'], key='kind')
        if kind == 'scatter':
            fig = px.scatter(filtered, x=x_col, y=y_col, trendline='ols' if pd.api.types.is_numeric_dtype(filtered[x_col]) and pd.api.types.is_numeric_dtype(filtered[y_col]) else None, title=f'{y_col} vs {x_col}')
            st.plotly_chart(fig, use_container_width=True)
        elif kind == 'line':
            fig = px.line(filtered, x=x_col, y=y_col, title=f'{y_col} over {x_col}')
            st.plotly_chart(fig, use_container_width=True)
        elif kind == 'box':
            fig = px.box(filtered, x=x_col, y=y_col, title=f'Boxplot of {y_col} by {x_col}')
            st.plotly_chart(fig, use_container_width=True)
        elif kind == 'violin':
            fig = px.violin(filtered, x=x_col, y=y_col, box=True, title=f'Violin of {y_col} by {x_col}')
            st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    # ---------- Correlation ----------
    st.header("Correlation & Heatmap")
    num_df = filtered.select_dtypes(include=[np.number])
    if num_df.shape[1] >= 2:
        corr = num_df.corr()
        st.dataframe(corr)

        # matplotlib heatmap (so we can save as png easily)
        if plt is not None and sns is not None:
            fig, ax = plt.subplots(figsize=(8, 6))
            sns.heatmap(corr, annot=True, fmt='.2f', cmap='vlag', ax=ax)
            st.pyplot(fig)

            # allow download
            buf = BytesIO()
            fig.savefig(buf, format='png', bbox_inches='tight')
            buf.seek(0)
            st.download_button("Download correlation heatmap (PNG)", data=buf, file_name='corr_heatmap.png')
        else:
            st.info("matplotlib or seaborn not available — can't render heatmap.")
    else:
        st.info("Need at least two numeric columns to compute correlation.")

    st.markdown("---")

    # ---------- Pivot Table ----------
    st.header("Pivot Table Builder")
    with st.expander("Create pivot table"):
        group_cols = st.multiselect("Group by (rows)", options=filtered.columns, default=None)
        agg_col = st.selectbox("Aggregation column", options=[None] + list(filtered.columns), index=0)
        agg_func = st.selectbox("Aggregation function", options=['count', 'sum', 'mean', 'median', 'min', 'max'])
        if st.button("Build pivot"):
            if not group_cols:
                st.warning("Choose at least one group-by column")
            else:
                try:
                    if agg_col is None or agg_func == 'count':
                        pv = filtered.groupby(group_cols).size().reset_index(name='count')
                    else:
                        pv = filtered.groupby(group_cols).agg({agg_col: agg_func}).reset_index()
                    st.dataframe(pv)
                    st.download_button("Download pivot CSV", data=pv.to_csv(index=False).encode('utf-8'), file_name='pivot.csv')
                except Exception as e:
                    st.error(f"Pivot build error: {e}")

    st.markdown("---")

    # ---------- Export filtered dataset ----------
    st.header("Export & Save")
    st.download_button("Download filtered dataset (CSV)", data=filtered.to_csv(index=False).encode('utf-8'), file_name='filtered_data.csv')

    st.success("Dashboard ready — explore data, create charts, filter, pivot, and export.")
    st.markdown("---")
    st.caption("Built with Streamlit — customize further for domain-specific needs.")


# ------------------ Entry point ------------------
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Dynamic CSV Dashboard (Streamlit + CLI fallback)')
    parser.add_argument('--csv', type=str, help='Path to CSV file to analyze (CLI fallback mode)')
    parser.add_argument('--outdir', type=str, default='outputs', help='Output directory for CLI fallback mode')
    parser.add_argument('--no-gui', action='store_true', help='Force CLI mode even if Streamlit is installed')
    args = parser.parse_args()

    # If streamlit is available and user did not force CLI, run the app.
    if STREAMLIT_AVAILABLE and not args.no_gui:
        try:
            run_streamlit_app()
        except Exception:
            print("An error occurred while running the Streamlit app:\n")
            traceback.print_exc()
            print("\nFalling back to CLI mode...")
            run_cli_mode(args)
    else:
        run_cli_mode(args)
