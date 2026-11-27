"""Backend router. Azure first when allowed, VADER (local) as the fallback.
Every backend returns the same standard columns, so the KPIs are identical."""
import azure_backend
import vader_backend

MODES = {
    "auto": "Auto (Azure if available, otherwise VADER)",
    "azure": "Azure AI Language only",
    "vader": "VADER only (local)",
}


def run(df, mode="auto"):
    """Return (result_dataframe, notice). notice is None unless a fallback happened."""
    if mode not in MODES:
        mode = "auto"
    if mode == "vader":
        return vader_backend.analyze(df), None
    try:
        return azure_backend.analyze(df), None
    except azure_backend.BackendUnavailable as exc:
        if mode == "azure":
            raise
        notice = f"Azure was not used ({exc}). Results below come from VADER instead."
        return vader_backend.analyze(df), notice
