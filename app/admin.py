"""Admin page: password-gated review of pending corrections, approve/reject, export approved for retraining."""

import os

import streamlit as st

from app.feedback_db import counts, export_approved_df, list_corrections, set_status
from app.i18n import t


def _admin_password():
    try:
        return st.secrets["admin_password"]
    except KeyError:
        return os.environ.get("ARABIC_APP_ADMIN_PASSWORD", "changeme123")


def render_admin():
    st.title(t("admin.heading"))

    if not st.session_state.get("admin_ok"):
        pw = st.text_input(t("admin.password_label"), type="password")
        if st.button(t("admin.password_button")):
            if pw == _admin_password():
                st.session_state["admin_ok"] = True
                st.rerun()
            else:
                st.error(t("admin.password_wrong"))
        return

    stats = counts()
    c1, c2, c3 = st.columns(3)
    c1.metric(t("admin.stat_pending"), stats["pending"])
    c2.metric(t("admin.stat_approved"), stats["approved"])
    c3.metric(t("admin.stat_rejected"), stats["rejected"])

    label_text_map = {"bad": t("label.bad"), "neutral": t("label.neutral"), "good": t("label.good")}

    st.subheader(t("admin.pending_heading"))
    pending = list_corrections("pending")
    if not pending:
        st.caption(t("admin.empty_pending"))
    for row in pending:
        with st.container(border=True):
            st.write(row["comment"])
            m1, m2, m3 = st.columns(3)
            m1.caption(f"{t('admin.col_original')}: {label_text_map[row['original_prediction']]}")
            m2.caption(f"{t('admin.col_corrected')}: {label_text_map[row['corrected_label']]}")
            m3.caption(f"{t('admin.col_submitted_at')}: {row['created_at'][:19]}")
            b1, b2 = st.columns(2)
            if b1.button(t("admin.approve_button"), key=f"approve_{row['id']}", width="stretch"):
                set_status(row["id"], "approved")
                st.rerun()
            if b2.button(t("admin.reject_button"), key=f"reject_{row['id']}", width="stretch"):
                set_status(row["id"], "rejected")
                st.rerun()

    st.divider()
    st.subheader(t("admin.approved_heading"))
    approved = list_corrections("approved")
    if not approved:
        st.caption(t("admin.empty_pending"))
    else:
        st.dataframe(approved, hide_index=True, width="stretch")
        export_df, n_excluded = export_approved_df()
        st.caption(t("admin.export_note") + (f" ({n_excluded})" if n_excluded else ""))
        if len(export_df):
            st.download_button(
                t("admin.export_button"),
                data=export_df.to_csv(index=False).encode("utf-8"),
                file_name="feedback_approved.csv",
                mime="text/csv",
            )
        else:
            st.caption(t("admin.export_empty"))

    st.divider()
    st.subheader(t("admin.rejected_heading"))
    rejected = list_corrections("rejected")
    if rejected:
        st.dataframe(rejected, hide_index=True, width="stretch")
