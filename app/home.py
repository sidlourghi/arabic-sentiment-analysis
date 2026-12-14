"""Home page: single-review analysis and batch file analysis, both with human-in-the-loop correction."""

import numpy as np
import pandas as pd
import streamlit as st

from app import i18n
from app.feedback_db import submit_correction
from app.i18n import t
from src.experiments import predict_confidence, process_text

# Derived in src/neutral_band.py from out-of-fold CV on train (never the test set); see results/neutral_band.json
# and DECISIONS.md. The model is binary -- this is a confidence-band heuristic, not a trained Neutral class.
NEUTRAL_LOW, NEUTRAL_HIGH = 0.475, 0.525

LABEL_KEYS = ["bad", "neutral", "good"]


def label_for(p):
    if NEUTRAL_LOW <= p <= NEUTRAL_HIGH:
        return "neutral", True
    return ("good", False) if p >= 0.5 else ("bad", False)


def label_text(key):
    return {"bad": t("label.bad"), "neutral": t("label.neutral"), "good": t("label.good")}[key]


def word_contributions(pipe, processed_text, top_n=5):
    """coefficient x TF-IDF value per feature present in this document."""
    clf = pipe.named_steps["clf"]
    features = pipe.named_steps["features"]
    vec = features.transform([processed_text])
    names = np.array(features.get_feature_names_out())

    if hasattr(clf, "coef_"):
        weights = clf.coef_[0]
    elif hasattr(clf, "feature_log_prob_"):
        weights = clf.feature_log_prob_[1] - clf.feature_log_prob_[0]
    else:
        return pd.DataFrame(), pd.DataFrame()

    nz = vec.nonzero()[1]
    contributions = vec[0, nz].toarray().ravel() * weights[nz]
    order = contributions.argsort()
    top_pos, top_neg = order[-top_n:][::-1], order[:top_n]
    pos_df = pd.DataFrame({"word": names[nz][top_pos], "contribution": contributions[top_pos]})
    neg_df = pd.DataFrame({"word": names[nz][top_neg], "contribution": contributions[top_neg]})
    return pos_df, neg_df


def correction_widget(comment, original_prediction, is_banded, confidence, widget_key):
    with st.expander(t("correction.report_button")):
        choice = st.radio(
            t("correction.heading"),
            LABEL_KEYS,
            format_func=label_text,
            key=f"radio_{widget_key}",
            horizontal=True,
        )
        if st.button(t("correction.confirm_button"), key=f"confirm_{widget_key}"):
            outcome = submit_correction(comment, original_prediction, is_banded, confidence, choice)
            st.success(t("correction.duplicate_update") if outcome == "updated" else t("correction.success"))


def render_home(pipeline, setup, stopwords, dialect_sources):
    st.title(t("hero.title"))
    st.caption(t("hero.subtitle"))
    st.caption(f"🧠 {t('hero.badge')}")

    st.subheader(t("review.heading"))
    examples = {
        t("review.example_good"): "الفندق رائع والخدمة ممتازة، غرفة نظيفة واطلالة خيالية",
        t("review.example_bad"): "تجربة سيئة جدا، الغرفة قذرة والموظفين غير متعاونين",
        t("review.example_darija"): "الهوتيل زوين بزاف وياك، الخدمة نيشان",
    }
    st.write(t("review.examples_label"))
    cols = st.columns(len(examples))
    for col, (label, example) in zip(cols, examples.items()):
        if col.button(label, width="stretch"):
            st.session_state["review_text"] = example

    text = st.text_area(
        t("review.input_label"), height=120, key="review_text", placeholder=t("review.placeholder")
    )

    if st.button(t("review.analyze_button")) and text.strip():
        processed = process_text(pd.Series([text]), setup["processing"], stopwords=stopwords).iloc[0]
        proba = float(predict_confidence(pipeline, [processed])[0])
        st.session_state["single_result"] = {"text": text, "processed": processed, "proba": proba}
    elif st.session_state.get("review_analyze_clicked_once") is None:
        st.session_state["review_analyze_clicked_once"] = True

    result = st.session_state.get("single_result")
    # Streamlit note: a widget inside `if st.button(...):` vanishes on the next rerun (the button's
    # True value only lasts one rerun), which would hide the correction radio/confirm the instant the
    # user touched it. Storing the result in session_state and rendering from there keeps it stable
    # across the reruns that interacting with the correction widget itself triggers.
    if result and result["text"] == text:
        processed, proba = result["processed"], result["proba"]
        label_key, banded = label_for(proba)

        res_col, conf_col = st.columns(2)
        with res_col:
            icon = {"good": "✅", "bad": "❌", "neutral": "⚪"}[label_key]
            renderer = {"good": st.success, "bad": st.error, "neutral": st.warning}[label_key]
            renderer(f"{label_text(label_key)} {icon}")
            if banded:
                st.caption(t("neutral.hint"))
        with conf_col:
            st.metric(t("review.confidence"), f"{proba if proba >= 0.5 else 1 - proba:.1%}")

        st.caption(t("review.processed_label"))
        st.code(processed, language=None)

        pos_words, neg_words = word_contributions(pipeline, processed)
        col1, col2 = st.columns(2)
        with col1:
            st.write(t("review.words_good"))
            st.bar_chart(pos_words.set_index("word"), horizontal=True, color="#0071e3")
        with col2:
            st.write(t("review.words_bad"))
            st.bar_chart(neg_words.set_index("word"), horizontal=True, color="#ff3b30")

        correction_widget(text, label_key, banded, proba, widget_key="single")

    st.divider()
    st.header(t("batch.heading"))
    st.caption(t("batch.caption"))

    uploaded = st.file_uploader(t("batch.upload_label"), type=["txt"])
    if uploaded is not None:
        raw_bytes = uploaded.read()
        try:
            raw_text = raw_bytes.decode("utf-8-sig")
        except UnicodeDecodeError:
            raw_text = raw_bytes.decode("utf-16")
        comments = [line.strip() for line in raw_text.splitlines() if line.strip()]
        if not comments:
            st.warning(t("batch.empty_warning"))
        else:
            with st.spinner(t("batch.processing", n=len(comments))):
                processed_batch = process_text(pd.Series(comments), setup["processing"], stopwords=stopwords)
                probas = [float(p) for p in predict_confidence(pipeline, processed_batch)]
            labels_banded = [label_for(p) for p in probas]
            label_keys = [lb[0] for lb in labels_banded]
            banded_flags = [lb[1] for lb in labels_banded]

            col_comment, col_result, col_conf, col_corr = (
                t("batch.col_comment"),
                t("batch.col_result"),
                t("batch.col_confidence"),
                t("batch.col_correction"),
            )
            results_df = pd.DataFrame(
                {
                    col_comment: comments,
                    col_result: [label_text(k) for k in label_keys],
                    col_conf: [f"{p if p >= 0.5 else 1 - p:.1%}" for p in probas],
                    col_corr: [None] * len(comments),
                }
            )
            n_good = sum(1 for k in label_keys if k == "good")
            n_bad = sum(1 for k in label_keys if k == "bad")
            st.success(t("batch.success", n=len(comments)))
            m1, m2, m3 = st.columns(3)
            m1.metric(t("batch.metric_total"), len(comments))
            m2.metric(t("batch.metric_good"), f"{n_good} ({n_good / len(comments):.0%})")
            m3.metric(t("batch.metric_bad"), f"{n_bad} ({n_bad / len(comments):.0%})")
            st.bar_chart(results_df[col_result].value_counts(), color="#0071e3")

            edited = st.data_editor(
                results_df,
                hide_index=True,
                width="stretch",
                disabled=[col_comment, col_result, col_conf],
                column_config={
                    col_corr: st.column_config.SelectboxColumn(options=[label_text(k) for k in LABEL_KEYS])
                },
                key="batch_editor",
            )

            dl_name = "نتائج_التحليل.csv" if i18n.get_lang() == "ar" else "analysis_results.csv"
            st.download_button(
                t("batch.download_button"),
                data=results_df.to_csv(index=False).encode("utf-8-sig"),
                file_name=dl_name,
                mime="text/csv",
            )

            if st.button(t("batch.submit_corrections_button")):
                text_to_key = {label_text(k): k for k in LABEL_KEYS}
                n_submitted = 0
                for i, row in edited.iterrows():
                    corr_text = row[col_corr]
                    if corr_text:
                        submit_correction(
                            comments[i], label_keys[i], banded_flags[i], probas[i], text_to_key[corr_text]
                        )
                        n_submitted += 1
                if n_submitted:
                    st.success(t("batch.corrections_submitted", n=n_submitted))

    st.divider()
    st.subheader(t("limits.heading"))
    dialect_note = t(f"limits.dialect_{dialect_sources}")
    st.caption(f"{t('limits.body')} {dialect_note}")
