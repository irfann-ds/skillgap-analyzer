import hashlib
from pathlib import Path

import pandas as pd
import streamlit as st

from skillgap.analyze import EXTRA_CATEGORY, analyze
from skillgap.extract import UnsupportedFileError, extract_text
from skillgap.jobedit import SKIP, apply_rows, to_rows
from skillgap.jobfetch import JobFetchError, fetch_job
from skillgap.jobparse import JobParser, JobRequirements
from skillgap.matcher import HybridMatcher

st.set_page_config(page_title="Skill Gap Analyzer")

SAMPLES = Path(__file__).parent / "samples"
EXAMPLE = "Try an example"

METHOD_LABEL = {
    "alias": "named in resume",
    "fuzzy": "near-exact spelling",
    "implied": "implied",
    "semantic": "described in other words",
}
LEVEL_TAG = {"must": "must-have", "nice": "nice-to-have"}
LEVEL_OPTIONS = {"must": "Must-have", "nice": "Nice-to-have", SKIP: "Not needed"}


@st.cache_resource(show_spinner="Loading the language model (first run only)...")
def get_matcher() -> HybridMatcher:
    return HybridMatcher()


@st.cache_resource
def get_job_parser() -> JobParser:
    m = get_matcher()
    return JobParser(alias=m.alias, semantic=m.semantic)


@st.cache_data(show_spinner=False, ttl=3600)
def cached_fetch(url: str):
    p = fetch_job(url)
    return p.title, p.company, p.text, p.source


@st.cache_data(show_spinner="Reading the job requirements...", ttl=3600)
def cached_parse(text: str, title: str, company: str) -> JobRequirements:
    return get_job_parser().parse(text, title=title, company=company)


def show_skill(res, added: set[str]):
    m = res.match
    if res.skill_id.removeprefix("extra:") in added:
        extra = " · _added by you_"
    else:
        extra = " · _named in the job ad_" if res.category == EXTRA_CATEGORY else ""
    if m is None:
        st.markdown(f"- **{res.name}** · {LEVEL_TAG[res.level]}{extra}")
        if res.required_by:
            st.caption(f"Job ad: “{res.required_by[:200]}”")
        return
    how = METHOD_LABEL[m.method]
    detail = f" ({m.score:.2f})" if m.method in ("semantic", "fuzzy") else ""
    st.markdown(f"- **{res.name}** · {LEVEL_TAG[res.level]} · {how}{detail}{extra}")
    st.caption(f"Resume: “{m.evidence[:200]}”")


def edit_requirements(job: JobRequirements, text: str) -> JobRequirements:
    """Show what we read from the ad and let the candidate correct it."""
    # A new job ad, or a reset, gets a new widget key and so starts without edits.
    resets = st.session_state.setdefault("resets", 0)
    key = f"reqs-{hashlib.sha256(f'{job.title}|{text}'.encode()).hexdigest()[:16]}-{resets}"
    table = pd.DataFrame(
        [(name, LEVEL_OPTIONS[level], why) for name, level, why in to_rows(job)],
        columns=["Skill", "Importance", "Where in the ad"], dtype="object",
    )
    # room for a few added rows, so the empty one at the end stays visible
    edited = st.data_editor(
        table, key=key, num_rows="dynamic", hide_index=True, width="stretch",
        height=35 * (len(table) + 4) + 3,
        column_config={
            "Skill": st.column_config.TextColumn(required=True, width="medium"),
            "Importance": st.column_config.SelectboxColumn(
                options=list(LEVEL_OPTIONS.values()), default=LEVEL_OPTIONS["must"], required=True, width=125),
            "Where in the ad": st.column_config.TextColumn(disabled=True, width="large", default="Added by you"),
        },
    )
    if st.button("Undo all my changes"):
        st.session_state["resets"] += 1
        st.rerun()
    to_level = {label: level for level, label in LEVEL_OPTIONS.items()}
    return apply_rows(job, [(n, to_level.get(lvl)) for n, lvl in zip(edited["Skill"], edited["Importance"])])


st.header("Match your resume to a job")
st.subheader("1. The job")
mode = st.radio("How do you want to add the job description?", ["Paste the text", "Link to the job ad", EXAMPLE],
                horizontal=True, label_visibility="collapsed")
job_title, company, job_text = "", "", ""
if mode == "Link to the job ad":
    url = st.text_input("Job ad link", placeholder="https://boards.greenhouse.io/company/jobs/123")
    st.caption("Works with most company career pages (Greenhouse, Lever, Workday, Personio, ...). "
               "LinkedIn and Indeed need a login: paste the text for those.")
    if url:
        with st.spinner("Reading the job ad..."):
            try:
                job_title, company, job_text, source = cached_fetch(url.strip())
                st.success(f"Read **{job_title or 'job ad'}**{f' at {company}' if company else ''} "
                           f"({len(job_text.split())} words).")
            except JobFetchError as e:
                st.error(f"{e}")
elif mode == EXAMPLE:
    job_text = (SAMPLES / "job.txt").read_text(encoding="utf-8")
    st.caption("A made-up job ad and resume, so you can see how it works without using your own.")
    with st.expander("Show the example job ad"):
        st.text(job_text)
else:
    job_text = st.text_area("Job description", height=220,
                            placeholder="Paste the full job description here, including the requirements section.")

if job_text and len(job_text.split()) < 40:
    st.warning("That job description is very short. Paste the full text for a reliable result.")

job = None
if job_text:
    st.subheader("2. Check the skills this job asks for")
    parsed = cached_parse(job_text, job_title, company)
    if parsed.skills or parsed.extra_terms:
        st.caption("Read automatically, so it can be wrong. Double-click a cell to change it, choose *Not needed* "
                   "to leave a skill out, or add a missing skill in the empty last row. The score updates as you edit.")
    else:
        st.warning("No skills were found in this job description. Check that you pasted the requirements section, "
                   "or add the skills yourself in the table.")
    job = edit_requirements(parsed, job_text)
    sections = [f"{h.rstrip(':')} → {'ignored' if lvl == 'skip' else LEVEL_OPTIONS[lvl].lower()}"
                for h, lvl in parsed.sections if h != "(intro)"]
    with st.expander("How we read the sections of the ad"):
        st.markdown(" · ".join(sections) or "_No headings found, every line was treated as a requirement._")

st.subheader("3. Your resume" if job else "2. Your resume")
if mode == EXAMPLE:
    filename, data = "resume.txt", (SAMPLES / "resume.txt").read_bytes()
    with st.expander("Show the example resume"):
        st.text(data.decode("utf-8"))
else:
    uploaded_file = st.file_uploader("Upload your resume (PDF or DOCX)", type=["pdf", "docx"])
    st.caption("Privacy: your resume is sent to the computer running this app and used only to work out "
               "your result. The app does not save it or share it.")
    filename, data = (uploaded_file.name, uploaded_file.getvalue()) if uploaded_file else ("", None)

if job and data is not None:
    if not job.skills and not job.extra_terms:
        st.info("Add at least one skill to the table above to see your match.")
        st.stop()

    with st.spinner("Reading resume..."):
        try:
            text = extract_text(data, filename)
        except UnsupportedFileError as e:
            st.error(f"{e}")
            st.stop()
        except Exception as e:  # damaged or encrypted files
            st.error(f"Could not read this file: {e}")
            st.stop()
    if len(text) < 200:
        st.error("We could not read enough text from your resume, so there is no score. "
                 "If it is a scanned PDF, please upload a text PDF or a DOCX instead.")
        st.stop()

    with st.spinner("Comparing..."):
        report = analyze(text, job, get_matcher())

    st.subheader("4. Result")
    found_must, total_must = report.must_have_coverage
    c1, c2, c3 = st.columns(3)
    c1.metric("Match score", f"{report.score:.0f}%")
    c2.metric("Must-have skills", f"{found_must} / {total_must}")
    c3.metric("Skills to work on", len(report.missing))
    st.caption("Score weights must-have skills ×2 and nice-to-have ×1.")

    st.markdown("### Missing skills")
    if report.missing:
        for res in report.missing:
            show_skill(res, job.added)
    else:
        st.write("Your resume covers everything this job asks for!")

    st.markdown("### Matched skills")
    if report.matched:
        for res in report.matched:
            show_skill(res, job.added)
    else:
        st.write("No matches found.")

    if report.other_skills:
        with st.expander(f"Your other skills ({len(report.other_skills)}), not asked for in this job"):
            st.write(", ".join(get_matcher().skills[m.skill_id].name for m in report.other_skills))

    with st.expander("How matching works"):
        st.markdown(
            "**Job ad**: headings decide the level. *Requirements / You have / Responsibilities* → must-have; "
            "*Nice to have / Preferred / Bonus* → nice-to-have; *About us / Benefits / Salary* are ignored. "
            "Phrases like *“is a plus”* make a single line nice-to-have.\n\n"
            "**Resume**:\n"
            "- **named in resume**: an exact skill name or alias (e.g. *sklearn* → scikit-learn)\n"
            "- **near-exact spelling**: small typos (e.g. *Kubernets*)\n"
            "- **implied**: proven by another skill (e.g. PyTorch → Python)\n"
            "- **described in other words**: a sentence that means the skill, scored by a language model\n\n"
            "Automated hiring filters (ATS) often only look for exact names. If a skill was matched "
            "*in other words*, also name it explicitly in your resume."
        )
elif data is not None and not job_text:
    st.info("Add the job description above to see your match.")
