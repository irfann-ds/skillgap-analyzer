"""Fast tests for layer 1, implication rules, extraction and the taxonomy.
The semantic layer is covered by eval/evaluate.py (needs the model download)."""

import io

import pytest
from docx import Document

from skillgap.extract import chunk, extract_text, fix_broken_ligatures
from skillgap.matcher import AliasMatcher, _is_keyword_list, add_implied
from skillgap.taxonomy import list_roles, load_role, load_skills


@pytest.fixture(scope="module")
def alias():
    return AliasMatcher()


@pytest.mark.parametrize("text, expected", [
    ("I wrote JavaScript and some Java", {"javascript", "java"}),
    ("Analysis in R and ggplot", {"r-lang"}),
    ("Worked with the R&D team on a go-to-market plan", set()),
    ("Coordinated 40 shipping containers per week", set()),
    ("Managed a team of customer service agents", set()),
    ("Deployed on Kubernets", {"kubernetes"}),          # fuzzy typo
    ("Used scikit learn and Py-Torch", {"scikit-learn", "pytorch"}),
    ("Built RAG with Pinecone and LangChain", {"rag", "vector-databases", "llm-frameworks"}),
    ("Called the OpenAI API", {"llm-apis"}),             # must not fuzzy-match 'openapi'
])
def test_alias_layer(alias, text, expected):
    assert set(alias.match(text)) == expected


def test_implied_keeps_evidence(alias):
    found = add_implied(alias.match("Trained models in PyTorch"), load_skills())
    assert {"pytorch", "python", "deep-learning"} <= set(found)
    assert found["python"].method == "implied"
    assert "PyTorch" in found["python"].evidence


def test_keyword_list_detection():
    assert _is_keyword_list("Skills: Python, SQL, Docker, AWS, Git")
    assert not _is_keyword_list("Built a search feature, then tuned it, which cut latency by half")


def test_ligature_repair():
    broken = "senIment analysis, ContribuIon, opImisaIon"
    assert fix_broken_ligatures(broken) == "sentiment analysis, Contribution, optimisation"
    assert fix_broken_ligatures("Used getItem once") == "Used getItem once"   # too rare to touch


def test_chunk_joins_wrapped_lines():
    text = "• Compared Logistic Regression,\nDecision Tree and Random Forest\n• Built dashboards in Tableau"
    assert chunk(text) == [
        "Compared Logistic Regression, Decision Tree and Random Forest",
        "Built dashboards in Tableau",
    ]


def test_docx_tables_are_read():
    doc = Document()
    doc.add_paragraph("Experience")
    table = doc.add_table(rows=1, cols=2)
    table.rows[0].cells[0].text = "Skills"
    table.rows[0].cells[1].text = "Python, FastAPI"
    buf = io.BytesIO()
    doc.save(buf)
    assert "FastAPI" in extract_text(buf.getvalue(), "cv.docx")


def test_roles_reference_known_skills():
    for role_id in list_roles():
        load_role(role_id)   # raises on unknown skill ids or levels


def test_visual_studio_is_not_rstudio():
    assert "r-lang" not in AliasMatcher().match("Tools: Netbeans, Vim, Visual Studio, Git")


def test_german_names():
    found = AliasMatcher().match("Statistik, maschinelles Lernen, Sentiment-Analyse")
    assert {"statistics", "machine-learning", "nlp"} <= found.keys()


def test_semicolon_ligature_repaired():
    from skillgap.extract import fix_broken_ligatures
    assert fix_broken_ligatures("Prak;kant, Analy;cs") == "Praktikant, Analytics"
    assert fix_broken_ligatures("Python;SQL") == "Python;SQL"
