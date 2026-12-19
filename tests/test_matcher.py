"""Fast tests for layer 1, implication rules, extraction and the taxonomy.
The semantic layer is covered by eval/evaluate.py (needs the model download)."""

import io

import pytest
from docx import Document

from skillgap.extract import chunk, extract_text, fix_broken_ligatures
from skillgap.matcher import AliasMatcher, add_implied, is_keyword_list, may_mean
from skillgap.taxonomy import load_skills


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
    assert is_keyword_list("Skills: Python, SQL, Docker, AWS, Git")
    assert not is_keyword_list("Built a search feature, then tuned it, which cut latency by half")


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


def test_visual_studio_is_not_rstudio():
    assert "r-lang" not in AliasMatcher().match("Tools: Netbeans, Vim, Visual Studio, Git")


def test_german_names():
    found = AliasMatcher().match("Statistik, maschinelles Lernen, Sentiment-Analyse")
    assert {"statistics", "machine-learning", "nlp"} <= found.keys()


def test_semicolon_ligature_repaired():
    from skillgap.extract import fix_broken_ligatures
    assert fix_broken_ligatures("Prak;kant, Analy;cs") == "Praktikant, Analytics"
    assert fix_broken_ligatures("Python;SQL") == "Python;SQL"


@pytest.mark.parametrize("text", [
    "Manage corporate phone and voice mail systems",
    "Responsible in documentation and other office duties",
    "Implemented erosion control measures at the airport",
    "Software and App Development",
    "Complete ownership from pilot through continuous iteration",
    "Microsoft Certified Professional (MCP), CompTIA A+",
    "Currently hold an active TS/SCI Security Clearance",
    "Scheduled meetings with the local I.R.S. office",
    "National Award Winner Sanford R.",
    "Implemented SAP R/3 in Singapore",
    "City, State R esponsible for teaching",
    "Uses assistants such as GitHub Copilot",
])
def test_lookalikes_are_not_skills(alias, text):
    assert alias.match(text) == {}


@pytest.mark.parametrize("text, skill", [
    ("Worked with Kuberntes clusters", "kubernetes"),
    ("Ran statistical analyses of survey data", "statistics"),
    ("Worked on cost optimisation of inference", "cost-optimization"),
    ("Trained multi-modal models", "multimodal"),
    ("Built an MCP server in Python", "ai-agents"),
    ("Skills: Microsoft Azure, MCP, RAG", "ai-agents"),
    ("JS, TS and CSS", "javascript"),
    ("Skills: VB.NET, R, Python", "r-lang"),
    ("Experience in Python and R.", "r-lang"),
    ("Proficiency in R or Python", "r-lang"),
])
def test_real_mentions_are_kept(alias, text, skill):
    assert skill in alias.match(text)


@pytest.mark.parametrize("skill, sentence, expected", [
    ("prompt-engineering", "Recommended techniques for prompt resolution", False),
    ("prompt-engineering", "Wrote and refined instructions for a language model", True),
    ("rest-apis", "Configured android phones to access company resources", False),
    ("ai-agents", "Uses AI tools to work faster", False),
    ("ai-agents", "The assistant decides which tools to call", True),
    ("cloud", "Moved our servers to a hosted platform", True),   # no words needed for this skill
])
def test_meaning_match_needs_a_relevant_word(skill, sentence, expected):
    assert may_mean(load_skills()[skill], sentence) is expected


@pytest.mark.parametrize("text", [
    "Processed A/R and A/P for 12 locations",
    "Taught tax courses at H&R Block",
    "Moved programs from R & D to production",
    "Hobbies include R/C aircraft",
    "Completed DoD Regulation 5200.2-R training",
    "R etired Engineering Assistant",
    "Fulcher, R. (2009). Journal of Ecology",
    "AWS D1.1 certified welder",
    "Adherence to GCP and GMP in clinical trials",
    "ISO/TS 16949 quality audits",
    "Leads the Technical Services (TS) team",
    "Pitched stories to CNN and Fox News",
    "Plasma torch cutting",
    "Studied programming at Triton College",
    "Took the lead at the helm of the sales team",
    "Fine-tuned skills in customer service",
    "Prompts callers for payment details",
    "Installed guardrails along the highway",
    "Le relazioni dall'agente e dalle persone",
    "Maintained weekly sales statistics for the manager",
    "Grew sales qualified leads (SQL) by 20%",
    "Moved bulk and containerized cargo",
    "DNA extraction and quantization",
    "AWS Certified CWI",
    "Compliant with ANSI/ASME and ANSI/AWS standards",
    "CITI GCP Certified",
    "MCP Microsoft Windows 2000 Certified Professional",
    "Clients including CNN, Turner and Cartoon Network",
    "Designed logos for the annual summer bash",
    "Attended Central Java Inter-Mission School",
    "Power and hand tool use",
    "Updated production statistics and EEOC statistics",
    "Protect web applications from SQL injection",
])
def test_other_meanings_are_not_skills(alias, text):
    assert alias.match(text) == {}


@pytest.mark.parametrize("text, skill", [
    ("R", "r-lang"),
    ("Data analysis in R", "r-lang"),
    ("Tableau, R, SAS and Excel", "r-lang"),
    ("AWS", "cloud"),
    ("Ran services on GCP and Azure", "cloud"),
    ("Trained a CNN on image data", "deep-learning"),
    ("Deployed with Docker and helm", "kubernetes"),
    ("Fine-tuned a BERT model", "fine-tuning"),
    ("Fine-tuning", "fine-tuning"),
    ("Guardrails for LLM output", "ai-safety"),
    ("Reinforcement-learning fine-tuning and offline RL", "fine-tuning"),
    ("Writing forward and backward Triton kernels", "mlops"),
    ("Train a model from scratch: data, tokenization, pretraining", "nlp"),
    ("Java Script, HTML", "javascript"),
    ("Coursework in statistics and calculus", "statistics"),
    ("Image generation with DALL-E", "multimodal"),
    ("Reduce latency and cost (caching, distillation, quantization)", "cost-optimization"),
    ("Experience with a framework like Torch and architectures like transformers", "pytorch"),
    ("Working knowledge of prompting and context engineering", "prompt-engineering"),
])
def test_ambiguous_names_count_in_context(alias, text, skill):
    assert skill in alias.match(text)


def test_java_script_is_not_java(alias):
    assert set(alias.match("Java Script and HTML")) == {"javascript"}
