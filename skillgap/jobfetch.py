"""Fetch a job description from a URL.

Tried in this order:
1. Greenhouse, a job board many companies use, offers each ad through a public API.
2. schema.org JobPosting JSON-LD, which most career sites embed for Google Jobs
   (Greenhouse, Lever, Workday, Personio, SmartRecruiters, StepStone, ...).
3. Main-content extraction of the page with trafilatura.

Sites that need a login or JavaScript (LinkedIn, Indeed, Glassdoor) usually
block this; the caller should then ask the user to paste the text.
"""

from __future__ import annotations

import html
import ipaddress
import json
import re
import socket
from dataclasses import dataclass
from urllib.parse import urljoin, urlparse

import requests
import trafilatura
from lxml import html as lxml_html
from urllib3.exceptions import HTTPError

MAX_BYTES = 3_000_000
TIMEOUT = 15
MAX_REDIRECTS = 5
MIN_PAGE_WORDS = 200   # shorter pages were menus or job lists, never a full ad
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/131.0 Safari/537.36 SkillGapAnalyzer",
    "Accept-Language": "en,de;q=0.8",
}
LOGIN_WALLED = ("linkedin.com", "indeed.", "glassdoor.", "xing.com")


# Title of a page shown instead of the job: it was filled, or the link leads to the job list.
_NOT_A_JOB = re.compile(r"\bsorry\b|no longer (available|open|accepting)|not found|has been filled|"
                        r"\b(open|all) (roles|positions|jobs)\b|^careers?( at [\w ]+)?$", re.I)


class JobFetchError(Exception):
    """A message that can be shown to the user as-is."""


@dataclass
class JobPosting:
    title: str
    company: str
    text: str
    source: str   # "greenhouse" | "json-ld" | "page"


def _check_url(url: str) -> str:
    url = url.strip()
    if "://" not in url:
        url = "https://" + url
    try:
        parsed = urlparse(url)
    except ValueError:
        raise JobFetchError("Please enter a valid http(s) link.") from None
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise JobFetchError("Please enter a valid http(s) link.")
    # Don't let the server be used to reach internal machines (SSRF) once deployed.
    try:
        infos = socket.getaddrinfo(parsed.hostname, None)
    except (socket.gaierror, UnicodeError):   # UnicodeError: malformed name such as a..b.com
        raise JobFetchError(f"Could not find the website '{parsed.hostname}'.") from None
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved:
            raise JobFetchError("That link points to a private network address.")
    return url


def _get(url: str) -> requests.Response:
    """Follow redirects by hand: a public link may redirect to a private address."""
    for _ in range(MAX_REDIRECTS + 1):
        resp = requests.get(url, headers=HEADERS, timeout=TIMEOUT, stream=True, allow_redirects=False)
        if not resp.is_redirect:
            return resp
        resp.close()
        url = _check_url(urljoin(url, resp.headers["location"]))
    raise JobFetchError("That link redirects too many times.")


def fetch_job(url: str) -> JobPosting:
    url = _check_url(url)
    job = _from_greenhouse(url)
    if job:
        return job
    host = urlparse(url).hostname or ""
    try:
        resp = _get(url)
        resp.raise_for_status()
        raw = resp.raw.read(MAX_BYTES + 1, decode_content=True)
    except (requests.RequestException, HTTPError) as e:   # HTTPError: connection lost while reading
        hint = " This site needs a login, so please paste the job text instead." if any(d in host for d in LOGIN_WALLED) else ""
        raise JobFetchError(f"Could not open the link ({e.__class__.__name__}).{hint}") from None
    if len(raw) > MAX_BYTES:
        raise JobFetchError("That page is too large to be a job posting.")
    try:   # requests assumes Latin-1 when the server names no charset, which garbles UTF-8 pages
        page = raw.decode("utf-8")
    except UnicodeDecodeError:
        page = raw.decode(resp.encoding or "utf-8", errors="replace")

    posting = parse_job_page(page)
    if len(posting.text) < 300:
        hint = "This site needs a login" if any(d in host for d in LOGIN_WALLED) else "The page had almost no readable text"
        raise JobFetchError(f"{hint}, so please paste the job description text instead.")
    if posting.source == "page" and (_NOT_A_JOB.search(posting.title)
                                     or len(posting.text.split()) < MIN_PAGE_WORDS):
        raise JobFetchError("That page does not show a job ad. The job may be closed. "
                            "If you can still see it, please paste its text instead.")
    return posting


def _from_greenhouse(url: str) -> JobPosting | None:
    """greenhouse.io/acme/jobs/123, or a company page like acme.com/job?gh_jid=123."""
    on_board = re.search(r"greenhouse\.io/([\w-]+)/jobs/(\d+)", url)
    on_site = re.search(r"[?&]gh_jid=(\d+)", url)
    if on_board:
        board, job_id = on_board.groups()
    elif on_site:   # the board is usually named like the website
        board, job_id = (urlparse(url).hostname or "").split(".")[-2:][0], on_site[1]
    else:
        return None
    try:
        resp = requests.get(f"https://boards-api.greenhouse.io/v1/boards/{board}/jobs/{job_id}",
                            headers=HEADERS, timeout=TIMEOUT)
        resp.raise_for_status()
        job = resp.json()
    except requests.RequestException:
        return None   # fall back to reading the page
    return JobPosting(title=job["title"].strip(), company=job.get("company_name") or "",
                      text=html_to_text(job["content"]), source="greenhouse")


def parse_job_page(page: str) -> JobPosting:
    job = _from_json_ld(page)
    if job:
        return job
    text = trafilatura.extract(page, include_comments=False, include_tables=True, favor_recall=True) or ""
    meta = trafilatura.extract_metadata(page)
    title = (meta.title if meta and meta.title else "") or ""
    return JobPosting(title=title, company="", text=text.strip(), source="page")


def _from_json_ld(page: str) -> JobPosting | None:
    try:
        tree = lxml_html.fromstring(page)
    except (ValueError, lxml_html.etree.ParserError):
        return None
    for script in tree.xpath('//script[@type="application/ld+json"]'):
        try:
            data = json.loads(script.text_content(), strict=False)
        except (json.JSONDecodeError, TypeError):
            continue
        for item in _walk(data):
            if _is_job_posting(item) and item.get("description"):
                org = item.get("hiringOrganization") or {}
                company = org.get("name", "") if isinstance(org, dict) else str(org)
                return JobPosting(
                    title=html.unescape(str(item.get("title", ""))).strip(),
                    company=html.unescape(company).strip(),
                    text=html_to_text(str(item["description"])),
                    source="json-ld",
                )
    return None


def _walk(data):
    if isinstance(data, list):
        for x in data:
            yield from _walk(x)
    elif isinstance(data, dict):
        yield data
        for key in ("@graph", "mainEntity", "itemListElement"):
            if key in data:
                yield from _walk(data[key])


def _is_job_posting(item: dict) -> bool:
    t = item.get("@type")
    return t == "JobPosting" or (isinstance(t, list) and "JobPosting" in t)


def html_to_text(fragment: str) -> str:
    """Job descriptions in JSON-LD are HTML (sometimes escaped twice). Keep list
    items and headings on their own lines, because section structure matters."""
    for _ in range(2):
        if re.search("&(amp;)?lt;", fragment):
            fragment = html.unescape(fragment)
    try:
        tree = lxml_html.fromstring(f"<div>{fragment}</div>")
    except (ValueError, lxml_html.etree.ParserError):
        return fragment
    for br in tree.iter("br"):
        br.tail = "\n" + (br.tail or "")
    for el in tree.iter("li"):
        el.text = "• " + (el.text or "")
    for el in tree.iter("p", "div", "li", "h1", "h2", "h3", "h4", "h5", "h6", "ul", "ol", "strong", "b"):
        if el.tag in ("strong", "b") and el.getparent() is not None and el.getparent().tag != "p":
            continue
        el.tail = "\n" + (el.tail or "")
    text = tree.text_content().replace("\\n", "\n")      # some ads contain a literal \n
    text = re.sub(r"•\s*\n\s*", "• ", text)             # <li><p>: keep the bullet with its text
    lines = [ln.strip() for ln in text.splitlines()]
    out, blank = [], False
    for ln in lines:
        if ln:
            out.append(ln)
            blank = False
        elif not blank:
            out.append("")
            blank = True
    return "\n".join(out).strip()
