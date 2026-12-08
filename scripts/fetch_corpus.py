"""Fetch the sample Arabic corpus from Arabic Wikipedia (CC BY-SA 4.0).

Run:  python scripts/fetch_corpus.py
Writes data/corpus/<slug>.txt plus data/corpus/manifest.json with provenance.
Resumable: documents already on disk are skipped.
One title per request, because the TextExtracts endpoint only returns an extract
for the first page of a multi-title query.
"""
from __future__ import annotations
import json, re, sys, time, urllib.parse, urllib.request
from pathlib import Path

API = "https://ar.wikipedia.org/w/api.php"
UA = "arabic-rag-lab/1.0 (sample corpus for an offline retrieval demo)"
OUT = Path(__file__).resolve().parents[1] / "data" / "corpus"
MAX_CHARS = 9000

TITLES = [
    # quality management / higher-education accreditation
    "إدارة الجودة", "ضبط الجودة", "إدارة الجودة الشاملة", "أيزو 9000", "كايزن",
    "ستة سيغما", "ضمان الجودة", "اعتماد أكاديمي", "هيئة ضمان جودة التعليم والاعتماد",
    # AI / NLP / retrieval
    "تعلم الآلة", "تعلم عميق", "شبكة عصبية اصطناعية", "معالجة اللغات الطبيعية",
    "نموذج لغوي كبير", "استرجاع المعلومات", "تشات جي بي تي", "الذكاء الاصطناعي",
    "ترجمة آلية", "تعرف ضوئي على المحارف",
    # Egypt / geography / education
    "دمياط", "محافظة دمياط", "رأس البر", "بحيرة المنزلة", "مصر", "القاهرة", "الإسكندرية",
    "دلتا النيل", "نهر النيل", "جامعة القاهرة", "جامعة المنصورة", "التعليم في مصر",
    # economics
    "التضخم", "الناتج المحلي الإجمالي", "الاقتصاد المصري", "البورصة المصرية",
    # science / health
    "السكري", "ارتفاع ضغط الدم", "فيتامين دي", "لقاح",
    # language / culture / sport
    "اللغة العربية", "النحو العربي", "نجيب محفوظ", "النادي الأهلي (مصر)", "الزمالك",
    "كرة القدم", "الموسيقى العربية", "الخط العربي",
]


def slugify(title: str) -> str:
    s = re.sub(r"[^\w\u0600-\u06FF]+", "-", title).strip("-")
    return s[:60] or "doc"


def fetch(title: str) -> dict | None:
    params = {"action": "query", "prop": "extracts", "explaintext": "1",
              "exsectionformat": "plain", "redirects": "1", "exlimit": "1",
              "titles": title, "format": "json", "formatversion": "2"}
    url = API + "?" + urllib.parse.urlencode(params)
    for attempt in range(5):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.loads(r.read().decode("utf-8"))
        except Exception as exc:  # noqa: BLE001 - network flakiness + 429s
            wait = 5 * (attempt + 1)
            print(f"  retry {attempt + 1} for {title!r}: {exc} (sleep {wait}s)")
            time.sleep(wait)
    return None


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    manifest_path = OUT / "manifest.json"
    manifest = []
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8")).get("documents", [])
    have = {m["id"] for m in manifest}
    for title in TITLES:
        slug = slugify(title)
        path = OUT / f"{slug}.txt"
        if slug in have and path.exists():
            continue
        data = fetch(title)
        if data is None:
            print(f"FAILED {title}")
            continue
        pages = data.get("query", {}).get("pages", [])
        if not pages or pages[0].get("missing") or not pages[0].get("extract"):
            print(f"SKIP (no extract) {title}")
            time.sleep(1.0)
            continue
        page = pages[0]
        text = page["extract"].strip()
        if len(text) > MAX_CHARS:
            cut = text.rfind("\n", 0, MAX_CHARS)
            text = text[: cut if cut > MAX_CHARS // 2 else MAX_CHARS].rstrip()
        path.write_text(text + "\n", encoding="utf-8")
        manifest = [m for m in manifest if m["id"] != slug]
        manifest.append({
            "id": slug, "title": page.get("title", title), "source": "ar.wikipedia.org",
            "pageid": page.get("pageid"), "url": f"https://ar.wikipedia.org/?curid={page.get('pageid')}",
            "license": "CC BY-SA 4.0", "chars": len(text), "file": path.name,
        })
        print(f"ok {title} -> {slug}.txt ({len(text)} chars)")
        manifest.sort(key=lambda m: m["id"])
        manifest_path.write_text(json.dumps({
            "note": "Arabic Wikipedia plain-text extracts (CC BY-SA 4.0), committed as a small "
                    "offline sample corpus. Regenerate with scripts/fetch_corpus.py.",
            "documents": manifest}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        time.sleep(1.0)
    print(f"\ndocuments on disk: {len(manifest)}  total chars: {sum(m['chars'] for m in manifest)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
